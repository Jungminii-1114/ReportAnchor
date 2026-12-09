"""Append table-figure-v1 records to an already validated PyMuPDF dataset."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
from typing import Mapping
import unicodedata

import pymupdf

from rag.contracts import TABLE_FIGURE_LAYER
from rag.nodes.get_source_context import (
    anchored_table_cells, anchored_table_unit, build_chunk_lookup, reconstruct_chunk_text,
)
from rag_data import CHUNK_SCHEMA, ChunkingConfig, DataValidationError, _atomic_text, load_document, validate_chunks


EXTRACTOR = "table-figure-v1"
MAX_TABLE_WINDOW_CHARS = 1000
FIGURE_TEXT = "[그림 메타데이터]"
UNIT_PREFIX = re.compile(r"^[（(]?\s*단위\s*[:：]\s*")


def _positive_bbox(bbox) -> bool:
    return (len(bbox) == 4 and all(type(value) in (int, float) and math.isfinite(value) for value in bbox)
            and bbox[0] < bbox[2] and bbox[1] < bbox[3])


def _unrotated_bbox(bbox, matrix: pymupdf.Matrix) -> list[float] | None:
    if bbox is None or not _positive_bbox(bbox):
        return None
    unrotated = list(pymupdf.Rect(bbox) * matrix)
    return unrotated if _positive_bbox(unrotated) else None


def _locator(page: int, bbox, matrix: pymupdf.Matrix) -> dict:
    unrotated = _unrotated_bbox(bbox, matrix)
    if unrotated is None:
        raise DataValidationError(f"표·그림의 PDF {page}페이지 좌표가 올바르지 않습니다.")
    return dict(type="pdf_page_bbox", pdf_page=page, bbox=unrotated, units="pt",
                coordinate_space="pymupdf_unrotated_page")


def _span(block: dict, start: int, end: int) -> dict:
    return dict(block_id=block["block_id"], pdf_page=block["pdf_page"], start_char=start,
                end_char=end, source_locator=block["source_locator"])


def _chunk(block: dict, manifest: dict, suffix: str, start: int, end: int) -> dict:
    text = block["text"][start:end]
    return dict(schema_version=CHUNK_SCHEMA, chunk_id=f"{block['block_id']}:{suffix}",
                doc_id=block["doc_id"], version_sha256=block["version_sha256"],
                document_title=manifest["document_title"], title_verified_by_human=False,
                source_url=manifest.get("source_url"), pdf_pages=[block["pdf_page"]],
                source_block_ids=[block["block_id"]], source_spans=[_span(block, start, end)],
                text=text, char_count=len(text), chunker_version=f"{EXTRACTOR}/1", verification_status="unverified",
                source_span_layout="contiguous_original_window", review_required=block["review_required"],
                layer=TABLE_FIGURE_LAYER, extractor=EXTRACTOR)


def _search_line(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _table_rows(table: dict) -> tuple[list[str], dict[str, tuple[int, int]]]:
    cells_by_row = defaultdict(list)
    for cell in sorted(table["cells"], key=lambda cell: (cell["row"], cell["col"])):
        cells_by_row[cell["row"]].append(cell)

    lines = []
    spans = {}
    offset = 0
    for row in range(table["num_rows"]):
        values = []
        start = offset + len("| ")
        for cell in cells_by_row[row]:
            value = re.sub(r"[\t\r\n]+", " ", cell["text"]).strip()
            end = start + len(value)
            if value:
                spans[cell["cell_id"]] = (start, end)
            values.append(value)
            start = end + len(" | ")
        line = "| " + " | ".join(values) + " |"
        lines.append(line)
        offset += len(line) + 1  # newline between rows
    return lines, spans


def _row_windows(lines: list[str]):
    """Yield character ranges for consecutive whole rows in the stored block."""
    start = end = 0
    for line in lines:
        row_end = end + (1 if end else 0) + len(line)
        if end > start and row_end - start > MAX_TABLE_WINDOW_CHARS:
            yield start, end
            start = end + 1
        end = row_end
    if end > start:
        yield start, end


def _table_facts(table: dict, block: dict, spans: dict, matrix: pymupdf.Matrix):
    refs = {}
    values = {}
    cells = {cell["cell_id"]: cell for cell in table["cells"]}
    for cell_id, (start, end) in spans.items():
        cell = cells[cell_id]
        refs[cell_id] = dict(source_span=_span(block, start, end), cell_id=cell_id,
                             bbox_pdf_pt=_unrotated_bbox(cell["bbox"], matrix), word_ids=cell["word_ids"])
        values[cell_id] = block["text"][start:end]

    # spans follows the order of the stored rows, so each window can consume facts once.
    for cell_id, (start, _) in spans.items():
        cell = cells[cell_id]
        if cell["is_header"]:
            continue
        rows = [key for key in cell["header_cell_ids"]["row"] if key in refs]
        columns = [key for key in cell["header_cell_ids"]["col"] if key in refs]
        if rows and columns:
            yield start, dict(value=values[cell_id], row_header_path=[values[key] for key in rows],
                              column_header_path=[values[key] for key in columns], source_cell=refs[cell_id],
                              row_header_sources=[refs[key] for key in rows], column_header_sources=[refs[key] for key in columns],
                              cell_id=cell_id)


def _fact_search_text(fact: dict) -> str:
    row = " / ".join(fact["row_header_path"])
    column = " / ".join(fact["column_header_path"])
    return f"{row} | {column}: {fact['value']}"


def _append_table(table: dict, add_block, chunks: list[dict], manifest: dict, matrix: pymupdf.Matrix) -> None:
    lines, spans = _table_rows(table)
    review = table["review"]
    block = add_block(table, table["table_id"], "table", "\n".join(lines),
                      # VLM이 구조를 정한 표(구조 보정·이미지 표)는 머리-칸 연결을 사람이 확인하기 전까지 검토 대상이다.
                      review["status"] != "ok" or table["source_path"] in ("image_model", "pdf_text+structure_fix"))
    context = dict(table_id=block["block_id"], pdf_page=block["pdf_page"], verification_status="unverified",
                   source_path=table["source_path"], review_status=review["status"], review_reasons=review["reasons"])
    metadata_lines = []
    for field in ("title", "unit"):
        located = table.get(field)
        if not located or not located["text"].strip():
            continue
        printed = located["text"]
        metadata_lines.append(printed)
        if located["bbox"] is not None:
            label = add_block(table, f"{table['table_id']}_{field}", f"table_{field}", printed,
                              block["review_required"], bbox=located["bbox"])
            value = UNIT_PREFIX.sub("", printed).rstrip("）)").strip() if field == "unit" else printed
            if value:
                context[field] = value
                context[f"{field}_source"] = dict(block_id=label["block_id"], bbox_pdf_pt=label["source_locator"]["bbox"],
                                                  text=printed)

    facts = iter(_table_facts(table, block, spans, matrix))
    current = next(facts, None)
    for number, (start, end) in enumerate(_row_windows(lines), 1):
        chunk = _chunk(block, manifest, f"tfchunk_{number:03d}", start, end)
        cells = []
        while current is not None and current[0] < end:
            cells.append(current[1])
            current = next(facts, None)
        projection = [_fact_search_text(fact) for fact in cells] or chunk["text"].split("\n")
        chunk.update(table_id=block["block_id"], table_context=dict(context, cells=cells),
                     search_text="\n".join(_search_line(line) for line in (*metadata_lines, *projection)))
        chunks.append(chunk)


def _append_figure(figure: dict, add_block, chunks: list[dict], manifest: dict) -> None:
    description = (figure.get("description") or {}).get("text", "")
    observations = figure["observations"]
    if figure["source_path"] != "image_model" or not (description.strip() or observations):
        return
    block = add_block(figure, figure["figure_id"], "figure", FIGURE_TEXT, True)
    block["search_only"] = True
    caption = figure.get("caption")
    printed = [item["text"] for item in observations if item["origin"] == "printed_text"
               or (item["origin"] == "printed_label" and item.get("verified_in_pdf") is True)]
    search_text = _search_line(" ".join([(caption or {}).get("text", ""), *printed, description]))
    chunk = _chunk(block, manifest, "tffigure", 0, len(FIGURE_TEXT))
    chunk.update(search_only=True, search_text=search_text,
                 figure_context=dict(figure_id=figure["figure_id"], kind=figure["kind"], caption=caption,
                                     observations=observations, description=dict(text=description, use="search_only"),
                                     review=figure["review"]))
    chunks.append(chunk)


def build_table_figure_dataset(native_extracted_dir: Path, native_rag_dir: Path, v1_doc: dict,
                               page_geometry: Mapping[int, pymupdf.Matrix], out_dir: Path) -> dict:
    """Write combined JSONL files and return their paths relative to out_dir.

    page_geometry maps one-based PDF page numbers to PyMuPDF derotation matrices.
    """
    native = load_document(native_extracted_dir)
    manifest = native.manifest
    doc_id, version = manifest["doc_id"], manifest["version_sha256"]
    identity = v1_doc["document"]
    if (identity["doc_id"], identity["sha256"]) != (doc_id, version):
        raise DataValidationError("표·그림 추출과 PyMuPDF 원문의 문서 ID 또는 버전이 다릅니다.")
    native_rag_dir = Path(native_rag_dir)
    out_dir = Path(out_dir)
    if out_dir.resolve() in (native.input_dir, native_rag_dir.resolve()):
        raise DataValidationError("표·그림 데이터셋은 별도 폴더에 저장해야 합니다.")
    with (native_rag_dir / "chunks.jsonl").open(encoding="utf-8") as stream:
        native_chunks = [json.loads(line) for line in stream if line.strip()]
    validate_chunks(native, native_chunks, ChunkingConfig())

    blocks = list(native.blocks)
    chunks = list(native_chunks)
    last_index = defaultdict(lambda: -1)
    for block in blocks:
        page = block["pdf_page"]
        last_index[page] = max(last_index[page], block["block_index"])

    def add_block(region, region_id, kind, text, review_required, *, bbox=None):
        page = region["page"]
        if not 1 <= page <= manifest["page_count"] or page not in page_geometry:
            raise DataValidationError(f"표·그림의 PDF {page}페이지 좌표 변환 정보가 없습니다.")
        last_index[page] += 1
        locator = _locator(page, region["bbox"] if bbox is None else bbox, page_geometry[page])
        block = dict(block_id=f"{doc_id}:p{page:04d}:tf_{region_id}", pdf_page=page, block_index=last_index[page],
                     doc_id=doc_id, version_sha256=version, kind=kind, text=text, source_locator=locator,
                     verification_status="unverified", extraction_method=f"table_figure:{region['source_path']}",
                     review_required=review_required, review_reasons=region["review"]["reasons"], layer=TABLE_FIGURE_LAYER)
        blocks.append(block)
        return block

    for table in v1_doc["tables"]:
        _append_table(table, add_block, chunks, manifest, page_geometry.get(table["page"]))
    before_figures = len(chunks)
    for figure in v1_doc["figures"]:
        _append_figure(figure, add_block, chunks, manifest)

    by_id = {block["block_id"]: block for block in blocks}
    if len(by_id) != len(blocks):
        raise DataValidationError("중복 block_id")
    build_chunk_lookup(chunks)
    for chunk in chunks[len(native_chunks):]:
        if reconstruct_chunk_text(chunk, by_id) != chunk["text"]:
            raise DataValidationError(f"원문 복원 불일치: {chunk['chunk_id']}")
        context = chunk.get("table_context")
        if context is not None:
            if len(anchored_table_cells(chunk, by_id)) != len(context["cells"]):
                raise DataValidationError(f"표 셀 원문 복원 불일치: {chunk['chunk_id']}")
            if "unit" in context and anchored_table_unit(chunk, by_id) is None:
                raise DataValidationError(f"표 단위 원문 복원 불일치: {chunk['chunk_id']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_text(out_dir / "blocks.jsonl", "".join(json.dumps(block, ensure_ascii=False) + "\n" for block in blocks))
    _atomic_text(out_dir / "chunks.jsonl", "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks))
    return dict(blocks="blocks.jsonl", chunks="chunks.jsonl", page_count=manifest["page_count"],
                block_count=len(blocks), chunk_count=len(chunks), doc_id=doc_id, version=version, extractor=EXTRACTOR,
                review_chunks=sum(bool(chunk.get("review_required")) for chunk in chunks),
                table_count=len(v1_doc["tables"]), figure_count=len(chunks) - before_figures,
                no_native_text_pages=[page["pdf_page"] for page in native.pages
                                      if not page["metadata"]["native_char_count"]])
