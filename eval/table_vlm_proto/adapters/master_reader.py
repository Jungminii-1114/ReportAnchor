"""저장된 master 표를 원본 파일 수정 없이 비교용 표로 변환한다."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from eval.table_vlm_proto.common import docling_bbox
from eval.table_vlm_proto.table_build import empty_table, finalize_table, link_headers, make_cell, table_id_for


def _finish(table: dict, rows: int | None, cols: int | None) -> dict:
    """머리글을 연결하고 저장 파일의 명시적 격자 크기를 유지한다."""
    link_headers(table["cells"])
    finalize_table(table)
    if rows is not None:
        table["num_rows"] = rows
    if cols is not None:
        table["num_cols"] = cols
    return table


def _string_values(value):
    """VLM items의 중첩 딕셔너리와 목록에서 문자열 값을 순서대로 꺼낸다."""
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _string_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _string_values(child)


def master_table_from_record(record: dict) -> dict | None:
    """표 레코드의 Docling 셀 또는 VLM items를 비교용 표로 읽는다."""
    if record.get("kind") != "table":
        return None
    try:
        data = json.loads(record.get("text") or "")
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    cells, items = data.get("cells"), data.get("items")
    if isinstance(cells, list):
        source = "master_parser_only"
    elif isinstance(items, list):
        source = "master_vlm_items"
    else:
        return None

    page, table_id = int(record["pdf_page"]), record["block_id"]
    table = empty_table(table_id, page, record.get("bbox"), source)
    table["provenance"] = {"block_id": table_id, "extraction_method": record.get("extraction_method")}
    if source == "master_vlm_items":
        table["provenance"]["structure"] = "flat_items"
        table["cells"] = [make_cell(table_id, row, 0, text) for row, text in enumerate(_string_values(items))]
        return _finish(table, None, None)

    for cell in cells:
        row, row_end = cell["rows"]
        col, col_end = cell["columns"]
        table["cells"].append(make_cell(
            table_id, row, col, cell["text"], row_span=row_end - row,
            col_span=col_end - col, is_header=cell.get("header", False)
        ))
    return _finish(table, data.get("rows"), data.get("columns"))


def tables_from_docling_export(doc_dict: dict, page_heights: dict[int, float], *,
                               keep_bbox=False) -> list[dict]:
    """Docling export에서 master parser_only 방식으로 쪽별 표를 만든다."""
    tables = []
    page_indices = Counter()
    for item in doc_dict.get("tables", []):
        data = item.get("data", {})
        # master의 table_text는 공백뿐인 셀을 생략하고 column_header를 보존한다.
        cells = [cell for cell in data.get("table_cells", []) if str(cell.get("text", "")).strip()]
        if not cells:
            continue
        for prov in item.get("prov", []):
            page = int(prov["page_no"])
            if page not in page_heights:
                continue
            height = page_heights[page]
            page_indices[page] += 1
            table_id = table_id_for(page, page_indices[page])
            table = empty_table(table_id, page, docling_bbox(prov["bbox"], height), "master_parser_only")
            table["provenance"] = {"block_id": item.get("self_ref", table_id), "extraction_method": "docling"}
            for cell in cells:
                row, col = cell["start_row_offset_idx"], cell["start_col_offset_idx"]
                bbox = cell.get("bbox") if keep_bbox else None
                table["cells"].append(make_cell(
                    table_id, row, col, cell["text"],
                    row_span=cell["end_row_offset_idx"] - row,
                    col_span=cell["end_col_offset_idx"] - col,
                    bbox=docling_bbox(bbox, height) if bbox is not None else None,
                    is_header=cell.get("column_header", False)
                ))
            tables.append(_finish(table, data.get("num_rows"), data.get("num_cols")))
    return tables


def read_master_records(path: Path) -> list[dict]:
    """master JSONL 또는 저장 결과 디렉터리에서 비교용 표를 읽는다."""
    if path.is_dir():
        preferred = (path / name for name in
                     ("rag_selected.jsonl", "rag_candidates.jsonl", "document_result.json"))
        path = next((candidate for candidate in preferred if candidate.is_file()), path / "rag_selected.jsonl")

    if path.suffix.lower() == ".json":
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        return [
            table
            for entry in sorted(result["pages"], key=lambda page: page["pdf_page"])
            for table in tables_from_docling_export(
                entry.get("docling", {}), {entry["pdf_page"]: entry["page_size"][1]}
            )
        ]

    tables = []
    with path.open(encoding="utf-8-sig") as records:
        for line in records:
            if line.strip():
                table = master_table_from_record(json.loads(line))
                if table is not None:
                    tables.append(table)
    return tables
