"""NW VLM 추출 결과를 RAG 자료함이 읽는 blocks/chunks 데이터셋으로 바꾼다.

모델을 호출하지 않는다. NW 파이프라인(`vlm/reportanchor_pipeline/run_pipeline.py`)이
만든 출력 폴더를 받아 다음 세 단계를 순서대로 실행한다.

1. `rebuild_rag.rebuild`: 저장된 추출 결과에서 검색 후보와 선택 보고서를 다시 만든다.
2. `connect.connect`: 선택 레코드를 이 저장소의 `rag_data.py`로 블록·청크화한다.
3. `prepare_search.prepare`: VLM 표·도식 JSON을 읽을 수 있는 문장으로 펼친다.

마지막에 웹 자료함과 같은 규칙(원문 복원 일치, 문서 ID·버전 일치)으로 결과를 검사한다.
VLM·OCR 결과는 미검증 추출이므로 청크의 `review_required`를 보존해 근거 검증 단계에 넘긴다.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "vlm" / "reportanchor_pipeline"
BRIDGE_DIR = ROOT / "vlm" / "chunk_embedding"
DATASET_REPORT = "vlm_dataset.json"


class VLMDatasetError(ValueError):
    """VLM 출력이 없거나 RAG 데이터 계약을 만족하지 않는다."""


@contextlib.contextmanager
def _module_path(*folders: Path):
    """NW 코드는 같은 폴더의 모듈을 최상위 이름으로 import한다."""
    added = [str(folder) for folder in folders if str(folder) not in sys.path]
    sys.path[:0] = added
    try:
        yield
    finally:
        for folder in added:
            sys.path.remove(folder)


def _load(name: str, folder: Path):
    with _module_path(folder):
        return importlib.import_module(name)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _prepare_evidence_files(search: Path, native_dir: Path | None, document: dict) -> list[int] | None:
    """Preserve native pages and append separate, review-only NW projections."""
    chunks = _read_jsonl(search / "chunks.jsonl")
    blocks = _read_jsonl(search / "blocks.jsonl")
    by_id = {block["block_id"]: block for block in blocks}
    for block in blocks:
        block["review_required"] = (native_dir is None or block.get("review_required", False)
                                    or block["extraction_method"] != "pymupdf")
    for chunk in chunks:
        chunk["review_required"] = any(by_id[bid]["review_required"] for bid in chunk["source_block_ids"])
        if chunk["review_required"]:
            chunk["answer_policy"] = "cite_with_uncertainty_do_not_resolve_conflicts"
    native_blanks = None
    if native_dir is not None:
        from rag_data import ChunkingConfig, build_chunks, load_document, validate_chunks

        native = load_document(native_dir)
        if (native.manifest["doc_id"], native.manifest["version_sha256"], native.manifest["page_count"]) != (
                document["doc_id"], document["sha256"], document["page_count"]):
            raise VLMDatasetError("PyMuPDF 추출본과 NW 결과의 PDF 또는 버전이 다릅니다.")
        config = ChunkingConfig()
        native_chunks = build_chunks(native, config)
        validate_chunks(native, native_chunks, config)
        # Native text already has exact spans in the primary index. Keep NW projections
        # for independent OCR, VLM and tables, including original alternative records.
        chunks = [chunk for chunk in chunks if any(
            by_id[bid]["extraction_method"] != "pymupdf" for bid in chunk["source_block_ids"])]
        supplemental_ids = {bid for chunk in chunks for bid in chunk["source_block_ids"]}
        for bid in supplemental_ids:
            by_id[bid]["review_required"] = True
        blocks = [*native.blocks, *(block for block in blocks if block["block_id"] in supplemental_ids)]
        chunks = [*native_chunks, *chunks]
        native_blanks = [page["pdf_page"] for page in native.pages if not page["char_count"]]
        page_text = defaultdict(list)
        for block in blocks:
            page_text[block["pdf_page"]].append(block["text"])
        pages = []
        for page in native.pages:
            text = "\n".join(page_text[page["pdf_page"]])
            pages.append({**page, "text": text, "char_count": len(text.strip())})
        _write_jsonl(search / "pages.jsonl", pages)
    _write_jsonl(search / "blocks.jsonl", blocks)
    _write_jsonl(search / "chunks.jsonl", chunks)
    return native_blanks


def validate_dataset(chunks_path: Path, blocks_path: Path) -> dict:
    """자료함이 시작할 때 하는 검사와 같은 원문 복원·식별자 검사."""
    from rag.nodes.get_source_context import load_block_lookup, reconstruct_chunk_text
    from rag.retrieval.bm25 import load_chunks

    chunks = load_chunks(chunks_path)
    blocks = load_block_lookup(blocks_path)
    if not chunks:
        raise VLMDatasetError("검색할 청크가 없습니다.")
    identities = {(chunk["doc_id"], chunk["version_sha256"]) for chunk in chunks}
    if len(identities) != 1:
        raise VLMDatasetError("한 데이터셋에 여러 문서·버전이 섞여 있습니다.")
    for chunk in chunks:
        if reconstruct_chunk_text(chunk, blocks) != chunk["text"]:
            raise VLMDatasetError(f"원문 복원 불일치: {chunk['chunk_id']}")
    doc_id, version = next(iter(identities))
    return dict(doc_id=doc_id, version=version, chunk_count=len(chunks), block_count=len(blocks),
                review_chunks=sum(bool(chunk.get("review_required")) for chunk in chunks))


def build_vlm_dataset(pipeline_output: str | Path, destination: str | Path, *,
                      max_chars: int = 1000, native_dir: Path | None = None) -> dict:
    """VLM 출력 폴더를 검색 데이터셋으로 변환하고 요약을 반환한다.

    반환값의 `chunks`, `blocks`는 `destination` 기준 상대 경로다.
    """
    source = Path(pipeline_output).expanduser().resolve()
    result_file = source / "document_result.json" if source.is_dir() else source
    if not result_file.is_file():
        raise VLMDatasetError("VLM 파이프라인의 document_result.json을 찾을 수 없습니다.")
    out = Path(destination).expanduser().resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise VLMDatasetError("새 빈 출력 폴더를 지정하세요.")
    selection, bridged, search = out / "selection", out / "bridge", out / "search"

    try:
        with _module_path(PIPELINE_DIR):
            rebuild = _load("rebuild_rag", PIPELINE_DIR).rebuild
            selection_report = rebuild(result_file, selection)
        if not selection_report["selected_records"]:
            raise VLMDatasetError("검색에 사용할 추출 레코드가 없습니다.")
        connect = _load("connect", BRIDGE_DIR).connect
        bridge_report = connect(selection, bridged, jm_root=ROOT, max_chars=max_chars)
        prepare = _load("prepare_search", BRIDGE_DIR).prepare
        search_report = prepare(bridged, search, max_chars)
        document = selection_report["document"]
        native_blanks = _prepare_evidence_files(search, native_dir, document)
    except VLMDatasetError:
        raise
    except (OSError, KeyError, TypeError, ValueError, ImportError) as exc:
        raise VLMDatasetError(f"VLM 결과를 데이터셋으로 바꾸지 못했습니다: {exc}") from exc

    checked = validate_dataset(search / "chunks.jsonl", search / "blocks.jsonl")
    if (checked["doc_id"], checked["version"]) != (document["doc_id"], document["sha256"]):
        raise VLMDatasetError("데이터셋의 문서 ID·버전이 원본 추출 결과와 다릅니다.")
    summary = dict(
        extractor="nw-vlm-pipeline", doc_id=checked["doc_id"], version=checked["version"],
        page_count=document["page_count"], chunks="search/chunks.jsonl", blocks="search/blocks.jsonl",
        chunk_count=checked["chunk_count"], block_count=checked["block_count"],
        review_chunks=checked["review_chunks"],
        no_native_text_pages=(native_blanks if native_blanks is not None else selection_report["pages_without_selected_text"]),
        vlm_processed_pages=selection_report["input_processed_pages"],
        native_baseline_preserved=native_dir is not None,
        regions_without_readable_text=len(selection_report["regions_without_readable_text"]),
        stages=dict(selection=selection_report["rag_policy_version"], bridge=bridge_report["bridge_version"],
                    search=search_report["version"]),
        model_calls=0, semantic_accuracy="unverified")
    (out / DATASET_REPORT).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="run_pipeline.py 출력 폴더")
    parser.add_argument("--output", type=Path, required=True, help="새 데이터셋 폴더")
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--native-dir", type=Path, help="같은 PDF의 기존 PyMuPDF manifest/pages/blocks 폴더")
    args = parser.parse_args(argv)
    try:
        summary = build_vlm_dataset(args.input, args.output, max_chars=args.max_chars, native_dir=args.native_dir)
    except VLMDatasetError as error:
        print(json.dumps(dict(status="error", error=str(error)), ensure_ascii=False))
        return 2
    print(json.dumps(dict(status="success", data=summary), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
