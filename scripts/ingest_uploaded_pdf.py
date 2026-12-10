"""업로드 PDF를 자료함의 추출·청킹 계약으로 변환한다.

기본 추출기는 PyMuPDF다. `--extractor vlm`은 NW 통합 파이프라인
(PyMuPDF·Docling·선택적 OCR/VLM)을 실행한 뒤 같은 계약의 데이터셋으로 바꾼다.
`--extractor table-figure`는 PyMuPDF 본문에 표·그림 추출 결과를 덧붙인다.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pymupdf
from pdf_extract import extract_pdf, save_result
from rag_data import prepare_dataset
from rag.ingest.limits import MAX_PDF_PAGES, page_limit_message


def _require_searchable_pdf(block_count: int, *, chunk_count: int | None = None,
                            ocr_language: str | None = None, ocr_unavailable: bool = False) -> None:
    """Validate native text before chunking, or all searchable chunks after extraction."""
    if chunk_count:
        return
    if not block_count:
        if ocr_unavailable:
            raise ValueError("로컬 OCR을 실행하지 못했습니다. Tesseract 언어 데이터와 OCR 설정을 확인하세요.")
        if ocr_language:
            raise ValueError("로컬 OCR로 읽을 수 있는 텍스트를 찾지 못했습니다. 스캔 해상도와 문서 언어를 확인하세요.")
        raise ValueError("추출할 텍스트가 없습니다. 스캔 PDF는 OCR 처리 후 추가하세요.")
    if chunk_count == 0:
        raise ValueError("검색할 텍스트 청크를 만들지 못했습니다.")


def ingest(pdf: Path, output: Path, final_pdf: Path | None = None, *,
           ocr_language: str | None = None, ocr_tessdata: str | None = None,
           ocr_deadline: float | None = None, allow_empty: bool = False) -> dict:
    output = Path(output).expanduser().resolve()
    with pymupdf.open(pdf) as document:
        if not document.is_pdf or document.needs_pass:
            raise ValueError("암호가 없는 PDF 파일을 사용하세요.")
        if not 1 <= document.page_count <= MAX_PDF_PAGES:
            raise ValueError(page_limit_message())
        page_count = document.page_count
    result = extract_pdf(pdf, ocr_language=ocr_language, ocr_tessdata=ocr_tessdata, ocr_deadline=ocr_deadline)
    ocr_pages = [p.pdf_page for p in result.pages if p.metadata["extraction_status"] == "ocr_text_extracted"]
    ocr_unavailable_pages = [p.pdf_page for p in result.pages if p.metadata["extraction_status"] == "ocr_unavailable"]
    if final_pdf is not None:
        result = replace(result, document=replace(result.document, local_file=str(final_pdf),
                                                  local_file_dir=str(final_pdf.parent)))
    if not allow_empty:
        _require_searchable_pdf(len(result.blocks), ocr_language=ocr_language, ocr_unavailable=bool(ocr_unavailable_pages))
    parsed = save_result(result, output / "extracted")
    report = prepare_dataset(parsed, out=output / "rag")
    if final_pdf is not None:
        final_parsed = final_pdf.parent / parsed.relative_to(output)
        summary_path = parsed / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["output_dir"] = str(final_parsed)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        report["input_dir"] = str(final_parsed)
        report["output_dir"] = str(final_pdf.parent / "rag")
        (output / "rag/chunking_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if not allow_empty:
        _require_searchable_pdf(report["block_count"], chunk_count=report["chunk_count"])
    upload = dict(chunks="rag/chunks.jsonl", blocks=str((parsed / "blocks.jsonl").relative_to(output)),
                  page_count=page_count, chunk_count=report["chunk_count"],
                  block_count=report["block_count"], doc_id=report["doc_id"],
                  version=report["version_sha256"],
                  no_native_text_pages=[p.pdf_page for p in result.pages if not p.metadata["native_char_count"]],
                  extractor="pymupdf-ocr" if ocr_pages else "pymupdf",
                  ocr_pages=ocr_pages, ocr_unavailable_pages=ocr_unavailable_pages)
    if result.ocr_skipped_page_count:
        upload["ocr_skipped_page_count"] = result.ocr_skipped_page_count
    return upload


class VlmIngestError(RuntimeError):
    """NW enrichment failed before a usable dataset was available."""


def ingest_vlm(pdf: Path, output: Path, pipeline_args: list[str], timeout: float) -> dict:
    """NW 파이프라인 실행 → 데이터셋 변환. 모델 호출 여부는 pipeline_args가 정한다."""
    from rag.ingest.vlm_dataset import VLMDatasetError, build_vlm_dataset

    with pymupdf.open(pdf) as document:
        if not document.is_pdf or document.needs_pass:
            raise ValueError("암호가 없는 PDF 파일을 사용하세요.")
        if not 1 <= document.page_count <= MAX_PDF_PAGES:
            raise ValueError(page_limit_message())
    run = output / "vlm_run"
    command = [sys.executable, str(ROOT / "vlm/reportanchor_pipeline/run_pipeline.py"),
               "--pdf", str(pdf), "--output", str(run), "--vlm-base-url", "http://127.0.0.1:11434",
               *pipeline_args]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise VlmIngestError("VLM 전체 처리 시간이 초과되었습니다.") from None
    if process.returncode:
        raise VlmIngestError("VLM 처리 환경에서 추출을 완료하지 못했습니다.")
    native = save_result(extract_pdf(pdf), output / "extracted")
    try:
        summary = build_vlm_dataset(run, output / "vlm_dataset", native_dir=native)
        model_progress = json.loads((run / "document_result.json").read_text(encoding="utf-8")).get("progress") or {}
    except (VLMDatasetError, OSError, ValueError):
        raise VlmIngestError("VLM 결과를 검색 데이터로 변환하지 못했습니다.") from None
    incomplete = model_progress.get("failed_vlm_regions", 0) + model_progress.get("pending_vlm_regions", 0)
    notice = (f"VLM 보완을 완료하지 못한 영역 {incomplete}개가 있습니다. 확보한 원문은 검색할 수 있습니다."
              if incomplete and "--run-vlm" in pipeline_args else None)
    return dict(chunks="vlm_dataset/" + summary["chunks"], blocks="vlm_dataset/" + summary["blocks"],
                page_count=summary["page_count"], chunk_count=summary["chunk_count"],
                block_count=summary["block_count"], doc_id=summary["doc_id"], version=summary["version"],
                no_native_text_pages=summary["no_native_text_pages"], extractor=summary["extractor"],
                review_chunks=summary["review_chunks"], extraction_notice=notice)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final-pdf", type=Path, help="추출 후 저장될 원본 PDF의 최종 로컬 경로")
    parser.add_argument("--extractor", choices=("pymupdf", "auto", "vlm", "table-figure"), default="pymupdf")
    parser.add_argument("--vlm-arg", action="append", default=[],
                        help="run_pipeline.py에 그대로 넘길 인자. 예: --vlm-arg=--run-ocr")
    parser.add_argument("--vlm-timeout", type=float, default=3600)
    parser.add_argument("--vlm-fallback", action="store_true")
    parser.add_argument("--ocr-language", default="kor+eng")
    parser.add_argument("--ocr-tessdata")
    args = parser.parse_args()
    started = time.monotonic()
    result_stream = sys.stdout
    try:
        with redirect_stdout(sys.stderr):
            if args.extractor == "vlm":
                try:
                    result = ingest_vlm(args.pdf, args.out, args.vlm_arg, args.vlm_timeout)
                except VlmIngestError as exc:
                    if not args.vlm_fallback:
                        raise
                    result = ingest(args.pdf, args.out, args.final_pdf, ocr_language=args.ocr_language,
                                    ocr_tessdata=args.ocr_tessdata)
                    result["extraction_notice"] = f"{exc} 기본 PDF 추출 결과를 등록했습니다."
            elif args.extractor == "table-figure":
                from rag.ingest.table_figure.engine import ingest_table_figure, make_vlm_client_from_env

                # 업로드 작업의 바깥 제한 안에 데이터셋 작성 여유(30초)를 남긴다.
                deadline = started + max(args.vlm_timeout - 30, 1)
                result = ingest_table_figure(args.pdf, args.out, args.final_pdf, ocr_language=args.ocr_language,
                                             ocr_tessdata=args.ocr_tessdata, vlm_client=make_vlm_client_from_env(),
                                             deadline=deadline)
            else:
                result = ingest(args.pdf, args.out, args.final_pdf, ocr_tessdata=args.ocr_tessdata,
                                ocr_language=args.ocr_language if args.extractor == "auto" else None)
    except (ValueError, VlmIngestError) as error:
        return _finish(args, dict(status="error", error=str(error)), 2, result_stream)
    except Exception:
        return _finish(args, dict(status="error", error="PDF를 해석하지 못했습니다. 파일 형식을 확인하세요."), 2, result_stream)
    return _finish(args, dict(status="success", data=result), 0, result_stream)


def _finish(args, envelope: dict, code: int, stream=None) -> int:
    target = sys.stdout if stream is None else stream
    print(json.dumps(envelope, ensure_ascii=False), file=target)
    # 엔진을 이미 불러온 경우에만 확인한다. 가져오기 실패를 여기서 다시 일으키지 않는다.
    engine = sys.modules.get("rag.ingest.table_figure.engine")
    if args.extractor == "table-figure" and engine is not None:
        if engine.ABANDONED_WORK.is_set():
            # 제한 시간을 넘긴 Docling·모델 스레드를 기다리지 않는다. 결과는 이미 출력했다.
            target.flush()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
