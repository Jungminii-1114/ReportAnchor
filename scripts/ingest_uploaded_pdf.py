"""업로드 PDF를 자료함의 추출·청킹 계약으로 변환한다.

기본 추출기는 PyMuPDF다. `--extractor vlm`은 NW 통합 파이프라인
(PyMuPDF·Docling·선택적 OCR/VLM)을 실행한 뒤 같은 계약의 데이터셋으로 바꾼다.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pymupdf
from pdf_extract import extract_pdf, save_result
from rag_data import prepare_dataset
from rag.ingest.limits import MAX_PDF_PAGES, page_limit_message


def ingest(pdf: Path, output: Path, final_pdf: Path | None = None, *,
           ocr_language: str | None = None, ocr_tessdata: str | None = None) -> dict:
    with pymupdf.open(pdf) as document:
        if not document.is_pdf or document.needs_pass:
            raise ValueError("암호가 없는 PDF 파일을 사용하세요.")
        if not 1 <= document.page_count <= MAX_PDF_PAGES:
            raise ValueError(page_limit_message())
        page_count = document.page_count
    result = extract_pdf(pdf, ocr_language=ocr_language, ocr_tessdata=ocr_tessdata)
    ocr_pages = [p.pdf_page for p in result.pages if p.metadata["extraction_status"] == "ocr_text_extracted"]
    ocr_unavailable_pages = [p.pdf_page for p in result.pages if p.metadata["extraction_status"] == "ocr_unavailable"]
    if final_pdf is not None:
        result = replace(result, document=replace(result.document, local_file=str(final_pdf),
                                                  local_file_dir=str(final_pdf.parent)))
    if not result.blocks:
        if ocr_unavailable_pages:
            raise ValueError("로컬 OCR을 실행하지 못했습니다. Tesseract 언어 데이터와 OCR 설정을 확인하세요.")
        if ocr_language:
            raise ValueError("로컬 OCR로 읽을 수 있는 텍스트를 찾지 못했습니다. 스캔 해상도와 문서 언어를 확인하세요.")
        raise ValueError("추출할 텍스트가 없습니다. 스캔 PDF는 OCR 처리 후 추가하세요.")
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
    if not report["chunk_count"]:
        raise ValueError("검색할 텍스트 청크를 만들지 못했습니다.")
    return dict(chunks="rag/chunks.jsonl", blocks=str((parsed / "blocks.jsonl").relative_to(output)),
                page_count=page_count, chunk_count=report["chunk_count"],
                block_count=report["block_count"], doc_id=report["doc_id"],
                version=report["version_sha256"],
                no_native_text_pages=[p.pdf_page for p in result.pages if not p.metadata["native_char_count"]],
                extractor="pymupdf-ocr" if ocr_pages else "pymupdf",
                ocr_pages=ocr_pages, ocr_unavailable_pages=ocr_unavailable_pages)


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
    parser.add_argument("--extractor", choices=("pymupdf", "auto", "vlm"), default="pymupdf")
    parser.add_argument("--vlm-arg", action="append", default=[],
                        help="run_pipeline.py에 그대로 넘길 인자. 예: --vlm-arg=--run-ocr")
    parser.add_argument("--vlm-timeout", type=float, default=3600)
    parser.add_argument("--vlm-fallback", action="store_true")
    parser.add_argument("--ocr-language", default="kor+eng")
    parser.add_argument("--ocr-tessdata")
    args = parser.parse_args()
    try:
        if args.extractor == "vlm":
            try:
                result = ingest_vlm(args.pdf, args.out, args.vlm_arg, args.vlm_timeout)
            except VlmIngestError as exc:
                if not args.vlm_fallback:
                    raise
                result = ingest(args.pdf, args.out, args.final_pdf, ocr_language=args.ocr_language,
                                ocr_tessdata=args.ocr_tessdata)
                result["extraction_notice"] = f"{exc} 기본 PDF 추출 결과를 등록했습니다."
        else:
            result = ingest(args.pdf, args.out, args.final_pdf, ocr_tessdata=args.ocr_tessdata,
                            ocr_language=args.ocr_language if args.extractor == "auto" else None)
    except (ValueError, VlmIngestError) as error:
        print(json.dumps(dict(status="error", error=str(error)), ensure_ascii=False))
        return 2
    except Exception:
        print(json.dumps(dict(status="error", error="PDF를 해석하지 못했습니다. 파일 형식을 확인하세요."), ensure_ascii=False))
        return 2
    print(json.dumps(dict(status="success", data=result), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
