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


def ingest(pdf: Path, output: Path, final_pdf: Path | None = None) -> dict:
    with pymupdf.open(pdf) as document:
        if not document.is_pdf or document.needs_pass:
            raise ValueError("암호가 없는 PDF 파일을 사용하세요.")
        if not 1 <= document.page_count <= 300:
            raise ValueError("PDF는 1~300페이지까지 업로드할 수 있습니다.")
        page_count = document.page_count
    result = extract_pdf(pdf)
    if final_pdf is not None:
        result = replace(result, document=replace(result.document, local_file=str(final_pdf),
                                                  local_file_dir=str(final_pdf.parent)))
    if not result.blocks:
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
                no_native_text_pages=[page.pdf_page for page in result.pages if not page.char_count])


def ingest_vlm(pdf: Path, output: Path, pipeline_args: list[str], timeout: float) -> dict:
    """NW 파이프라인 실행 → 데이터셋 변환. 모델 호출 여부는 pipeline_args가 정한다."""
    from rag.ingest.vlm_dataset import build_vlm_dataset

    with pymupdf.open(pdf) as document:
        if not document.is_pdf or document.needs_pass:
            raise ValueError("암호가 없는 PDF 파일을 사용하세요.")
        if not 1 <= document.page_count <= 300:
            raise ValueError("PDF는 1~300페이지까지 업로드할 수 있습니다.")
    run = output / "vlm_run"
    command = [sys.executable, str(ROOT / "vlm/reportanchor_pipeline/run_pipeline.py"),
               "--pdf", str(pdf), "--output", str(run), "--vlm-base-url", "http://127.0.0.1:11434",
               *pipeline_args]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ValueError("VLM 추출 시간이 초과되었습니다. --ingest-timeout을 늘리거나 범위를 줄이세요.") from None
    if process.returncode:
        raise ValueError("VLM 추출 파이프라인이 실패했습니다: " + (process.stderr or process.stdout)[-400:].strip())
    native = save_result(extract_pdf(pdf), output / "extracted")
    summary = build_vlm_dataset(run, output / "vlm_dataset", native_dir=native)
    return dict(chunks="vlm_dataset/" + summary["chunks"], blocks="vlm_dataset/" + summary["blocks"],
                page_count=summary["page_count"], chunk_count=summary["chunk_count"],
                block_count=summary["block_count"], doc_id=summary["doc_id"], version=summary["version"],
                no_native_text_pages=summary["no_native_text_pages"], extractor=summary["extractor"],
                review_chunks=summary["review_chunks"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final-pdf", type=Path, help="추출 후 저장될 원본 PDF의 최종 로컬 경로")
    parser.add_argument("--extractor", choices=("pymupdf", "vlm"), default="pymupdf")
    parser.add_argument("--vlm-arg", action="append", default=[],
                        help="run_pipeline.py에 그대로 넘길 인자. 예: --vlm-arg=--run-ocr")
    parser.add_argument("--vlm-timeout", type=float, default=3600)
    args = parser.parse_args()
    try:
        if args.extractor == "vlm":
            result = ingest_vlm(args.pdf, args.out, args.vlm_arg, args.vlm_timeout)
        else:
            result = ingest(args.pdf, args.out, args.final_pdf)
    except ValueError as error:
        print(json.dumps(dict(status="error", error=str(error)), ensure_ascii=False))
        return 2
    except Exception:
        print(json.dumps(dict(status="error", error="PDF를 해석하지 못했습니다. 파일 형식을 확인하세요."), ensure_ascii=False))
        return 2
    print(json.dumps(dict(status="success", data=result), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
