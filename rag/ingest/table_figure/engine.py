"""Upload a PDF with native text and table-figure-v1 enrichment."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from math import ceil
import os
from pathlib import Path
import threading
import time

import pymupdf

from rag_data import DataValidationError

from .dataset import build_table_figure_dataset
from .extract_docling import run_docling
from .figures import VlmFigureAnalyzer
from .path_b import VlmImageTableReader
from .pipeline import _PDF_LOCK, process_pdf
from .table_build import empty_document
from .vlm_client import DEFAULT_MODEL, DiskCache, OllamaCloudVlmClient, VlmClient


DATASET_DIR = "table_figure_dataset"
DOCLING_NOTICE = "표·그림 구조 추출기(Docling)를 사용할 수 없어 기본 추출로 등록했습니다."
INVALID_OUTPUT_NOTICE = "표·그림 추출 결과를 확인할 수 없어 기본 추출로 등록했습니다."
TIMEOUT_NOTICE = "표·그림 추출이 제한 시간을 넘겨 기본 추출로 등록했습니다."

# 제한 시간을 넘겨 남겨 둔 작업 스레드가 있으면 CLI가 결과를 출력한 뒤 기다리지 않고 종료한다.
ABANDONED_WORK = threading.Event()


def make_vlm_client_from_env() -> OllamaCloudVlmClient | None:
    """Enable cloud VLM only for explicitly opted-in CLI uploads.

    The key value is not read here; the client reads it only when a live request is about to be sent.
    """
    if (os.getenv("REPORTANCHOR_ALLOW_CLOUD", "").strip().lower() not in {"1", "true"}
            or os.getenv("REPORTANCHOR_TABLE_FIGURE_VLM", "").strip().lower() != "cloud"
            # 빈 키는 클라우드를 켜지 않는다. 값은 비어 있는지만 확인하고 보관·전달·기록하지 않는다.
            # 요청에 쓰는 값은 전송 직전에 클라이언트가 다시 읽는다.
            or not os.environ.get("OLLAMA_API_KEY", "").strip()):
        return None
    model = os.getenv("REPORTANCHOR_TABLE_FIGURE_MODEL", "").strip() or DEFAULT_MODEL
    cache = os.getenv("REPORTANCHOR_TABLE_FIGURE_CACHE", "").strip()
    return OllamaCloudVlmClient(model=model, cache=DiskCache(Path(cache).expanduser() if cache else None),
                                api_key_env="OLLAMA_API_KEY", allow_live=True, think=False)


def ingest_table_figure(pdf: Path, output: Path, final_pdf: Path | None = None, *,
                        ocr_language: str | None = None, ocr_tessdata: str | None = None,
                        vlm_client: VlmClient | None = None, docling_runner=None, concurrency: int = 3,
                        docling_cache_dir: Path | None = None, deadline: float | None = None) -> dict:
    """Ingest without reading VLM settings from the environment."""
    from scripts.ingest_uploaded_pdf import _require_searchable_pdf, ingest

    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency는 1 이상이어야 합니다.")
    pdf = Path(pdf)
    output = Path(output).expanduser().resolve()
    with _PDF_LOCK:
        native = ingest(pdf, output, final_pdf, ocr_language=ocr_language, ocr_tessdata=ocr_tessdata,
                        ocr_deadline=deadline, allow_empty=True)
        with pymupdf.open(pdf) as document:
            page_geometry = {number: page.derotation_matrix for number, page in enumerate(document, 1)}
    pages = list(page_geometry)
    ocr_skipped_page_count = native.pop("ocr_skipped_page_count", 0)
    fallback = dict(native, review_chunks=0, table_count=0, figure_count=0, vlm="off")

    def upload_result(result, notice):
        _require_searchable_pdf(native["block_count"], chunk_count=result["chunk_count"],
                                ocr_language=ocr_language, ocr_unavailable=bool(native["ocr_unavailable_pages"]))
        if ocr_skipped_page_count:
            ocr_notice = f"시간이 부족해 스캔한 페이지 {ocr_skipped_page_count}개의 글자를 읽지 못했습니다."
            notice = f"{notice} {ocr_notice}" if notice else ocr_notice
        return dict(result, extraction_notice=notice)

    if deadline is not None and deadline <= time.monotonic():
        return upload_result(fallback, TIMEOUT_NOTICE)
    runner = run_docling if docling_runner is None else docling_runner
    if deadline is None:
        try:
            docling_pages, docling_info = runner(pdf, pages, cache_dir=docling_cache_dir)
        except Exception:  # Docling is optional, including failures during conversion.
            return upload_result(fallback, DOCLING_NOTICE)
    else:
        # Docling 변환도 같은 제한 시간 안에서 기다린다. 넘기면 기본 추출로 등록한다.
        converter = ThreadPoolExecutor(max_workers=1)
        conversion = converter.submit(runner, pdf, pages, cache_dir=docling_cache_dir)
        done, _ = wait([conversion], timeout=max(deadline - time.monotonic(), 0))
        if not done:
            ABANDONED_WORK.set()
            converter.shutdown(wait=False, cancel_futures=True)
            return upload_result(fallback, TIMEOUT_NOTICE)
        converter.shutdown(wait=True)
        try:
            docling_pages, docling_info = conversion.result()
        except Exception:  # Docling is optional, including failures during conversion.
            return upload_result(fallback, DOCLING_NOTICE)

    native_extracted = (output / native["blocks"]).parent
    native_rag = (output / native["chunks"]).parent
    doc = empty_document(native["doc_id"], native["version"], pages)
    model = getattr(vlm_client, "model", DEFAULT_MODEL)
    image_reader = VlmImageTableReader(vlm_client, model=model) if vlm_client is not None else None
    figure_analyzer = VlmFigureAnalyzer(vlm_client, model=model) if vlm_client is not None else None
    # Bounded page batches limit per-job word inventories and avoid rereading the PDF for every page.
    batch_size = min(8, ceil(len(pages) / concurrency)) if vlm_client is not None else 8
    batches = [pages[start:start + batch_size] for start in range(0, len(pages), batch_size)]
    incomplete_regions = set()
    invalid_output = False

    def process(batch):
        partial, info = process_pdf(pdf, batch, docling_pages=docling_pages, doc_id=native["doc_id"],
                                    image_reader=image_reader, figure_analyzer=figure_analyzer, repair_client=vlm_client,
                                    extractor_info={"docling": docling_info.get("settings")})
        if partial["document"]["sha256"] != native["version"]:
            raise DataValidationError("추출 중 원본 PDF가 변경되었습니다.")
        info.pop("words_by_page", None)
        return partial, info

    def append_results(results):
        nonlocal invalid_output
        for partial, info in results:
            invalid_output |= bool(info["schema_errors"])
            doc["tables"].extend(partial["tables"])
            doc["figures"].extend(partial["figures"])
            incomplete_regions.update(error["region_id"] for error in info["errors"])
            incomplete_regions.update(region["region_id"] for region in info["regions"]
                                      if region["outcome"] in {"error", "skipped_no_reader", "dry_run", "live_blocked"}
                                      or (region["route"] == "figure" and region["outcome"] == "register_only"))

    workers = min(concurrency, len(batches)) if vlm_client is not None and len(batches) > 1 else 1
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        # Docling 변환이 제한 시간을 다 쓴 경우.
        return upload_result(fallback, TIMEOUT_NOTICE)
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = [pool.submit(process, batch) for batch in batches]
    _, pending = wait(futures, timeout=remaining)
    if pending:
        # 모델 재시도가 업로드 제한을 다 쓰기 전에 기본 추출 결과로 등록한다.
        ABANDONED_WORK.set()
        pool.shutdown(wait=False, cancel_futures=True)
        return upload_result(fallback, TIMEOUT_NOTICE)
    pool.shutdown(wait=True)
    append_results(future.result() for future in futures)
    if invalid_output:
        return upload_result(fallback, INVALID_OUTPUT_NOTICE)

    try:
        summary = build_table_figure_dataset(native_extracted, native_rag, doc, page_geometry, output / DATASET_DIR)
    except DataValidationError:
        return upload_result(fallback, INVALID_OUTPUT_NOTICE)
    notice = None
    if incomplete_regions:
        notice = f"표·그림 추출을 완료하지 못한 영역이 {len(incomplete_regions)}개 있습니다."
    combined = {**native, **summary, "blocks": f"{DATASET_DIR}/{summary['blocks']}",
                "chunks": f"{DATASET_DIR}/{summary['chunks']}", "vlm": "cloud" if vlm_client is not None else "off"}
    return upload_result(combined, notice)
