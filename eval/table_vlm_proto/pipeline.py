"""안 B 처리 흐름: Docling 영역 → 경로 판정 → 경로 A / 구조 보정 / 경로 B / 그림 메타데이터 → table-figure-v1."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Lock

import pymupdf

from .common import center_in, page_words, round_bbox, sha256_file
from .path_a import build_table, find_title_unit
from .repair_structure import repair_table
from .route import Region, route_page
from .schema_validator import validate
from .table_build import empty_document, mark_review
from .vlm_client import DryRunSkipped, LiveCallBlocked, VlmResponseError

CROP_PAD = 4.0
MAX_CROP_SIDE = 2000
VLM_FAILURE_COUNTS = {"image_table": "image_table_failed", "figure_observations": "figure_failed",
                      "repair_structure": "repair_failed"}

# PyMuPDF의 네이티브 컨텍스트는 공유되므로 PDF 접근만 직렬화한다.
_PDF_LOCK = Lock()


@contextmanager
def _open_pdf(path):
    with _PDF_LOCK:
        pdf = pymupdf.open(path)
    try:
        yield pdf
    finally:
        with _PDF_LOCK:
            pdf.close()


def render_crop(page, bbox, dpi: int = 150) -> bytes:
    """회전이 적용된 표시 좌표의 영역을 PNG로 그린다."""
    with _PDF_LOCK:
        r = pymupdf.Rect(bbox) + (-CROP_PAD, -CROP_PAD, CROP_PAD, CROP_PAD)
        r &= page.rect
        if r.is_empty:
            raise ValueError("크롭 영역이 표시 쪽과 겹치지 않습니다.")
        longest = max(r.width, r.height) / 72 * dpi
        if longest > MAX_CROP_SIDE:
            dpi = int(dpi * MAX_CROP_SIDE / longest)
        return page.get_pixmap(clip=r, dpi=max(dpi, 50)).tobytes("png")


def _blocked(exc) -> str:
    return "dry_run" if isinstance(exc, DryRunSkipped) else "live_blocked"


@contextmanager
def _vlm_attempt(info, count_key):
    """VLM 처리 시간을 기록하고 차단된 요청을 VLM 사용 수에서 뺀다."""
    counts = info["counts"]
    started = time.time()
    counts[count_key] += 1
    try:
        yield
    except (LiveCallBlocked, DryRunSkipped):
        counts[count_key] -= 1
        counts["vlm_blocked"] += 1
        raise
    finally:
        info["seconds"]["vlm"] += time.time() - started


def _record_vlm_error(info, region_id, task, error, error_type):
    """기존 오류 필드를 보존하고 VLM 작업, 오류 종류, 실패 건수를 기록한다."""
    info["errors"].append({"region_id": region_id, "error": error, "task": task, "error_type": error_type})
    if error not in ("live_blocked", "dry_run"):
        info["counts"][VLM_FAILURE_COUNTS[task]] += 1


def _record_image_exception(info, rec, task, exc):
    """이미지 표·그림 작업에서 전파된 예외를 영역 오류로 기록한다."""
    error_type = type(exc).__name__
    if isinstance(exc, (LiveCallBlocked, DryRunSkipped)):
        rec["outcome"] = error = _blocked(exc)
    else:
        rec["outcome"] = "error"
        error = f"{error_type}: {exc}"[:300]
    _record_vlm_error(info, rec["region_id"], task, error, error_type)


def _attach_pdf_table_metadata(table, bbox, words):
    """표 위 PDF 제목·단위를 붙이고 찾지 못한 필드는 이미지 판독값을 사용한다."""
    inside_ids = {word.word_id for word in words if center_in(word.bbox, bbox)}
    title, unit = find_title_unit(bbox, words, exclude_ids=inside_ids)
    if title is not None:
        table["title"] = title
    if unit is not None:
        table["unit"] = unit


def process_pdf(pdf_path: Path, pages: list[int], *, docling_pages: dict[int, dict], doc_id: str,
                source_url: str | None = None, image_reader=None, figure_analyzer=None, repair_client=None,
                repair: bool = True, crop_dpi: int = 150, extractor_info: dict | None = None) -> tuple[dict, dict]:
    """PDF 쪽들을 처리해 (table-figure-v1 문서, 실행 정보)를 돌려준다."""
    pdf_path = Path(pdf_path)
    doc = empty_document(doc_id, sha256_file(pdf_path), pages, source_url, extractor_info)
    info: dict = {"regions": [], "errors": [], "seconds": {"route_and_path_a": 0.0, "vlm": 0.0},
                  "counts": {"table_regions": 0, "figure_regions": 0, "register_only": 0, "scanned_pages": 0,
                             "table_regions_with_vlm": 0, "figure_regions_with_vlm": 0,
                             "vlm_target_regions": 0, "vlm_blocked": 0,
                             "repair_requested": 0, "repair_accepted": 0, "repair_rejected": 0,
                             "image_table_failed": 0, "figure_failed": 0, "repair_failed": 0,
                             "path_b_tables": 0, "pdf_text_tables": 0}}
    words_by_page: dict[int, list[dict]] = {}
    with _open_pdf(pdf_path) as pdf:
        for p in sorted(set(pages)):
            t0 = time.time()
            with _PDF_LOCK:
                page = pdf[p - 1]
                words = page_words(page, p)
                image_boxes = [list(i["bbox"]) for i in page.get_image_info()]
                # Docling과 get_pixmap의 표시 좌표에 PDF 단어와 래스터 bbox를 맞춘다.
                if page.rotation:
                    rotation = page.rotation_matrix
                    words = [replace(w, bbox=tuple(pymupdf.Rect(w.bbox) * rotation)) for w in words]
                    image_boxes = [list(pymupdf.Rect(box) * rotation) for box in image_boxes]
                page_size = (page.rect.width, page.rect.height)
            words_by_page[p] = [w.as_dict() for w in words]
            regions = route_page(p, docling_pages.get(p) or {}, words, image_boxes, page_size)
            info["counts"]["vlm_target_regions"] += sum(reg.kind in ("table", "scanned_page") for reg in regions)
            info["seconds"]["route_and_path_a"] += time.time() - t0
            for reg in regions:
                rec = reg.as_dict()
                try:
                    _process_region(reg, rec, page, words, doc, info, image_reader=image_reader,
                                    figure_analyzer=figure_analyzer, repair_client=repair_client,
                                    repair=repair, crop_dpi=crop_dpi)
                except (LiveCallBlocked, DryRunSkipped) as exc:
                    rec["outcome"] = _blocked(exc)
                    info["errors"].append({"region_id": reg.region_id, "error": rec["outcome"]})
                except Exception as exc:  # 한 영역 실패가 문서 전체를 멈추지 않게
                    rec["outcome"] = "error"
                    info["errors"].append({"region_id": reg.region_id, "error": f"{type(exc).__name__}: {exc}"[:300]})
                info["regions"].append(rec)
    info["seconds"] = {k: round(v, 2) for k, v in info["seconds"].items()}
    info["words_by_page"] = words_by_page
    info["schema_errors"] = validate(doc)
    return doc, info


def _repair_path_a(reg, rec, page, result, info, client, crop_dpi):
    """보정이 실패하면 사유와 함께 경로 A 표를 반환한다."""
    counts = info["counts"]
    counts["repair_requested"] += 1
    table = result.table
    try:
        image = render_crop(page, reg.bbox, crop_dpi)
        with _vlm_attempt(info, "table_regions_with_vlm"):
            out = repair_table(client, image=image, region_table=reg.source, region_words=result.region_words,
                               table_id=reg.region_id, page=reg.page, path_a_table=table)
    except (LiveCallBlocked, DryRunSkipped) as exc:
        reason, error = "repair_blocked", _blocked(exc)
        error_type = type(exc).__name__
    except Exception as exc:  # 선택적 보정에 실패해도 기존 표를 사용한다.
        error_type = type(exc).__name__
        reason = error = f"repair_error:{error_type}"
    else:
        rec["repair"] = {"accepted": out.accepted, "errors": out.errors[:8], "vlm_source": out.vlm_source}
        if out.accepted and out.table is not None:
            counts["repair_accepted"] += 1
            for field in ("title", "unit"):   # 보정 결과에 없으면 경로 A가 PDF에서 찾은 제목·단위를 이어받는다
                if not out.table.get(field) and table.get(field):
                    out.table[field] = table[field]
            return out.table
        counts["repair_rejected"] += 1
        mark_review(table, "repair_rejected", "structure_fix_rejected")
        return table

    _record_vlm_error(info, reg.region_id, "repair_structure", error, error_type)
    rec["repair"] = {"accepted": False, "errors": [error], "vlm_source": None}
    mark_review(table, "needs_review", reason)
    return table


def _process_region(reg: Region, rec: dict, page, words, doc: dict, info: dict, *, image_reader,
                    figure_analyzer, repair_client, repair: bool, crop_dpi: int) -> None:
    c = info["counts"]
    p = reg.page
    if reg.kind == "table" and reg.route == "pdf_text":
        c["table_regions"] += 1
        t0 = time.time()
        res = build_table(reg.source, p, reg.region_id, words)
        info["seconds"]["route_and_path_a"] += time.time() - t0
        rec["path_a"] = {k: v for k, v in res.diagnostics.items() if k != "missing_words"}
        table = res.table
        if res.needs_repair and repair and repair_client is not None:
            table = _repair_path_a(reg, rec, page, res, info, repair_client, crop_dpi)
        c["pdf_text_tables"] += 1
        rec["outcome"] = table["source_path"]
        doc["tables"].append(table)
        return
    if reg.kind in ("table", "scanned_page") and reg.route == "image_model":
        if reg.kind == "table":
            c["table_regions"] += 1
        else:
            c["scanned_pages"] += 1
        if image_reader is None:
            rec["outcome"] = "skipped_no_reader"
            return
        image = render_crop(page, reg.bbox, max(crop_dpi, 200))
        try:
            with _vlm_attempt(info, "table_regions_with_vlm"):
                table = image_reader.read(image, table_id=reg.region_id, page=p, bbox=round_bbox(reg.bbox),
                                          context={"kind": reg.kind, "caption": reg.source.get("caption_text")})
        except Exception as exc:
            _record_image_exception(info, rec, "image_table", exc)
            return
        failed = "image_model_failed" in table["review"]["reasons"]
        if failed:
            _record_vlm_error(info, reg.region_id, "image_table", "image_model_failed", VlmResponseError.__name__)
        if reg.kind == "scanned_page" and not table["cells"]:
            rec["outcome"] = "error" if failed else "scanned_page_no_table"
            return
        if reg.kind == "table":
            _attach_pdf_table_metadata(table, reg.bbox, words)
        c["path_b_tables"] += 1
        rec["outcome"] = "error" if failed else "image_model"
        doc["tables"].append(table)
        return
    if reg.kind == "picture":
        from .figures import register_only_figure

        caption = ({"text": reg.source["caption_text"], "bbox": None} if reg.source.get("caption_text") else None)
        kind_hint = reg.source.get("label")
        if reg.route == "register_only" or figure_analyzer is None:
            c["register_only"] += 1
            doc["figures"].append(register_only_figure(reg.region_id, p, round_bbox(reg.bbox), kind_hint or "picture",
                                                       caption=caption, reason=reg.reason))
            rec["outcome"] = "register_only"
            return
        c["figure_regions"] += 1
        pdf_words = [w.as_dict() for w in words if center_in(w.bbox, reg.bbox, pad=1.0)][:300]
        image = render_crop(page, reg.bbox, max(crop_dpi, 200))
        try:
            with _vlm_attempt(info, "figure_regions_with_vlm"):
                fig = figure_analyzer.analyze(image, figure_id=reg.region_id, page=p, bbox=round_bbox(reg.bbox),
                                              kind_hint=kind_hint, caption=caption, pdf_words=pdf_words)
        except Exception as exc:
            _record_image_exception(info, rec, "figure_observations", exc)
            return
        failed = "figure_model_failed" in fig["review"]["reasons"]
        if failed:
            _record_vlm_error(info, reg.region_id, "figure_observations", "figure_model_failed", VlmResponseError.__name__)
        rec["outcome"] = "error" if failed else "figure"
        doc["figures"].append(fig)
