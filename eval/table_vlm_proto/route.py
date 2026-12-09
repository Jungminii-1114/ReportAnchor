"""영역 단위 경로 판정.

쪽 전체가 아니라 Docling이 찾은 표·그림 영역마다, 그 영역 안의 PDF 단어 수와
그림(래스터) 덮임 비율을 보고 경로를 고른다.

- table + PDF 글자 있음      → "pdf_text"    (경로 A; 구조 점검 실패 시 구조만 VLM 보정)
- table + 래스터 또는 PDF 글자 없음 → "image_model" (경로 B)
- picture(차트·도식 등)      → "figure"        (관찰값·설명)
- picture(사진·로고·작은 그림) → "register_only" (그림 목록에만 등록, VLM 호출 없음)
- 글자 없는 래스터 쪽에 Docling 표가 없음 → "scanned_page"(image_model)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .common import area, center_in, coverage, intersect, round_bbox

REGISTER_ONLY_LABELS = {
    "logo", "signature", "stamp", "icon", "qr_code", "bar_code", "picture_group",
    "natural_image", "photograph", "photo", "screenshot", "other",
}
SCAN_MAX_CHARS = 30
SCAN_MIN_RASTER_COVER = 0.5
FULL_PAGE_RASTER_COVER = 0.85


@dataclass
class Region:
    region_id: str
    page: int
    kind: str                 # table / picture / scanned_page
    bbox: list
    route: str                # pdf_text / image_model / figure / register_only
    reason: str
    stats: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)   # Docling 정규화 표·그림 dict

    def as_dict(self) -> dict:
        return {"region_id": self.region_id, "page": self.page, "kind": self.kind, "bbox": round_bbox(self.bbox),
                "route": self.route, "reason": self.reason, "stats": self.stats}


def _raster_cover(bbox, image_boxes) -> float:
    """영역에 걸친 래스터 사각형의 합집합 면적 비율을 구한다."""
    clipped = {tuple(intersect(bbox, image_box)) for image_box in image_boxes}
    boxes = [box for box in clipped if area(box) > 0]
    edges = sorted({x for x0, _, x1, _ in boxes for x in (x0, x1)})
    covered = 0.0
    for left, right in zip(edges, edges[1:]):
        intervals = sorted((y0, y1) for x0, y0, x1, y1 in boxes if x0 <= left and right <= x1)
        end = float("-inf")
        height = 0.0
        for y0, y1 in intervals:
            height += max(0.0, y1 - max(y0, end))
            end = max(end, y1)
        covered += (right - left) * height
    return min(covered / max(area(bbox), 1e-9), 1.0)


def region_stats(bbox, words, image_boxes) -> dict:
    inside = [w for w in words if center_in(w.bbox, bbox, pad=1.0)]
    chars = sum(len(w.text) for w in inside)
    text_area = sum(area(w.bbox) for w in inside)
    return {"words": len(inside), "chars": chars,
            "text_cover": round(text_area / max(area(bbox), 1e-9), 4),
            "raster_cover": round(_raster_cover(bbox, image_boxes), 4)}


def route_page(page_no: int, docling_page: dict, words, image_boxes, page_size) -> list[Region]:
    """한 쪽의 영역 목록과 경로를 돌려준다. words: common.Word 목록, image_boxes: 쪽 좌표 그림 bbox 목록."""
    regions: list[Region] = []
    tables = docling_page.get("tables", [])
    full = [0.0, 0.0, *map(float, page_size)] if page_size and all(page_size) else None
    page_raster_cover = _raster_cover(full, image_boxes) if full else 0.0
    page_chars = sum(len(w.text) for w in words)
    scanned = page_chars < SCAN_MAX_CHARS and page_raster_cover >= SCAN_MIN_RASTER_COVER
    if scanned and not tables:
        return [Region(f"p{page_no:04d}_s01", page_no, "scanned_page", full, "image_model",
                       "no_text_full_page_image", {"chars": page_chars, "raster_cover": round(page_raster_cover, 4)})]

    for i, t in enumerate(tables, 1):
        st = region_stats(t["bbox"], words, image_boxes)
        if st["raster_cover"] > 0.6 and (scanned or page_raster_cover >= FULL_PAGE_RASTER_COVER
                                         or st["text_cover"] < 0.02):
            route, reason = "image_model", "raster_table_region"
        elif not st["words"]:
            route, reason = "image_model", "no_pdf_text_in_region"
        else:
            route, reason = "pdf_text", "pdf_words_present"
        regions.append(Region(f"p{page_no:04d}_t{i:02d}", page_no, "table", t["bbox"], route, reason, st, t))
    page_area = area(full) if full else 1.0
    fi = 0
    for p in docling_page.get("pictures", []):
        if any(coverage(p["bbox"], t["bbox"]) > 0.5 for t in tables):
            continue  # 표 영역과 겹치는 그림은 표가 맡는다
        fi += 1
        st = region_stats(p["bbox"], words, image_boxes)
        label = (p.get("label") or "").lower()
        if area(p["bbox"]) / page_area < 0.015:
            route, reason = "register_only", "small_picture"
        elif label in REGISTER_ONLY_LABELS:
            route, reason = "register_only", f"label_{label}"
        else:
            route, reason = "figure", f"label_{label or 'unknown'}"
        st["label"] = p.get("label")
        st["confidence"] = p.get("confidence")
        regions.append(Region(f"p{page_no:04d}_f{fi:02d}", page_no, "picture", p["bbox"], route, reason, st, p))
    return regions


def summarize_routes(regions: list[Region]) -> dict:
    out: dict = {}
    for r in regions:
        out[r.route] = out.get(r.route, 0) + 1
    return out
