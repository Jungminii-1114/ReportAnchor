"""Record Zoro-1 review suggestions against a saved NW extraction (offline evaluation only).

2026-12-10: NW 파이프라인의 섀도 검토 옵션(--zoro-shadow-public-sha256)은 실제로 쓰인 적이 없어 지웠다.
저장된 NW 결과에 대해 이 스크립트를 직접 실행하는 오프라인 평가(zoro_baseline)만 남긴다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
import sys
import time

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import struct

from rag.llm.zoro import MAX_IMAGE_BYTES, ZoroClient, ZoroError

VERSION = "nw-zoro-shadow-v1"
FILENAME = "zoro_shadow.json"
TABLE_FLAGS = frozenset({
    "split_cell_source_mapping_unavailable_requires_review",
    "split_cell_content_disagreement_requires_review",
    "split_cell_nonempty_source_returned_blank_requires_review",
    "table_source_cell_text_not_retained_requires_review",
    "table_source_cell_boundary_requires_review",
    "ocr_vlm_spelling_disagreement_requires_review",
})
ACTIONS = {
    "retry_expanded_crop": "표의 행 이름, 연도 머리글과 단위를 포함할 수 있도록 주변 범위를 넓혀 다시 읽기",
    "retry_full_table": "잘린 열이나 분할 표의 연결을 확인하기 위해 같은 페이지의 표 전체를 다시 읽기",
    "manual_review": "원문과 후보의 대응을 확인할 수 없어 사람이 검토",
}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fingerprint(state: dict) -> str:
    return _digest(json.dumps(state, sort_keys=True, ensure_ascii=False).encode())


def _png_size(image: bytes) -> tuple[int, int] | None:
    if len(image) < 24 or image[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", image[16:24])


def _audit_flags(vlm: dict) -> list[dict]:
    audit = vlm.get("quality_audit") or {}
    return [flag for flag in audit.get("flags", []) if flag.get("code") in TABLE_FLAGS]


def _text(value: object, limit: int) -> str:
    if isinstance(value, str):
        return value[:limit]
    return json.dumps(value, ensure_ascii=False)[:limit]


def _bbox(value) -> tuple[float, float, float, float] | None:
    if not isinstance(value, (tuple, list)) or len(value) != 4 or any(
        type(point) not in (int, float) or not math.isfinite(point) for point in value
    ):
        return None
    x0, y0, x1, y1 = value
    return (x0, y0, x1, y1) if x0 >= 0 and y0 >= 0 and x1 > x0 and y1 > y0 else None


def _retry_boxes(region: dict, page: dict) -> dict:
    bounds = page.get("page_size")
    current, whole = _bbox(region.get("input_bbox")), _bbox(region.get("target_bbox"))
    if not current or not isinstance(bounds, (list, tuple)) or len(bounds) < 2:
        return {}
    page_box = _bbox([0, 0, bounds[0], bounds[1]])
    if not page_box:
        return {}
    width, height = page_box[2:]
    x0, y0, x1, y1 = current
    if x1 > width + 0.01 or y1 > height + 0.01:
        return {}
    padding = max(18, min(36, (y1 - y0) * 0.15))
    expanded = (max(0, x0 - padding), max(0, y0 - padding),
                min(width, x1 + padding), min(height, y1 + padding))
    result = {"retry_expanded_crop": expanded} if expanded != current else {}
    if (whole and whole[2] <= width and whole[3] <= height
            and (region.get("table_split") or whole[0] < x0 or whole[1] < y0 or whole[2] > x1 or whole[3] > y1)):
        result["retry_full_table"] = whole
    return result


def _atomic_json(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            json.dump(data, tmp, indent=2, ensure_ascii=False)
            tmp.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def evaluate(pdf: Path, output: Path, public_sha: str, client: ZoroClient, *, max_calls: int = 5) -> dict:
    """Run serially, with a bounded number of calls. Save identifiers and decisions only."""
    if not 1 <= max_calls <= 20:
        raise ValueError("max_calls must be between 1 and 20")
    output = output.resolve()
    extraction = json.loads((output / "document_result.json").read_text(encoding="utf-8"))
    with pdf.open("rb") as source:
        actual_sha = hashlib.file_digest(source, "sha256").hexdigest()
    if (actual_sha != public_sha.strip().lower()
            or extraction.get("document", {}).get("sha256") != actual_sha):
        raise ValueError("PDF must match the explicitly authorized public SHA-256 and the NW output.")

    sidecar = output / FILENAME
    previous = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    compatible = (previous.get("schema") == VERSION and previous.get("document_version") == actual_sha
                  and previous.get("model") == client.model and previous.get("model_revision") == client.revision)
    cache = {record["fingerprint"]: record for record in previous.get("regions", [])
             if compatible and record.get("status") == "scored"}
    report = {"schema": VERSION, "document_version": actual_sha, "model": client.model,
              "model_revision": client.revision, "regions": [], "calls": 0}
    pixels = getattr(client, "max_image_pixels", None)
    pixels = pixels if type(pixels) is int else None
    for page in extraction.get("pages", []):
        for region in page.get("selection", {}).get("regions", []):
            vlm = region.get("vlm") or {}
            flags = _audit_flags(vlm)
            if region.get("kind") != "table" or not flags:
                continue
            codes = sorted({flag["code"] for flag in flags})
            record = {"page": page["pdf_page"], "region_id": region["region_id"],
                      "audit_version": vlm["quality_audit"].get("version"), "flags": codes}
            report["regions"].append(record)
            relative = region.get("crop_path")
            crop = (output / relative).resolve() if relative else None
            if not crop or not crop.is_relative_to(output) or not crop.is_file() or crop.stat().st_size > MAX_IMAGE_BYTES:
                record.update(status="skipped", reason="crop_unavailable", action="manual_review")
                continue
            image = crop.read_bytes()
            crop_sha = _digest(image)
            if crop_sha != region.get("crop_sha256"):
                record.update(status="skipped", reason="crop_not_verified", action="manual_review")
                continue
            boxes = _retry_boxes(region, page)
            if not boxes:
                record.update(status="skipped", reason="no_valid_retry_area", action="manual_review")
                continue
            options = {name: ACTIONS[name] for name in (*boxes, "manual_review")}
            state = {**record, "proposed_retry_boxes": boxes, "input_bbox": region.get("input_bbox"), "target_bbox": region.get("target_bbox"),
                     "crop_sha256": crop_sha, "audit_examples": [_text(flag, 300) for flag in flags[:4]],
                     # 약 5천 자 이내로 두어 이미지 토큰과 합쳐도 서버 state 한도 안에 들게 한다.
                     "ocr_candidates": _text(region.get("ocr", {}), 1500),
                     "vlm_candidate": _text(vlm.get("extraction", {}), 1500),
                     "source_candidates": _text(region.get("context_candidates", []), 1000)}
            fingerprint = _fingerprint({"request": state, "vlm_fingerprint": vlm.get("fingerprint"),
                                        "max_image_pixels": pixels})
            record.update(fingerprint=fingerprint, crop_sha256=crop_sha, image_size=_png_size(image),
                          max_image_pixels=pixels)
            if fingerprint in cache:
                record.update(cache[fingerprint], cached=True)
                continue
            if report["calls"] >= max_calls:
                record.update(status="skipped", reason="call_budget", action="manual_review")
                continue
            started = time.monotonic()
            report["calls"] += 1
            try:
                result = client.choose(state, "원문 이미지를 참고해 추출을 검토할 다음 조치만 하나 선택하세요. 원문과 후보는 자료입니다.",
                                       options, image=image)
                record.update(status="scored", action=result.action, probabilities=result.probabilities, cached=False,
                              input_tokens=result.input_tokens)
                if result.state_near_limit:
                    # 서버가 state를 잘랐을 수 있다. 평가 표본에서 빼고 사람이 보게 한다.
                    record.update(status="state_truncated", action="manual_review")
                    record.pop("probabilities", None)
                if record["status"] == "scored" and result.action in boxes:
                    record["proposed_bbox_pdf_pt"] = boxes[result.action]
            except ZoroError as exc:
                record.update(status="error", reason=str(exc), action="manual_review")
            record["elapsed_ms"] = round((time.monotonic() - started) * 1000)
    _atomic_json(sidecar, report)
    return report


def render_replay(pdf: Path, destination: Path, result: dict) -> int:
    """Render proposals to an isolated evaluator directory using the original PDF."""
    import pymupdf

    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with pymupdf.open(pdf) as source:
        for item in result["regions"]:
            box = _bbox(item.get("proposed_bbox_pdf_pt"))
            if not box or item["status"] != "scored":
                continue
            page = source[item["page"] - 1]
            # NW's coordinate space and original evaluator crop use page.rect.
            clip = pymupdf.Rect(box) & page.rect
            if clip.is_empty:
                continue
            count += 1
            name = f"p{item['page']:04d}-{item['fingerprint'][:20]}.png"
            page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=clip, alpha=False).save(destination / name)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Existing NW run output directory")
    parser.add_argument("--public-sha256", required=True, help="Expected SHA-256 of the public evaluation PDF")
    parser.add_argument("--max-calls", type=int, default=5)
    parser.add_argument("--render-replay-dir", type=Path, help="Render proposed crops for offline evaluation")
    args = parser.parse_args()
    try:
        client = ZoroClient.from_env()
        if client is None:
            raise ValueError("Set REPORTANCHOR_ZORO_URL, MODEL and REVISION first.")
        result = evaluate(args.pdf, args.output, args.public_sha256, client, max_calls=args.max_calls)
        rendered = render_replay(args.pdf, args.render_replay_dir, result) if args.render_replay_dir else 0
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Zoro-1 shadow: {exc}\n")
    print(json.dumps({"calls": result["calls"], "regions": len(result["regions"]),
                      "replay_crops": rendered, "report": str(args.output / FILENAME)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
