"""PyMuPDF로 쪽 지표를 재고 매니페스트의 Quick 유형과 비교한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pymupdf

from eval.table_vlm_proto.common import BENCH_DIR, area, intersect
from eval.table_vlm_proto.corpus_manifest import (
    TIERS,
    documents_for_tier,
    load_manifest,
    local_path,
    pages_for_tier,
    quick_pages,
)


def profile_page(page: pymupdf.Page) -> dict:
    """쪽에서 글자, 단어, 그림, 도형, 표를 세어 유형 후보를 만든다."""
    page_box = page.rect * page.derotation_matrix
    page_area = area(page_box)
    foreground = set()
    full_page_image_ratio = 0.0
    for image in page.get_image_info():
        box = intersect(page_box, image["bbox"])
        ratio = area(box) / page_area
        if ratio >= 0.85:
            full_page_image_ratio = max(full_page_image_ratio, ratio)
        elif ratio > 0:
            foreground.add(tuple(box))
    image_ratio = _covered_area(foreground) / page_area

    char_count = sum(not char.isspace() for char in page.get_text())
    drawings = page.get_drawings()
    tables = page.find_tables(paths=drawings).tables
    types = set()
    labels = []
    if char_count < 30 and full_page_image_ratio >= 0.85:
        types.add(6)
        labels.append("scanned")
    if image_ratio >= 0.12:
        if char_count >= 200:
            types.add(3)
            labels.append("image_in_text")
        else:
            types.add(5)
            labels.append("infographic_or_photo")
    if tables:
        types.update(2 if _complex_table(table) else 1 for table in tables)
        labels.append("table")
    if len(drawings) >= 80:
        types.update((4, 5))
        labels.append("vector_heavy")
    if char_count >= 200 and image_ratio < 0.02 and len(drawings) < 15 and not tables:
        types.add(7)
        labels.append("text_only")

    return {
        "page": page.number + 1,
        "char_count": char_count,
        "word_count": len(page.get_text("words")),
        "foreground_image_ratio": round(image_ratio, 6),
        "full_page_image_ratio": round(full_page_image_ratio, 6),
        "drawing_count": len(drawings),
        "table_count": len(tables),
        "candidate_types": sorted(types),
        "candidate_labels": labels,
    }


def profile_pdf(path, pages=None, *, expected_types=None) -> list[dict]:
    """선택한 PDF 쪽과 Quick 지정 유형의 일치 여부를 반환한다."""
    expected_by_page = {}
    for kind, page_numbers in (expected_types or {}).items():
        for number in page_numbers:
            expected_by_page.setdefault(number, []).append(int(kind))

    with pymupdf.open(path) as document:
        if not document.is_pdf:
            raise ValueError(f"PDF 파일이 아닙니다: {path}")
        page_numbers = list(range(1, len(document) + 1) if pages is None else pages)
        if any(not 1 <= number <= len(document) for number in page_numbers):
            raise ValueError(f"쪽 번호는 1~{len(document)} 범위여야 합니다: {path}")

        rows = []
        for number in page_numbers:
            profile = profile_page(document[number - 1])
            expected = sorted(set(expected_by_page.get(number, [])))
            profile["expected_types"] = expected
            profile["agree"] = set(expected).issubset(profile["candidate_types"]) if expected else None
            rows.append(profile)
        return rows


def _covered_area(boxes) -> float:
    """겹치는 그림의 사각형을 한 번만 세어 전경 면적을 구한다."""
    edges = sorted({edge for x0, _, x1, _ in boxes for edge in (x0, x1)})
    covered = 0.0
    for left, right in zip(edges, edges[1:]):
        intervals = sorted((y0, y1) for x0, y0, x1, y1 in boxes if x0 <= left and right <= x1)
        top = float("-inf")
        height = 0.0
        for y0, y1 in intervals:
            height += max(0.0, y1 - max(y0, top))
            top = max(top, y1)
        covered += (right - left) * height
    return covered


def _complex_table(table):
    """외부 머리글이나 병합 셀의 흔적이 있는 표인지 확인한다."""
    if table.header.external:
        return True
    return any(sum(cell is not None for cell in row.cells) != table.col_count for row in table.rows)


def main(argv=None) -> int:
    """코퍼스 티어 또는 지정 PDF를 분석해 JSON과 요약 표를 출력한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=TIERS, default="quick")
    parser.add_argument("--pdf", type=Path, help="단일 PDF 경로")
    parser.add_argument("--pages", help="쉼표로 구분한 1부터 시작하는 쪽 번호")
    parser.add_argument("--out", type=Path, help="결과 JSON 경로")
    args = parser.parse_args(argv)
    if args.pages is not None and args.pdf is None:
        parser.error("--pages에는 --pdf가 필요합니다.")
    try:
        pages = [int(number) for number in args.pages.split(",")] if args.pages is not None else None
    except ValueError:
        parser.error("--pages에는 쉼표로 구분한 정수를 입력해야 합니다.")

    manifest = load_manifest()
    if args.pdf is None:
        targets = [
            (doc["id"], local_path(doc), pages_for_tier(doc, args.tier), quick_pages(doc))
            for doc in documents_for_tier(manifest, args.tier)
        ]
    else:
        doc_id = args.pdf.stem
        doc = next((item for item in manifest["documents"] if item["id"] == doc_id), {})
        targets = [(doc_id, args.pdf, pages, quick_pages(doc))]

    rows = []
    errors = []
    for doc_id, path, selected_pages, expected in targets:
        try:
            profiles = profile_pdf(path, selected_pages, expected_types=expected)
            rows.extend({"doc_id": doc_id, **profile} for profile in profiles)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({"doc_id": doc_id, "path": str(path), "error": str(exc)})

    print("doc_id\tpage\tchars\twords\timages\tfull_page\tdrawings\ttables\texpected\tcandidates\tagree")
    for row in rows:
        expected = ",".join(map(str, row["expected_types"])) or "-"
        candidates = ",".join(map(str, row["candidate_types"])) or "-"
        agree = "-" if row["agree"] is None else str(row["agree"]).lower()
        print(
            f"{row['doc_id']}\t{row['page']}\t{row['char_count']}\t{row['word_count']}\t"
            f"{row['foreground_image_ratio']:.1%}\t{row['full_page_image_ratio']:.1%}\t"
            f"{row['drawing_count']}\t{row['table_count']}\t{expected}\t{candidates}\t{agree}"
        )
    for error in errors:
        print(f"{error['doc_id']}\tfailed\t{error['error']}")

    output = args.out or BENCH_DIR / f"profile_{args.tier}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"tier": args.tier, "pages": rows, "errors": errors}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

