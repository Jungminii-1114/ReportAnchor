"""코어 테스트용 합성 PDF와 Docling 정규화 픽스처(테스트 안에서 생성)."""
from __future__ import annotations

from pathlib import Path

import pymupdf

# 3x3 표: 머리글 행 + 본문 2행. 칸 좌표(쪽 좌표)
X = [72, 172, 272, 372]
Y = [200, 230, 260, 290]
TEXTS = [["구분", "2024", "2025"], ["예산", "1,200", "1,350"], ["결산", "1,180", "△20"]]


def cell_box(r, c):
    return [X[c], Y[r], X[c + 1], Y[r + 1]]


def text_box(r, c):
    """Docling(do_cell_matching)처럼 칸 안 글자 영역만 bbox로 준다."""
    x0, y0, x1, y1 = cell_box(r, c)
    return [x0 + 6, y0 + 8, x1 - 30, y1 - 8]


def make_table_pdf(path: Path, *, with_title=True, with_unit=True, scan_page=True) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    if with_title:
        page.insert_text((72, 170), "<표 1> 연도별 예산", fontname="korea", fontsize=11)
    if with_unit:
        page.insert_text((300, 190), "(단위: 백만원)", fontname="korea", fontsize=9)
    for r in range(3):
        for c in range(3):
            page.draw_rect(pymupdf.Rect(cell_box(r, c)), color=(0, 0, 0), width=0.5)
            x0, y0, _, _ = cell_box(r, c)
            page.insert_text((x0 + 8, y0 + 19), TEXTS[r][c], fontname="korea", fontsize=10)
    page.insert_text((72, 400), "본문 문단입니다. " * 10, fontname="korea", fontsize=10)
    if scan_page:
        p2 = doc.new_page(width=595, height=842)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 280), False)
        pix.clear_with(230)
        p2.insert_image(p2.rect, stream=pix.tobytes("png"))
    doc.save(path)
    return path


def docling_page(*, broken=False, drop_bbox_cell=None, picture=None) -> dict:
    cells = []
    for r in range(3):
        for c in range(3):
            cells.append({"text": TEXTS[r][c], "row": r, "col": c, "row_span": 1, "col_span": 1,
                          "bbox": None if (r, c) == drop_bbox_cell else text_box(r, c),
                          "column_header": r == 0, "row_header": False})
    if broken:
        # Docling이 '구분'을 2행 병합으로 잡아 (1,0) '예산'과 겹치게 만든 경우
        cells[0]["row_span"] = 2
    page = {"size": [595, 842], "texts": [],
            "tables": [{"ref": "#/tables/0", "bbox": [X[0], Y[0], X[-1], Y[-1]], "num_rows": 3, "num_cols": 3,
                        "caption_text": None, "cells": cells}],
            "pictures": []}
    if picture:
        page["pictures"].append(picture)
    return page


def fixture_pages(**kw) -> dict[int, dict]:
    return {1: docling_page(**kw), 2: {"size": [595, 842], "tables": [], "pictures": [], "texts": []}}
