"""PyMuPDF로 합성 PDF와 정답을 함께 생성한다."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymupdf as pdf

from .table_build import grid_size, header_path, link_headers, make_cell, table_id_for


SYNTH_GENERATOR_VERSION = 2

_FONT_DIR = Path("C:/Windows/Fonts")
_FONT_RESOURCE = "SynthFont"
_FALLBACK_FONT = "korea"
_FONT_SUFFIXES = {".ttf", ".otf", ".ttc"}
_INK = (0.12, 0.17, 0.22)
_SERIES_COLORS = (
    (0.14, 0.39, 0.62),
    (0.77, 0.34, 0.15),
    (0.19, 0.49, 0.36),
    (0.48, 0.32, 0.61),
)
_TABLE_BBOX_KEY = "SynthTableBBox"
_ROW_HEIGHT = 32
_SCAN_DPI = 120
_SCAN_NOISE = 0.04
_SCAN_ANGLE = 0.6


@lru_cache(maxsize=2)
def _font_for_directory(directory: Path) -> tuple[Path | None, pdf.Font | None]:
    """후보 우선순위에 따라 설치된 한글 글꼴과 메트릭을 고른다."""
    preferred = [directory / name for name in ("malgun.ttf", "NanumGothic.ttf")]
    for pattern in ("NotoSansKR*", "NotoSansCJK*"):
        preferred.extend(sorted(
            (path for path in directory.glob(pattern) if path.suffix.lower() in _FONT_SUFFIXES),
            key=lambda path: path.name.casefold(),
        ))
    for path in preferred:
        if path.is_file():
            return path, pdf.Font(fontfile=str(path))
    return None, None


def _new_text_page(doc: pdf.Document, *, width: float, height: float) -> pdf.Page:
    """합성 글자를 넣을 쪽을 만들고 선택한 글꼴을 등록한다."""
    page = doc.new_page(width=width, height=height)
    path, _ = _font_for_directory(_FONT_DIR)
    if path is not None:
        page.insert_font(fontname=_FONT_RESOURCE, fontfile=str(path))
    return page


def _save_text_pdf(doc: pdf.Document, path: Path) -> None:
    """필요한 글리프만 포함한 합성 PDF를 저장한다."""
    font_path, _ = _font_for_directory(_FONT_DIR)
    if font_path is not None:
        doc.subset_fonts()
    doc.save(path, garbage=4, deflate=True, no_new_id=True, reproducible=True)


def _text_width(text: str, size: float) -> float:
    """PDF에 등록한 글꼴의 한 줄 너비를 구한다."""
    _, font = _font_for_directory(_FONT_DIR)
    if font is not None:
        return font.text_length(text, fontsize=size)
    return pdf.get_text_length(text, fontname=_FALLBACK_FONT, fontsize=size)


def _draw_text(page, text: str, x: float, y: float, size: float, *, align: float = 0) -> list[float]:
    """한 줄을 정렬해 쓰고 등록한 글꼴의 메트릭으로 글자 영역을 구한다."""
    _, font = _font_for_directory(_FONT_DIR)
    fontname = _FONT_RESOURCE if font is not None else _FALLBACK_FONT
    ascender, descender = (font.ascender, font.descender) if font is not None else (1.0, -0.2)
    width = _text_width(text, size)
    left = x - width * align
    page.insert_text((left, y), text, fontname=fontname, fontsize=size, color=_INK)
    return [left, y - size * ascender, left + width, y - size * descender]


def _table_cells(spec: dict, page_no: int) -> tuple[list[dict], int, int]:
    """병합으로 이미 채워진 위치를 건너뛰며 표의 격자를 만든다."""
    header_rows = spec["header_rows"]
    rows = [*header_rows, *spec["body_rows"]]
    row_header_col = spec.get("row_header_col", True)
    table_id = table_id_for(page_no, 1)
    cells = []
    occupied = set()
    for row, values in enumerate(rows):
        col = 0
        for value in values:
            while (row, col) in occupied:
                col += 1
            cell = {"text": value} if isinstance(value, str) else value
            row_span = cell.get("rs", 1)
            col_span = cell.get("cs", 1)
            if row_span < 1 or col_span < 1 or row + row_span > len(rows):
                raise ValueError(f"잘못된 병합 범위: {table_id}, 행 {row}, 열 {col}")
            covered = {
                (r, c)
                for r in range(row, row + row_span)
                for c in range(col, col + col_span)
            }
            if occupied & covered:
                raise ValueError(f"겹치는 병합 셀: {table_id}, 행 {row}, 열 {col}")
            occupied.update(covered)
            cells.append(make_cell(
                table_id, row, col, cell["text"], row_span=row_span, col_span=col_span,
                is_header=row < len(header_rows) or (row_header_col and col == 0),
            ))
            col += col_span

    num_rows, num_cols = grid_size(cells)
    if not cells or num_rows != len(rows) or len(occupied) != num_rows * num_cols:
        raise ValueError(f"직사각형을 이루지 않는 표: {table_id}")
    link_headers(cells, infer_row_headers=False)
    return cells, num_rows, num_cols


def make_table_pdf(path: Path, specs: list[dict]) -> list[dict]:
    """쪽마다 표를 그린다. 병합 본문은 머리글과 같은 셀 dict로 지정한다."""
    gold = []
    with pdf.open() as doc:
        for page_no, spec in enumerate(specs, start=1):
            cells, num_rows, num_cols = _table_cells(spec, page_no)
            width = max(595, 44 * num_cols + 88)
            table_bbox = pdf.Rect(44, 96, width - 44, 96 + num_rows * _ROW_HEIGHT)
            page = _new_text_page(doc, width=width, height=max(842, table_bbox.y1 + 82))

            title_text = spec["title"]
            title = {"text": title_text, "bbox": _draw_text(page, title_text, table_bbox.x0, 52, 17)}
            unit = None
            if spec.get("unit") is not None:
                unit_text = f"(단위: {spec['unit']})"
                unit = {"text": unit_text, "bbox": _draw_text(page, unit_text, table_bbox.x1, 79, 10, align=1)}

            first_weight = 1.7 if spec.get("row_header_col", True) and num_cols > 1 else 1
            col_width = table_bbox.width / (num_cols + first_weight - 1)
            edges = [table_bbox.x0]
            edges.extend(table_bbox.x0 + (col - 1 + first_weight) * col_width for col in range(1, num_cols))
            edges.append(table_bbox.x1)

            borders = spec["borders"]
            if borders not in {"full", "none", "outer"}:
                raise ValueError(f"지원하지 않는 표 테두리: {borders}")
            if borders == "outer":
                page.draw_rect(table_bbox, color=_INK, width=0.55)

            by_id = {cell["cell_id"]: cell for cell in cells}
            gold_cells = []
            for cell in cells:
                row, col = cell["row"], cell["col"]
                rect = pdf.Rect(
                    edges[col], table_bbox.y0 + row * _ROW_HEIGHT,
                    edges[col + cell["col_span"]], table_bbox.y0 + (row + cell["row_span"]) * _ROW_HEIGHT,
                )
                if borders == "full":
                    page.draw_rect(rect, color=_INK, width=0.55)
                text = cell["text"]
                if text:
                    size = min(11, (rect.width - 12) / _text_width(text, 1))
                    _draw_text(page, text, (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2 + size * 0.4, size, align=0.5)
                gold_cells.append({
                    "row": row, "col": col, "row_span": cell["row_span"], "col_span": cell["col_span"],
                    "text": text, "is_header": cell["is_header"], "bbox": list(rect),
                    "header_path": header_path(cell, by_id),
                })

            if spec.get("footnote"):
                _draw_text(page, spec["footnote"], table_bbox.x0, table_bbox.y1 + 25, 10)

            # 선이 없는 표도 사본에서 같은 영역을 찾을 수 있게 쪽에 좌표를 기록한다.
            coords = " ".join(str(coord) for coord in table_bbox)
            doc.xref_set_key(page.xref, _TABLE_BBOX_KEY, f"[{coords}]")
            gold.append({
                "page": page_no, "table_bbox": list(table_bbox), "title": title, "unit": unit,
                "cells": gold_cells, "num_rows": num_rows, "num_cols": num_cols,
            })
        _save_text_pdf(doc, path)
    return gold


def default_table_specs() -> list[dict]:
    """가상의 한국어 예산·통계 표 다섯 가지를 돌려준다."""
    return [
        {
            "title": "생활 기반 사업비", "unit": "백만원", "borders": "full", "row_header_col": True,
            "header_rows": [[
                {"text": label, "cs": 1, "rs": 1} for label in ("구분", "본예산", "추경", "확정액", "증감")
            ]],
            "body_rows": [
                ["쉼터 조성", "1,240", "240", "1,480", "240"],
                ["보행 정비", "1,560", "△160", "1,400", "△160"],
                ["골목 조명", "680", "0", "680", "0"],
            ],
            "footnote": "주: 모든 수치는 합성 자료임.",
        },
        {
            "title": "연도별 운영비", "unit": "억원", "borders": "full", "row_header_col": True,
            "header_rows": [
                [
                    {"text": "항목", "cs": 1, "rs": 2},
                    {"text": "2023년", "cs": 2, "rs": 1},
                    {"text": "2024년", "cs": 2, "rs": 1},
                ],
                [{"text": label, "cs": 1, "rs": 1} for label in ("예산", "결산", "예산", "결산")],
            ],
            "body_rows": [
                ["자료 정리", "12", "11", "17", "16"],
                ["공간 운영", "43", "40", "48", "46"],
                ["교육 지원", "24", "20", "25", "22"],
            ],
            "footnote": "주: 결산액은 가정값임.",
        },
        {
            "title": "분기별 방문 현황", "unit": "천 명", "borders": "none", "row_header_col": True,
            "header_rows": [[
                {"text": label, "cs": 1, "rs": 1} for label in ("시설", "1분기", "2분기", "3분기", "4분기")
            ]],
            "body_rows": [
                ["북쪽 전시장", "28", "35", "47", "29"],
                ["남쪽 자료관", "13", "19", "25", "16"],
                ["중앙 학습관", "34", "39", "43", "36"],
            ],
            "footnote": None,
        },
        {
            "title": "권역별 생활 서비스", "unit": None, "borders": "full", "row_header_col": True,
            "header_rows": [[{"text": label, "cs": 1, "rs": 1} for label in ("권역", "분야", "개소", "운영일")]],
            "body_rows": [
                [{"text": "동부", "rs": 2}, "교육", "7", "246"],
                ["돌봄", "11", "302"],
                [{"text": "서부", "rs": 2}, "교육", "9", "238"],
                ["돌봄", "13", "316"],
            ],
            "footnote": "주: 운영일은 연간 기준임.",
        },
        {
            "title": "월별 상담 집계", "unit": "건", "borders": "outer", "row_header_col": True,
            "header_rows": [[
                {"text": label, "cs": 1, "rs": 1} for label in ("유형", *(f"{month}월" for month in range(1, 10)))
            ]],
            "body_rows": [
                ["방문", "38", "42", "44", "59", "46", "53", "61", "48", "52"],
                ["전화", "97", "89", "102", "96", "112", "121", "104", "98", "109"],
                ["온라인", "75", "83", "81", "88", "92", "87", "106", "99", "114"],
            ],
            "footnote": "주: 집계 기간은 1월부터 9월까지임.",
        },
    ]


def _load_page(doc, page_no: int):
    """1부터 시작하는 번호로 쪽을 불러온다."""
    if not 1 <= page_no <= len(doc):
        raise ValueError(f"범위를 벗어난 쪽 번호: {page_no}")
    return doc.load_page(page_no - 1)


def rasterize_region(pdf_path: Path, page: int, bbox, dpi: int = 150) -> bytes:
    """1부터 시작하는 쪽 번호와 pt 좌표로 PDF 영역을 PNG로 그린다."""
    with pdf.open(pdf_path) as doc:
        return _load_page(doc, page).get_pixmap(clip=pdf.Rect(bbox), dpi=dpi).tobytes("png")


def make_image_table_copy(pdf_path: Path, out_path: Path, dpi: int = 150) -> list[dict]:
    """합성 표 PDF에서 표 안의 글자와 선을 제자리에 있는 PNG로 바꾼다."""
    images = []
    with pdf.open(pdf_path) as doc:
        for page_no, page in enumerate(doc, start=1):
            kind, coords = doc.xref_get_key(page.xref, _TABLE_BBOX_KEY)
            if kind != "array":
                raise ValueError(f"합성 표 영역이 기록되지 않은 쪽: {page_no}")
            rect = pdf.Rect([float(coord) for coord in coords[1:-1].split()])
            image = page.get_pixmap(clip=rect, dpi=dpi).tobytes("png")
            page.add_redact_annot(rect, fill=False, cross_out=False)
            page.apply_redactions(
                images=pdf.PDF_REDACT_IMAGE_NONE,
                graphics=pdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
            )
            page.insert_image(rect, stream=image, keep_proportion=False)
            images.append({"page": page_no, "image_bbox": list(rect)})
        doc.save(out_path, garbage=4, deflate=True, no_new_id=True, reproducible=True)
    return images


def _write_scan(pdf_path: Path, out_path: Path, pages, dpi: int, noise: float, angle: float) -> list[pdf.Matrix]:
    """스캔 사본을 쓰고 원본에서 스캔 쪽으로 옮기는 변환 행렬을 반환한다."""
    if dpi <= 0 or not 0 <= noise <= 1:
        raise ValueError("dpi는 양수, noise는 0과 1 사이여야 한다.")
    rng = np.random.default_rng(0)
    zoom = dpi / 72
    matrix = pdf.Matrix(zoom, zoom).prerotate(angle)
    transforms = []
    with pdf.open(pdf_path) as source, pdf.open() as result:
        for page_no in range(1, len(source) + 1) if pages is None else pages:
            page = _load_page(source, page_no)
            pixmap = page.get_pixmap(matrix=matrix, colorspace=pdf.csRGB, alpha=False)
            # 렌더링 픽셀 좌표에서 이미지 원점을 빼고 PDF 포인트로 환산한다.
            transforms.append(matrix * pdf.Matrix(1 / zoom, 0, 0, 1 / zoom, -pixmap.x / zoom, -pixmap.y / zoom))
            pixel_count = pixmap.width * pixmap.height
            spots = round(pixel_count * noise)
            if spots:
                pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).copy().reshape(pixel_count, 3)
                indices = rng.choice(pixel_count, size=spots, replace=False)
                pixels[indices] = rng.integers(0, 2, size=(spots, 1), dtype=np.uint8) * 255
                pixmap = pdf.Pixmap(pdf.csRGB, pixmap.width, pixmap.height, pixels.tobytes(), False)
            output = result.new_page(width=pixmap.width / zoom, height=pixmap.height / zoom)
            output.insert_image(output.rect, pixmap=pixmap, keep_proportion=False)
        result.save(out_path, garbage=4, deflate=True, no_new_id=True, reproducible=True)
    return transforms


def make_scan_copy(
    pdf_path: Path, out_path: Path, pages=None,
    dpi: int = _SCAN_DPI, noise: float = _SCAN_NOISE, angle: float = _SCAN_ANGLE,
) -> None:
    """지정한 1 기반 쪽들을 입력 순서대로 기울여 이미지 전용 PDF로 만든다."""
    _write_scan(pdf_path, out_path, pages, dpi, noise, angle)


def _scan_gold(table_gold: list[dict], transforms: list[pdf.Matrix]) -> list[dict]:
    """표와 글자의 bbox를 기울어진 스캔 쪽 좌표에 맞춘다."""
    gold = []
    for table, transform in zip(table_gold, transforms, strict=True):
        scanned = {**table, "table_bbox": list(pdf.Rect(table["table_bbox"]) * transform)}
        scanned["cells"] = [
            {**cell, "bbox": list(pdf.Rect(cell["bbox"]) * transform)}
            for cell in table["cells"]
        ]
        for key in ("title", "unit"):
            item = table[key]
            if item is not None:
                scanned[key] = {**item, "bbox": list(pdf.Rect(item["bbox"]) * transform)}
        gold.append(scanned)
    return gold


def _value_text(value: int | float) -> str:
    """차트 값에 천 단위 구분을 적용한다."""
    return f"{value:,}"


def _chart_width(spec: dict) -> float:
    """범주, 값 라벨, 범례가 들어갈 차트 너비를 구한다."""
    category_width = max(_text_width(category, 10) + 16 for category in spec["categories"])
    label_width = max(
        (_text_width(_value_text(value), 9) + 8
         for series in spec["series"] if series["labeled"] for value in series["values"]),
        default=24,
    )
    slot_width = max(68, category_width, label_width * len(spec["series"]) / 0.76)
    legend_width = sum(_text_width(series["name"], 10) + 36 for series in spec["series"])
    text_width = max(_text_width(spec["title"], 17), _text_width(spec.get("note") or "", 9))
    return max(560, slot_width * len(spec["categories"]) + 104, legend_width + 40, text_width + 40)


def _draw_chart(page, rect: pdf.Rect, spec: dict, kind: str) -> dict:
    """벡터 차트를 그리며 값 라벨과 전체 값의 정답을 기록한다."""
    if kind not in {"bar", "line"}:
        raise ValueError(f"지원하지 않는 차트 유형: {kind}")
    categories = spec["categories"]
    series = spec["series"]
    if not categories or not series or any(len(item["values"]) != len(categories) for item in series):
        raise ValueError("차트에는 범주와 계열이 필요하며 계열마다 범주 수만큼 값이 있어야 한다.")
    values = [value for item in series for value in item["values"]]
    y_max = spec["y_max"]
    if not math.isfinite(y_max) or y_max <= 0 or any(not math.isfinite(value) or value > y_max for value in values):
        raise ValueError("y_max는 양수여야 하며 모든 값은 유한하고 y_max 이하여야 한다.")
    y_min = min(0, min(values))
    if y_min < 0:
        y_min -= (y_max - y_min) * 0.1

    _draw_text(page, spec["title"], rect.x0 + 20, rect.y0 + 28, 17)
    _draw_text(page, spec["unit"], rect.x0 + 20, rect.y0 + 70, 10)
    if spec.get("note"):
        _draw_text(page, spec["note"], rect.x0 + 20, rect.y1 - 14, 9)

    plot = pdf.Rect(rect.x0 + 76, rect.y0 + 92, rect.x1 - 28, rect.y1 - 56)
    step = plot.width / len(categories)
    centers = [plot.x0 + (index + 0.5) * step for index in range(len(categories))]
    y_scale = plot.height / (y_max - y_min)
    zero_y = plot.y0 + y_max * y_scale

    for index in range(5):
        value = y_max - index * (y_max - y_min) / 4
        y = plot.y0 + (y_max - value) * y_scale
        page.draw_line((plot.x0, y), (plot.x1, y), color=(0.83, 0.86, 0.89), width=0.55)
        _draw_text(page, f"{value:,.6g}", plot.x0 - 8, y + 3, 9, align=1)
    page.draw_line((plot.x0, plot.y0), (plot.x0, plot.y1), color=_INK, width=0.8)
    page.draw_line((plot.x0, zero_y), (plot.x1, zero_y), color=_INK, width=0.8)
    for x, category in zip(centers, categories, strict=True):
        _draw_text(page, category, x, plot.y1 + 22, 10, align=0.5)

    printed_values = []
    all_values = []
    labels = []
    legend_x = rect.x0 + 20
    bar_step = step * 0.76 / len(series)
    bar_width = min(bar_step, 35)
    for index, item in enumerate(series):
        color = _SERIES_COLORS[index % len(_SERIES_COLORS)]
        name = item["name"]
        page.draw_rect(pdf.Rect(legend_x, rect.y0 + 44, legend_x + 12, rect.y0 + 51), color=None, fill=color)
        _draw_text(page, name, legend_x + 17, rect.y0 + 52, 10)
        legend_x += _text_width(name, 10) + 36

        points = []
        for x, category, value in zip(centers, categories, item["values"], strict=True):
            y = plot.y0 + (y_max - value) * y_scale
            if kind == "bar":
                x += (index - (len(series) - 1) / 2) * bar_step
                if value:
                    page.draw_rect(
                        pdf.Rect(x - bar_width * 0.43, min(y, zero_y), x + bar_width * 0.43, max(y, zero_y)),
                        color=None, fill=color,
                    )
            points.append((x, y))
            text = _value_text(value)
            record = {"series": name, "category": category, "value": text}
            all_values.append(record)
            if item["labeled"]:
                printed_values.append(record)
                labels.append((text, x, y))

        if kind == "line":
            if len(points) > 1:
                page.draw_polyline(points, color=color, width=2)
            for x, y in points:
                page.draw_circle((x, y), 3, color=color, fill=color)

    for text, x, y in labels:
        _draw_text(page, text, x, y - 7, 9, align=0.5)

    return {
        "title": spec["title"], "unit": spec["unit"], "legend": [item["name"] for item in series],
        "categories": list(categories), "printed_values": printed_values,
        "unlabeled_series": [item["name"] for item in series if not item["labeled"]], "all_values": all_values,
    }


def _make_chart_png(spec: dict, kind: str, scale: float) -> tuple[bytes, dict]:
    """차트를 한 쪽에 그린 뒤 지정한 배율로 PNG를 만든다."""
    dpi = round(72 * scale)
    if dpi < 1:
        raise ValueError("scale로 환산한 dpi는 1 이상이어야 한다.")
    with pdf.open() as doc:
        page = _new_text_page(doc, width=_chart_width(spec), height=340)
        gold = _draw_chart(page, page.rect, spec, kind)
        return page.get_pixmap(dpi=dpi).tobytes("png"), gold


def make_bar_chart_png(spec: dict, *, scale: float = 2.0) -> tuple[bytes, dict]:
    """합성 막대 차트 PNG와 정답을 만든다."""
    return _make_chart_png(spec, "bar", scale)


def make_line_chart_png(spec: dict, *, scale: float = 2.0) -> tuple[bytes, dict]:
    """합성 꺾은선 차트 PNG와 정답을 만든다."""
    return _make_chart_png(spec, "line", scale)


def default_chart_specs() -> list[dict]:
    """가상의 한국어 막대·꺾은선 차트 여섯 가지를 돌려준다."""
    return [
        {
            "kind": "bar", "title": "생활 공간 정비 예산", "unit": "억원",
            "categories": ["북부", "동부", "서부", "남부"],
            "series": [{"name": "확정 예산", "values": [820, 1_240, 1_080, 760], "labeled": True}],
            "y_max": 1_600, "note": "자료: 합성 예산",
        },
        {
            "kind": "bar", "title": "프로그램 참여율", "unit": "%",
            "categories": ["독서", "체육", "공예", "음악"],
            "series": [{"name": "참여율", "values": [42.5, 61.2, 38.8, 54.1], "labeled": True}],
            "y_max": 80, "note": None,
        },
        {
            "kind": "bar", "title": "분기별 이용 인원", "unit": "천 명",
            "categories": ["1분기", "2분기", "3분기", "4분기"],
            "series": [{"name": "이용 인원", "values": [27, 36, 49, 33], "labeled": False}],
            "y_max": 60, "note": "자료: 합성 이용 집계",
        },
        {
            "kind": "line", "title": "상담 이용 추이", "unit": "천 명",
            "categories": ["1월", "2월", "3월", "4월", "5월"],
            "series": [{"name": "이용 인원", "values": [14, 19, 17, 26, 28], "labeled": True}],
            "y_max": 40, "note": None,
        },
        {
            "kind": "line", "title": "서비스 응답률 추이", "unit": "%",
            "categories": ["1분기", "2분기", "3분기", "4분기"],
            "series": [
                {"name": "현장 접수", "values": [41, 58, 52, 66], "labeled": True},
                {"name": "온라인 접수", "values": [62, 46, 69, 56], "labeled": False},
            ],
            "y_max": 80, "note": "자료: 합성 응답 집계",
        },
        {
            "kind": "bar", "title": "연도별 사업 예산과 결산", "unit": "억원",
            "categories": ["2022년", "2023년", "2024년"],
            "series": [
                {"name": "예산", "values": [53, 61, 74], "labeled": True},
                {"name": "결산", "values": [47, 56, 70], "labeled": True},
            ],
            "y_max": 100, "note": None,
        },
    ]


def make_chart_pdf(path: Path, specs) -> list[dict]:
    """쪽마다 제목 문단과 검색 가능한 벡터 차트를 그린다."""
    gold = []
    with pdf.open() as doc:
        for page_no, spec in enumerate(specs, start=1):
            width = _chart_width(spec)
            page = _new_text_page(doc, width=width + 64, height=842)
            _draw_text(page, f"그림 {page_no}. {spec['title']}", 32, 52, 16)
            rect = pdf.Rect(32, 78, width + 32, 418)
            chart = _draw_chart(page, rect, spec, spec.get("kind", "bar"))
            gold.append({"page": page_no, "figure_bbox": list(rect), **chart})
        _save_text_pdf(doc, path)
    return gold


def build_synth_set(out_dir: Path) -> dict:
    """합성 파일과 파일마다의 정답이 담긴 매니페스트를 쓴다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / "tables.pdf"
    table_gold = make_table_pdf(table_path, default_table_specs())
    image_path = out_dir / "image_tables.pdf"
    image_boxes = make_image_table_copy(table_path, image_path)
    scan_path = out_dir / "scanned_tables.pdf"
    transforms = _write_scan(table_path, scan_path, None, _SCAN_DPI, _SCAN_NOISE, _SCAN_ANGLE)
    items = [
        {"id": "tables", "kind": "table_pdf", "path": table_path.name, "gold": table_gold},
        {
            "id": "image_tables", "kind": "image_table_pdf", "path": image_path.name,
            "gold": [{**table, **image} for table, image in zip(table_gold, image_boxes, strict=True)],
        },
        {
            "id": "scanned_tables", "kind": "scan_pdf", "path": scan_path.name,
            "gold": _scan_gold(table_gold, transforms),
        },
    ]
    chart_specs = default_chart_specs()
    for index, spec in enumerate(chart_specs, start=1):
        chart_id = f"chart_{index:02d}"
        chart_path = out_dir / f"{chart_id}.png"
        make_png = make_bar_chart_png if spec["kind"] == "bar" else make_line_chart_png
        image, gold = make_png(spec)
        chart_path.write_bytes(image)
        items.append({"id": chart_id, "kind": "chart_png", "path": chart_path.name, "gold": gold})

    chart_path = out_dir / "charts.pdf"
    chart_gold = make_chart_pdf(chart_path, chart_specs)
    items.append({"id": "charts", "kind": "chart_pdf", "path": chart_path.name, "gold": chart_gold})
    font_path, font = _font_for_directory(_FONT_DIR)
    manifest = {
        "generator_version": SYNTH_GENERATOR_VERSION,
        "font": {"name": font.name, "file": font_path.name} if font is not None
        else {"name": _FALLBACK_FONT, "file": None},
        "items": items,
    }
    (out_dir / "synth_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
