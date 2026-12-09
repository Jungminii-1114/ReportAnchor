"""합성 자료의 정답, 텍스트 레이어와 매니페스트를 검증한다."""

import json
from collections import Counter

import pymupdf as pdf
import pytest

from eval.table_vlm_proto import synth
from eval.table_vlm_proto.synth import (
    SYNTH_GENERATOR_VERSION,
    build_synth_set,
    default_chart_specs,
    default_table_specs,
    make_bar_chart_png,
    make_chart_pdf,
    make_image_table_copy,
    make_line_chart_png,
    make_scan_copy,
    make_table_pdf,
    rasterize_region,
)


@pytest.fixture
def table_pdf(tmp_path):
    """기본 표 다섯 쪽의 PDF와 정답을 준비한다."""
    path = tmp_path / "tables.pdf"
    return path, make_table_pdf(path, default_table_specs())


def test_table_cells_match_pdf_words(table_pdf):
    """모든 셀의 글자, 병합 범위, 머리글 경로를 확인한다."""
    path, gold = table_pdf
    assert len(gold) == 5
    assert [(table["num_rows"], table["num_cols"]) for table in gold] == [
        (4, 5), (5, 5), (4, 5), (5, 4), (4, 10),
    ]
    with pdf.open(path) as doc:
        for page, table in zip(doc, gold, strict=True):
            assert table["page"] == page.number + 1
            words = page.get_text("words", sort=True)
            for cell in table["cells"]:
                box = pdf.Rect(cell["bbox"])
                assert pdf.Rect(table["table_bbox"]).contains(box)
                assert " ".join(word[4] for word in words if box.contains(word[:4])) == cell["text"]
            for located in (table["title"], table["unit"]):
                if located is not None:
                    box = pdf.Rect(located["bbox"]) + (-0.5, -0.5, 0.5, 0.5)
                    assert page.get_text(clip=box).strip() == located["text"]
                    extracted = pdf.Rect()
                    for word in page.get_text("words", clip=box):
                        extracted |= pdf.Rect(word[:4])
                    assert tuple(extracted) == pytest.approx(located["bbox"], abs=0.2)
        assert not doc[2].get_drawings()
        assert len(doc[4].get_drawings()) == 1

    header = {(cell["row"], cell["col"]): cell for cell in gold[1]["cells"]}
    assert header[0, 0]["row_span"] == 2
    assert header[0, 1]["col_span"] == 2
    assert (1, 0) not in header
    assert header[2, 1]["header_path"] == {"row": ["자료 정리"], "col": ["2023년", "예산"]}

    body = {(cell["row"], cell["col"]): cell for cell in gold[3]["cells"]}
    assert body[1, 0]["row_span"] == 2
    assert (2, 0) not in body
    assert body[2, 2]["header_path"] == {"row": ["동부"], "col": ["개소"]}
    assert {"1,240", "△160"} <= {cell["text"] for cell in gold[0]["cells"]}


def test_image_copy_replaces_only_table_region(table_pdf, tmp_path):
    """표 이미지는 원래 좌표에 있고 제목·단위·각주 글자는 그대로 남는다."""
    path, gold = table_pdf
    out_path = tmp_path / "image_tables.pdf"
    images = make_image_table_copy(path, out_path)
    assert images == [{"page": table["page"], "image_bbox": table["table_bbox"]} for table in gold]
    with pdf.open(path) as source, pdf.open(out_path) as result:
        for original, page, table in zip(source, result, gold, strict=True):
            bbox = pdf.Rect(table["table_bbox"])
            words = page.get_text("words")
            assert all(not bbox.intersects(word[:4]) for word in words)
            assert [word[:5] for word in words] == [
                word[:5] for word in original.get_text("words") if not bbox.intersects(word[:4])
            ]
            assert table["title"]["text"] in page.get_text()
            image, = page.get_image_info()
            assert image["bbox"] == pytest.approx(table["table_bbox"], abs=0.01)
            assert not page.get_drawings()

    png = rasterize_region(path, 1, gold[0]["table_bbox"], dpi=144)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    pixmap = pdf.Pixmap(png)
    bbox = pdf.Rect(gold[0]["table_bbox"])
    assert (pixmap.width, pixmap.height) == (2 * bbox.width, 2 * bbox.height)


def test_scan_copy_is_full_page_image(table_pdf, tmp_path):
    """선택한 원본 쪽은 전체 이미지 하나로 바뀌고 기울기와 잡음이 반영된다."""
    path, _ = table_pdf
    out_path = tmp_path / "scanned.pdf"
    make_scan_copy(path, out_path, pages=[5, 2], dpi=72)
    with pdf.open(path) as source, pdf.open(out_path) as result:
        assert len(result) == 2
        for page, page_no in zip(result, [5, 2], strict=True):
            assert page.get_text() == ""
            image, = page.get_image_info(xrefs=True)
            assert image["bbox"] == pytest.approx(tuple(page.rect), abs=0.01)
            original = source[page_no - 1]
            assert page.rect.width > original.rect.width
            clean = original.get_pixmap(matrix=pdf.Matrix(1, 1).prerotate(0.6))
            noisy = pdf.Pixmap(result, image["xref"])
            assert noisy.samples != clean.samples


@pytest.mark.parametrize("spec", default_chart_specs(), ids=[
    "bar-labeled", "bar-percent", "bar-unlabeled", "line-labeled", "line-mixed", "bar-legend",
])
def test_chart_png_values_match_labeled_series(spec):
    """PNG와 인쇄 값 정답이 각 계열의 라벨 설정을 따른다."""
    make_png = make_bar_chart_png if spec["kind"] == "bar" else make_line_chart_png
    png, gold = make_png(spec, scale=1.5)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    pixmap = pdf.Pixmap(png)
    assert pixmap.width >= 840
    assert pixmap.height == 510
    assert gold["title"] == spec["title"]
    assert gold["unit"] == spec["unit"]
    assert gold["legend"] == [series["name"] for series in spec["series"]]
    assert gold["categories"] == spec["categories"]
    assert gold["unlabeled_series"] == [series["name"] for series in spec["series"] if not series["labeled"]]
    assert gold["printed_values"] == [
        {"series": series["name"], "category": category, "value": f"{value:,}"}
        for series in spec["series"] if series["labeled"]
        for category, value in zip(spec["categories"], series["values"], strict=True)
    ]
    assert len(gold["all_values"]) == len(spec["series"]) * len(spec["categories"])


def test_chart_pdf_labels_are_pdf_words(tmp_path):
    """벡터 차트 영역에서 인쇄한 숫자만 PDF 단어로 찾을 수 있다."""
    path = tmp_path / "charts.pdf"
    specs = default_chart_specs()
    gold = make_chart_pdf(path, specs)
    with pdf.open(path) as doc:
        for page, chart in zip(doc, gold, strict=True):
            assert chart["page"] == page.number + 1
            assert page.get_text().startswith(f"그림 {chart['page']}. {chart['title']}")
            assert page.get_drawings()
            assert not page.get_images()
            words = Counter(word[4] for word in page.get_text("words", clip=pdf.Rect(chart["figure_bbox"])))
            expected = Counter(record["value"] for record in chart["printed_values"])
            assert expected <= words
            for record in chart["all_values"]:
                if record["series"] in chart["unlabeled_series"]:
                    assert record["value"] not in words


def test_chart_two_digit_label_width_matches_rendered_font(tmp_path):
    """두 자리 라벨이 한 단어이고 등록한 글꼴의 너비와 일치하는지 확인한다."""
    line_spec = default_chart_specs()[3]
    path = tmp_path / "line.pdf"
    chart, = make_chart_pdf(path, [line_spec])
    with pdf.open(path) as doc:
        page = doc[0]
        label, = [word for word in page.get_text("words", clip=pdf.Rect(chart["figure_bbox"])) if word[4] == "14"]
        width = label[2] - label[0]
        fallback_width = pdf.get_text_length("14", fontname="korea", fontsize=9)
        font_path, _ = synth._font_for_directory(synth._FONT_DIR)
        if font_path is None:
            assert width == pytest.approx(fallback_width, abs=2)
        else:
            font = pdf.Font(fontfile=str(font_path))
            assert width == pytest.approx(font.text_length("14", fontsize=9), abs=2)
            assert width < fallback_width - 2
            assert any(record[3].endswith(font.name) for record in page.get_fonts())


def test_synth_manifest_records_korea_when_font_files_are_absent(tmp_path, monkeypatch):
    """설치한 글꼴이 없어도 PDF를 만들고 내장 글꼴을 기록한다."""
    monkeypatch.setattr(synth, "_FONT_DIR", tmp_path / "empty-fonts")
    manifest = build_synth_set(tmp_path / "synth")
    assert manifest["generator_version"] == SYNTH_GENERATOR_VERSION
    assert manifest["font"] == {"name": "korea", "file": None}
    with pdf.open(tmp_path / "synth" / "charts.pdf") as doc:
        assert "14" in [word[4] for word in doc[3].get_text("words")]


def test_build_synth_set_manifest(tmp_path):
    """파일 열 개와 정답을 기록하고 다시 만들어도 같은 바이트를 얻는다."""
    out_dir = tmp_path / "first"
    manifest = build_synth_set(out_dir)
    manifest_path = out_dir / "synth_manifest.json"
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    assert manifest["generator_version"] == SYNTH_GENERATOR_VERSION
    font_path, font = synth._font_for_directory(synth._FONT_DIR)
    if font_path is not None:
        assert manifest["font"] == {"name": font.name, "file": font_path.name}
    items = manifest["items"]
    assert len(items) == len({item["id"] for item in items}) == 10
    assert Counter(item["kind"] for item in items) == {
        "table_pdf": 1, "image_table_pdf": 1, "scan_pdf": 1, "chart_png": 6, "chart_pdf": 1,
    }
    for item in items:
        assert (out_dir / item["path"]).is_file()
        assert item["gold"]
    scan_item = next(item for item in items if item["kind"] == "scan_pdf")
    table_item = next(item for item in items if item["kind"] == "table_pdf")
    with pdf.open(out_dir / scan_item["path"]) as scan, pdf.open(out_dir / table_item["path"]) as source:
        assert len(scan) == 5
        assert all(not page.get_text() and len(page.get_image_info()) == 1 for page in scan)
        matrix = pdf.Matrix(120 / 72, 120 / 72).prerotate(0.6)
        for page, table, scanned in zip(source, table_item["gold"], scan_item["gold"], strict=True):
            original_cells, scanned_cells = table["cells"], scanned["cells"]
            bounds = (page.rect * matrix).irect
            box = pdf.Rect(original_cells[0]["bbox"]) * matrix
            expected = [(coord - origin) * 72 / 120 for coord, origin in zip(box, (bounds.x0, bounds.y0) * 2)]
            assert scanned_cells[0]["bbox"] == pytest.approx(expected, abs=0.001)
            assert [cell["text"] for cell in scanned_cells] == [cell["text"] for cell in original_cells]

    again = tmp_path / "again"
    assert build_synth_set(again) == manifest
    for name in [manifest_path.name, *(item["path"] for item in items)]:
        assert (out_dir / name).read_bytes() == (again / name).read_bytes()
