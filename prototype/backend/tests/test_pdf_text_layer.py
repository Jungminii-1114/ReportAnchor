"""Offline checks for selectable PDF lines and their alignment with the page PNG."""

import os
from types import SimpleNamespace

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from ollama_fake import BASE, FakeOllama

from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.rag_adapter import _cached_page_text_layer, extract_page_text_layer, render_page_png


def assert_normalized(line):
    assert set(line) == {"text", "x", "y", "w", "h", "angle"}
    assert 0 <= line["x"] < line["x"] + line["w"] <= 1
    assert 0 <= line["y"] < line["y"] + line["h"] <= 1
    for key in ("x", "y", "w", "h"):
        assert line[key] == round(line[key], 5)
    assert type(line["angle"]) is int


def test_text_positions_order_and_cache(tmp_path):
    path = tmp_path / "lines.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=320, height=180)
        page.insert_text((75, 120), "Second   line", fontsize=12)
        page.insert_text((30, 40), "First line", fontsize=12)
        doc.save(path)

    layer = extract_page_text_layer(path, 1)
    assert (layer["width"], layer["height"]) == (320, 180)
    # 원문의 글자 사이 공백은 그대로 둔다(선택 위치가 실제 글자와 맞도록, Goldfish P1-2).
    assert [line["text"] for line in layer["lines"]] == ["First line", "Second   line"]
    for line, (x, baseline) in zip(layer["lines"], [(30, 40), (75, 120)], strict=True):
        assert_normalized(line)
        assert line["angle"] == 0
        assert line["x"] * 320 == pytest.approx(x, abs=0.1)
        assert line["y"] * 180 < baseline < (line["y"] + line["h"]) * 180

    hits = _cached_page_text_layer.cache_info().hits
    again = extract_page_text_layer(path, 1)
    assert again == layer
    assert _cached_page_text_layer.cache_info().hits == hits + 1
    again["lines"][0]["text"] = "changed"
    again["lines"].clear()
    assert extract_page_text_layer(path, 1) == layer
    assert layer["lines"][0]["text"] == "First line"


def ink_and_box(path, line, scale=2.0):
    """렌더링한 PNG에서 실제 글자 픽셀 범위와 텍스트 층 상자(픽셀)를 구한다. 쪽에 글자가 하나뿐일 때 쓴다."""
    pix = pymupdf.Pixmap(render_page_png(path, 1, scale, []))
    dark = [divmod(i, pix.width) for i, red in enumerate(pix.samples[::pix.n]) if red < 128]
    assert dark
    rows, columns = zip(*dark)
    ink = pymupdf.Rect(min(columns), min(rows), max(columns) + 1, max(rows) + 1)
    box = pymupdf.Rect(line["x"] * pix.width, line["y"] * pix.height,
                       (line["x"] + line["w"]) * pix.width, (line["y"] + line["h"]) * pix.height)
    return ink, box


def assert_aligned(path, line):
    ink, box = ink_and_box(path, line)
    assert (box & ink).get_area() >= 0.95 * ink.get_area()
    assert ink.get_area() >= 0.3 * box.get_area()


# Goldfish P1-1: UserUnit, 큰 CropBox가 있는 회전 쪽에서도 글줄이 사라지거나 어긋나지 않는다.
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("variant", ["user_unit", "large_cropbox"])
def test_rotated_pages_with_user_unit_or_large_cropbox_stay_aligned(tmp_path, rotation, variant):
    path = tmp_path / f"{variant}-{rotation}.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=320, height=180)
        page.insert_text((41, 58), "Anchor", fontsize=20)
        if variant == "user_unit":
            doc.xref_set_key(page.xref, "UserUnit", "2")
        else:
            doc.xref_set_key(page.xref, "CropBox", "[-40 -30 360 210]")
        page.set_rotation(rotation)
        doc.save(path)
    line, = extract_page_text_layer(path, 1)["lines"]
    assert_normalized(line)
    assert line["text"] == "Anchor"
    assert_aligned(path, line)


# Goldfish P1-2: 앞쪽 공백은 선택 상자에 넣지 않고, 열 간격은 그대로 둔다.
def test_leading_spaces_do_not_widen_box_and_internal_spacing_is_kept(tmp_path):
    path = tmp_path / "courier.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=320, height=180)
        page.insert_text((35, 80), " " * 21 + "123.45", fontsize=10, fontname="cour")
        page.insert_text((35, 120), "A     B", fontsize=10, fontname="cour")
        doc.save(path)
    number, spaced = extract_page_text_layer(path, 1)["lines"]
    assert number["text"] == "123.45"
    assert number["x"] * 320 == pytest.approx(35 + 21 * 6, abs=1)
    assert number["w"] * 320 == pytest.approx(6 * 6, abs=1.5)
    assert spaced["text"] == "A     B"


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_span_gap_is_measured_along_the_line_on_rotated_pages(tmp_path, rotation):
    path = tmp_path / f"gap-{rotation}.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 60), "Book", fontsize=12)
        page.insert_text((40 + pymupdf.get_text_length("Book", fontsize=12) + 1.6, 60), "mark",
                         fontsize=12, fontname="hebo")
        page.set_rotation(rotation)
        doc.save(path)
    line, = extract_page_text_layer(path, 1)["lines"]
    assert line["text"] == "Book mark"


# Goldfish P1-3: 텍스트 층 추출은 이미지 데이터를 보존하지 않는다.
def test_text_layer_extraction_does_not_preserve_images(tmp_path, monkeypatch):
    path = tmp_path / "flags.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 100), "Flags")
        doc.save(path)
    seen = []
    original = pymupdf.Page.get_text

    def spy(self, option="text", **kwargs):
        seen.append(kwargs.get("flags"))
        return original(self, option, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", spy)
    _cached_page_text_layer.cache_clear()
    assert extract_page_text_layer(path, 1)["lines"][0]["text"] == "Flags"
    assert seen and all(flags is not None and not flags & pymupdf.TEXT_PRESERVE_IMAGES for flags in seen)


# Goldfish P1-4: 지면 PNG·영역 PNG·텍스트 층이 같은 잠금으로 PyMuPDF를 한 번에 하나씩 쓴다.
def test_pymupdf_calls_share_one_lock(tmp_path, monkeypatch):
    from reportanchor import rag_adapter

    path = tmp_path / "lock.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 100), "Locked")
        doc.save(path)

    class Recorder:
        def __init__(self):
            self.entered = 0

        def __enter__(self):
            self.entered += 1

        def __exit__(self, *exc):
            return False

    recorder = Recorder()
    monkeypatch.setattr(rag_adapter, "PDF_LOCK", recorder)
    _cached_page_text_layer.cache_clear()
    extract_page_text_layer(path, 1)
    rag_adapter.render_page_png(path, 1, 1.0, [])
    rag_adapter.render_region_png(path, 1, [[60, 80, 140, 110]], 1.0)
    assert recorder.entered == 3


def test_cache_invalidates_on_mtime_or_size_change(tmp_path):
    path = tmp_path / "replaced.pdf"

    def replace_pdf(text):
        with pymupdf.open() as doc:
            doc.new_page().insert_text((72, 100), text)
            # A random PDF trailer ID can change the file size independently of the text.
            path.write_bytes(doc.tobytes(no_new_id=True))

    replace_pdf("ABC")
    original = path.stat()
    assert extract_page_text_layer(path, 1)["lines"][0]["text"] == "ABC"

    replace_pdf("DEF")
    assert path.stat().st_size == original.st_size
    changed = original.st_mtime_ns + 2_000_000_000
    os.utime(path, ns=(changed, changed))
    assert extract_page_text_layer(path, 1)["lines"][0]["text"] == "DEF"

    replace_pdf("Longer")
    os.utime(path, ns=(changed, changed))
    assert path.stat().st_size != original.st_size
    assert extract_page_text_layer(path, 1)["lines"][0]["text"] == "Longer"


@pytest.mark.parametrize("gap, expected", [(0, "Bookmark"), (1.6, "Book mark"), (4, "Book mark")])
def test_span_spacing_across_font_change(tmp_path, gap, expected):
    path = tmp_path / "spans.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 60), "Book", fontsize=12)
        x = 40 + pymupdf.get_text_length("Book", fontsize=12) + gap
        page.insert_text((x, 60), "mark", fontsize=12, fontname="hebo")
        doc.save(path)
    line, = extract_page_text_layer(path, 1)["lines"]
    assert line["text"] == expected


@pytest.mark.parametrize("rotation, angle", [(90, 90), (270, -90)])
def test_rotated_box_matches_rendered_word(tmp_path, rotation, angle):
    path = tmp_path / "rotated.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=320, height=180)
        page.insert_text((41, 58), "Anchor", fontsize=20)
        page.set_rotation(rotation)
        doc.save(path)

    layer = extract_page_text_layer(path, 1)
    assert (layer["width"], layer["height"]) == (180, 320)
    line, = layer["lines"]
    assert_normalized(line)
    assert line["text"] == "Anchor"
    assert line["angle"] == angle

    pix = pymupdf.Pixmap(render_page_png(path, 1, 2.0, []))
    # The word is the only ink on this page. Compare its actual extent to the line box.
    dark = [divmod(i, pix.width) for i, red in enumerate(pix.samples[::pix.n]) if red < 128]
    assert dark
    rows, columns = zip(*dark)
    ink = pymupdf.Rect(min(columns), min(rows), max(columns) + 1, max(rows) + 1)
    box = pymupdf.Rect(line["x"] * pix.width, line["y"] * pix.height,
                       (line["x"] + line["w"]) * pix.width, (line["y"] + line["h"]) * pix.height)
    assert (box & ink).get_area() >= 0.95 * ink.get_area()
    assert ink.get_area() >= 0.4 * box.get_area()


@pytest.fixture
def client(tmp_path, monkeypatch):
    path = tmp_path / "pages.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 100), "Selectable")
        doc.new_page()
        image = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 16, 16), False)
        image.clear_with(40)
        doc.new_page().insert_image((10, 10, 80, 80), pixmap=image)
        doc.save(path)

    settings = Settings(data_dir=tmp_path / "data", autodetect_model=False)
    app = create_app(settings, ollama_transport=httpx.MockTransport(FakeOllama()))
    rag = app.state.ra.rag
    docs = {"sample": SimpleNamespace(pdf=path), "missing": SimpleNamespace(pdf=tmp_path / "missing.pdf")}
    monkeypatch.setattr(rag, "demo", docs.get)
    monkeypatch.setattr(rag, "document_map", lambda: {key: {"page_count": 3} for key in docs})
    with TestClient(app, base_url=BASE) as test_client:
        yield test_client


@pytest.mark.parametrize("page", [1, 2, 3])
def test_text_layer_response_for_text_blank_and_image(client, page):
    response = client.get(f"/api/documents/sample/pages/{page}/text-layer")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "private, max-age=300"
    data = response.json()
    lines = data.pop("lines")
    assert data == {"document_id": "sample", "page": page, "width": 595, "height": 842}
    if page == 1:
        assert [line["text"] for line in lines] == ["Selectable"]
        assert_normalized(lines[0])
    else:
        assert lines == []


@pytest.mark.parametrize("document, page", [("unknown", 1), ("sample", 0), ("sample", 4), ("missing", 1)])
def test_text_layer_not_found(client, document, page):
    assert client.get(f"/api/documents/{document}/pages/{page}/text-layer").status_code == 404


def test_very_long_single_page_renders_sharp_width_within_pixel_budget(tmp_path):
    """초장문 1쪽 웹 PDF(1920x14291pt)는 긴 변 하나가 아니라 총 면적으로 제한해 가로가 뭉개지지 않는다."""
    from reportanchor.rag_adapter import MAX_AXIS_PX, MAX_RENDER_PIXELS

    path = tmp_path / "long-web-page.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=1920, height=14291).insert_text((72, 100), "Long page")
        doc.new_page(width=595, height=841).insert_text((72, 100), "A4 page")
        doc.save(path)

    long_page = pymupdf.Pixmap(render_page_png(path, 1, 4.0, []))
    assert 1780 <= long_page.width <= 1810  # 예전 긴 변 4096 제한이면 약 550px였다
    assert long_page.width * long_page.height <= MAX_RENDER_PIXELS
    assert max(long_page.width, long_page.height) <= MAX_AXIS_PX

    for scale in (2.0, 3.0, 4.0):  # 보통 A4 쪽은 요청 배율 그대로 렌더한다
        a4 = pymupdf.Pixmap(render_page_png(path, 2, scale, []))
        assert (a4.width, a4.height) == (round(595 * scale), round(841 * scale))
