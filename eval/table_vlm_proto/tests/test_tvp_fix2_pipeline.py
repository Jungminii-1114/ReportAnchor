"""이미지 표 메타데이터와 VLM 실패 집계의 회귀 테스트."""

import pymupdf
import pytest

from eval.table_vlm_proto.figures import VlmFigureAnalyzer
from eval.table_vlm_proto.path_b import VlmImageTableReader
from eval.table_vlm_proto.pipeline import process_pdf
from eval.table_vlm_proto.vlm_client import DryRunSkipped, MockVlmClient, VlmResponseError
from _tvp_fixtures import fixture_pages, make_table_pdf

TABLE_BOX = [40, 130, 260, 230]
TITLE = "<표 1> 연도별 사업 예산"
UNIT = "(단위: 백만원)"
VLM_COUNTS = ("image_table_failed", "figure_failed", "repair_failed")


def _raster_table_pdf(path, *, title=None, unit=None):
    """제목·단위만 PDF 글자로 남은 표 이미지를 만든다."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=400)
        if title:
            page.insert_text((40, 85), title, fontsize=12, fontname="korea")
        if unit:
            page.insert_text((180, 119), unit, fontsize=9, fontname="korea")
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 20), False)
        pixmap.clear_with(220)
        page.insert_image(TABLE_BOX, pixmap=pixmap, keep_proportion=False)
        pdf.save(path)
    return path


def _raster_table_docling():
    """래스터 표가 표시된 Docling 영역을 돌려준다."""
    return {1: {"tables": [{"bbox": TABLE_BOX, "caption_text": "Docling 캡션"}]}}


@pytest.mark.parametrize("pdf_title, pdf_unit", [(TITLE, UNIT), (TITLE, None), (None, UNIT), (None, None)])
def test_pdf_title_and_unit_take_precedence_independently(tmp_path, pdf_title, pdf_unit):
    """PDF에서 찾은 필드에는 bbox·단어 ID를 붙이고 나머지는 모델값을 쓴다."""
    path = _raster_table_pdf(tmp_path / "raster.pdf", title=pdf_title, unit=pdf_unit)
    client = MockVlmClient({"image_table": lambda _request: {
        "html": "<table><tr><td>1,200</td></tr></table>", "title": "모델 제목", "unit": "모델 단위",
    }})

    doc, info = process_pdf(path, [1], docling_pages=_raster_table_docling(), doc_id="raster",
                            image_reader=VlmImageTableReader(client))
    table, = doc["tables"]
    assert table["source_path"] == "image_model"
    assert table["cells"][0]["text"] == "1,200"
    assert table["cells"][0]["bbox"] is None
    assert table["cells"][0]["word_ids"] == []
    assert info["schema_errors"] == []
    assert info["errors"] == []
    assert all(info["counts"][key] == 0 for key in VLM_COUNTS)
    page_words = {word["id"]: word["text"] for word in info["words_by_page"][1]}
    for kind, pdf_text, model_text in (("title", pdf_title, "모델 제목"), ("unit", pdf_unit, "모델 단위")):
        metadata = table[kind]
        if pdf_text is None:
            assert metadata == {"text": model_text, "bbox": None}
        else:
            assert metadata["text"] == pdf_text
            assert 0 < metadata["bbox"][1] < metadata["bbox"][3] < TABLE_BOX[1]
            assert " ".join(page_words[word_id] for word_id in metadata["word_ids"]) == pdf_text


def test_response_errors_are_counted_when_adapters_preserve_review_results(tmp_path):
    """이미지 표·그림의 실패 표시와 보정 예외를 같은 문서에서 집계한다."""
    path = make_table_pdf(tmp_path / "mixed.pdf")
    pages = fixture_pages(broken=True)
    pages[1]["pictures"] = [{"bbox": [72, 480, 390, 650], "label": "bar_chart"}]
    client = MockVlmClient({task: _fail_response for task in ("repair_structure", "figure_observations", "image_table")})

    doc, info = process_pdf(path, [1, 2], docling_pages=pages, doc_id="mixed",
                            repair_client=client, image_reader=VlmImageTableReader(client),
                            figure_analyzer=VlmFigureAnalyzer(client, describe=False))
    assert {key: info["counts"][key] for key in VLM_COUNTS} == dict.fromkeys(VLM_COUNTS, 1)
    assert info["counts"]["vlm_blocked"] == 0
    assert info["errors"] == [
        {"region_id": "p0001_t01", "error": "repair_error:VlmResponseError",
         "task": "repair_structure", "error_type": "VlmResponseError"},
        {"region_id": "p0001_f01", "error": "figure_model_failed",
         "task": "figure_observations", "error_type": "VlmResponseError"},
        {"region_id": "p0002_s01", "error": "image_model_failed",
         "task": "image_table", "error_type": "VlmResponseError"},
    ]
    native, = doc["tables"]
    figure, = doc["figures"]
    assert native["source_path"] == "pdf_text"
    assert "repair_error:VlmResponseError" in native["review"]["reasons"]
    assert "figure_model_failed" in figure["review"]["reasons"]
    assert info["regions"][-1]["outcome"] == "error"
    assert info["schema_errors"] == []


def _fail_response(_request):
    """모의 모델의 잘못된 응답을 나타낸다."""
    raise VlmResponseError("mock invalid response")


@pytest.mark.parametrize("error_type", [VlmResponseError, DryRunSkipped])
def test_image_table_propagated_error_preserves_error_format(tmp_path, error_type):
    """판독기가 전파한 예외를 원래 오류 형식과 추가 진단으로 기록한다."""
    path = _raster_table_pdf(tmp_path / "raster.pdf")

    class Reader:
        def read(self, *_args, **_kwargs):
            """지정한 예외를 직접 전파한다."""
            raise error_type("mock")

    doc, info = process_pdf(path, [1], docling_pages=_raster_table_docling(), doc_id="raster", image_reader=Reader())
    assert doc["tables"] == []
    blocked = error_type is DryRunSkipped
    assert info["counts"]["image_table_failed"] == int(not blocked)
    assert info["counts"]["vlm_blocked"] == int(blocked)
    assert info["counts"]["table_regions_with_vlm"] == int(not blocked)
    assert info["errors"] == [{
        "region_id": "p0001_t01", "task": "image_table", "error_type": error_type.__name__,
        "error": "dry_run" if blocked else "VlmResponseError: mock",
    }]


def test_repair_validation_rejection_keeps_its_existing_counter(tmp_path):
    """응답을 받은 뒤의 보정 거절과 실제 요청 실패를 구분한다."""
    path = make_table_pdf(tmp_path / "repair.pdf", scan_page=False)
    client = MockVlmClient({"repair_structure": lambda _request: {"num_rows": 0, "num_cols": 0, "cells": []}})
    doc, info = process_pdf(path, [1], docling_pages=fixture_pages(broken=True), doc_id="repair",
                            repair_client=client)
    assert len(doc["tables"]) == 1
    assert info["counts"]["repair_rejected"] == 1
    assert info["counts"]["repair_failed"] == 0
    assert info["errors"] == []

