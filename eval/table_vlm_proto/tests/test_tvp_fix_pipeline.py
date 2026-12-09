"""회전 좌표, 구조 보정 실패 보존, 스캔 라우팅과 VLM 집계의 회귀 테스트."""

import json

import pymupdf
import pytest

from eval.table_vlm_proto.common import Word
from eval.table_vlm_proto.path_b import VlmImageTableReader
from eval.table_vlm_proto.pipeline import process_pdf, render_crop
from eval.table_vlm_proto.repair_structure import validate_response
from eval.table_vlm_proto.route import region_stats, route_page
from eval.table_vlm_proto.vlm_client import (
    DiskCache,
    DryRunSkipped,
    MockVlmClient,
    OllamaCloudVlmClient,
    VlmResponseError,
)
from _tvp_fixtures import fixture_pages, make_table_pdf


@pytest.fixture
def broken_pdf(tmp_path):
    """3×3 네이티브 표와 전면 스캔을 담은 PDF를 만든다."""
    return make_table_pdf(tmp_path / "tables.pdf")


def test_rotated_page_uses_display_coordinates(tmp_path):
    """90도 회전 표의 픽셀, 단어 위치, 셀 연결을 같은 좌표계에서 확인한다."""
    path = tmp_path / "rotated.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=500)
        box = pymupdf.Rect(40, 365, 190, 435)
        page.draw_rect(box, color=(1, 0, 0), fill=(1, 0, 0))
        page.insert_text((60, 400), "Budget")
        page.insert_text((140, 400), "1200")
        page.set_rotation(90)
        display_box = [65, 40, 135, 190]
        png = render_crop(page, display_box, dpi=72)
        pixmap = pymupdf.Pixmap(png)
        assert (pixmap.width, pixmap.height) == (78, 158)
        assert pixmap.pixel(8, 8) == (255, 0, 0)
        pdf.save(path)

    cells = [
        {"row": 0, "col": col, "row_span": 1, "col_span": 1, "bbox": bbox}
        for col, bbox in enumerate(([65, 40, 135, 115], [65, 115, 135, 190]))
    ]
    dpage = {1: {"size": [500, 300], "tables": [{"bbox": display_box, "cells": cells}]}}
    doc, info = process_pdf(path, [1], docling_pages=dpage, doc_id="rotated")
    table, = doc["tables"]
    assert info["regions"][0]["route"] == "pdf_text"
    assert info["schema_errors"] == []
    assert table["bbox"] == display_box
    assert [cell["text"] for cell in table["cells"]] == ["Budget", "1200"]
    assert all(pymupdf.Rect(word["bbox"]) in pymupdf.Rect(display_box) for word in info["words_by_page"][1])
    assert {wid for cell in table["cells"] for wid in cell["word_ids"]} == {
        word["id"] for word in info["words_by_page"][1]
    }


def _process_broken(pdf, client):
    """깨진 Docling 격자를 지정 클라이언트로 처리한다."""
    return process_pdf(pdf, [1], docling_pages=fixture_pages(broken=True), doc_id="broken",
                       repair_client=client)


def _assert_path_a_kept(pdf, doc, info):
    """실패한 보정이 경로 A의 셀이나 원문 연결을 바꾸지 않았는지 확인한다."""
    baseline, _ = _process_broken(pdf, None)
    table, = doc["tables"]
    assert table["source_path"] == "pdf_text"
    assert table["cells"] == baseline["tables"][0]["cells"]
    assert info["schema_errors"] == []
    assert info["counts"]["vlm_target_regions"] == 1
    assert info["counts"]["pdf_text_tables"] == 1
    return table["review"]


def test_cache_miss_live_blocked_keeps_table(broken_pdf, tmp_path):
    """라이브가 차단된 캐시 미스에서 표와 명시적인 검토 사유를 남긴다."""
    client = OllamaCloudVlmClient(cache=DiskCache(tmp_path / "empty-cache"), allow_live=False)
    doc, info = _process_broken(broken_pdf, client)
    review = _assert_path_a_kept(broken_pdf, doc, info)
    assert "repair_blocked" in review["reasons"]
    assert info["errors"][0]["error"] == "live_blocked"
    assert info["counts"]["vlm_blocked"] == 1
    assert info["counts"]["table_regions_with_vlm"] == 0


@pytest.mark.parametrize(
    "error_type, reason, blocked",
    [(DryRunSkipped, "repair_blocked", True),
     (VlmResponseError, "repair_error:VlmResponseError", False),
     (RuntimeError, "repair_error:RuntimeError", False)],
)
def test_other_repair_failures_keep_table(broken_pdf, error_type, reason, blocked):
    """dry-run과 요청 예외의 검토 사유 및 집계를 확인한다."""
    def fail(_request):
        """모의 요청 오류를 발생시킨다."""
        raise error_type("mock")

    doc, info = _process_broken(broken_pdf, MockVlmClient({"repair_structure": fail}))
    review = _assert_path_a_kept(broken_pdf, doc, info)
    assert reason in review["reasons"]
    assert info["counts"]["vlm_blocked"] == int(blocked)
    assert info["counts"]["table_regions_with_vlm"] == int(not blocked)


def _word_ids(request):
    """보정 프롬프트의 PDF 단어 ID를 읽는다."""
    listing = json.loads(request.prompt.rsplit("\n", 1)[-1])
    return [word["id"] for word in listing]


def _cell(words, **overrides):
    """모의 보정 응답의 한 셀을 만든다."""
    return {"row": 0, "col": 0, "row_span": 1, "col_span": 1, "words": words,
            "header": False, **overrides}


@pytest.mark.parametrize("bad_id", [3, {"id": "w1"}, ["w1"]])
def test_malformed_word_ids_reject_repair(broken_pdf, bad_id):
    """문자열이 아닌 단어 ID가 예외나 표 소실 없이 거절된다."""
    client = MockVlmClient({"repair_structure": lambda _request: {
        "num_rows": 1, "num_cols": 1, "cells": [_cell([bad_id])],
    }})
    doc, info = _process_broken(broken_pdf, client)
    review = _assert_path_a_kept(broken_pdf, doc, info)
    assert review["status"] == "repair_rejected"
    assert info["counts"]["repair_rejected"] == 1
    assert any("문자열" in error for error in info["regions"][0]["repair"]["errors"])


@pytest.mark.parametrize("outside", [True, False], ids=["all-outside", "all-merged"])
def test_all_words_outside_or_merged_cannot_erase_path_a_cells(broken_pdf, outside):
    """9×7 빈 격자의 표 밖 재분류와 한 셀로의 뭉치기를 각각 거절한다."""
    def respond(request):
        """모든 단어를 표 밖 또는 한 셀로 몰아넣는다."""
        ids = _word_ids(request)
        return {"num_rows": 9, "num_cols": 7, "cells": [_cell([] if outside else ids)],
                "outside_words": ids if outside else []}

    doc, info = _process_broken(broken_pdf, MockVlmClient({"repair_structure": respond}))
    review = _assert_path_a_kept(broken_pdf, doc, info)
    assert review["status"] == "repair_rejected"
    errors = info["regions"][0]["repair"]["errors"]
    assert any("outside_words: 표 안 단어" in error for error in errors) == outside
    assert any("절반 미만" in error for error in errors)


@pytest.mark.parametrize(
    "overrides, expected",
    [({"num_rows": "1"}, "정수"),
     ({"num_rows": True}, "정수"),
     ({"num_cols": 201}, "격자 크기"),
     ({"num_rows": 201}, "격자 크기"),
     ({"cells": [_cell(["w1"], row_span=1.5)]}, "행·열 번호"),
     ({"cells": [_cell(["w1"], header=1)]}, "불리언"),
     ({"outside_words": "w1"}, "목록")],
)
def test_repair_response_rejects_coercion_and_oversized_grids(overrides, expected):
    """정수와 불리언의 암묵 변환 및 상한을 넘는 격자를 거절한다."""
    response = {"num_rows": 1, "num_cols": 1, "cells": [_cell(["w1"])], **overrides}
    assert any(expected in error for error in validate_response(response, {"w1"}))


def test_repair_allows_real_outside_words_and_metadata_candidates():
    """표 밖 단어와 경로 A의 제목·단위 후보만 셀에서 제외할 수 있다."""
    words = {
        "w1": Word("word1", 1, "1200", (10, 10, 20, 20), (0, 0)),
        "w2": Word("word2", 1, "outside", (2, 2, 4, 4), (1, 0)),
        "w3": Word("word3", 1, "unit", (6, 6, 8, 8), (2, 0)),
    }
    baseline = {"cells": [{"text": "1200"}], "unit": {"word_ids": ["word3"]}}
    response = {"num_rows": 1, "num_cols": 1, "cells": [_cell(["w1"])], "outside_words": ["w2", "w3"]}
    assert validate_response(response, words, bbox=[5, 5, 30, 30], path_a_table=baseline) == []
    response.update(cells=[_cell([])], title_words=["w1"])
    assert any("title_words: 표 안 단어" in error for error in
               validate_response(response, words, bbox=[5, 5, 30, 30], path_a_table=baseline))


def test_short_native_table_stays_on_pdf_text():
    """래스터가 적은 표에서 PDF 단어가 두 개만 있어도 경로 A로 보낸다."""
    words = [Word(f"w{i}", 1, text, (20 + i * 10, 20, 27 + i * 10, 25), (0, 0))
             for i, text in enumerate(("Label", "2"))]
    page = {"tables": [{"bbox": [10, 10, 70, 70]}]}
    region, = route_page(1, page, words, [[0, 0, 20, 20]], [100, 100])
    assert region.route == "pdf_text"
    assert region.stats["words"] == 2


def test_table_over_full_page_raster_uses_image_model():
    """전면 래스터 쪽의 Docling 표를 표 영역 크롭으로 보낸다."""
    page = {"tables": [{"bbox": [10, 10, 80, 80]}]}
    words = [Word("w1", 1, "a native text layer long enough to exceed the scan threshold",
                  (20, 20, 60, 40), (0, 0))]
    region, = route_page(1, page, words, [[0, 0, 100, 100]], [100, 100])
    assert (region.kind, region.route) == ("table", "image_model")
    assert region.bbox == [10, 10, 80, 80]


def test_scan_picture_falls_back_and_counts_both_vlm_targets(broken_pdf):
    """그림으로 분류된 전면 스캔을 표로 처리하고 전체 분모에 포함한다."""
    pages = fixture_pages(broken=True)
    pages[2]["pictures"] = [{"label": "table_image", "bbox": [20, 20, 570, 800]}]
    client = MockVlmClient({
        "repair_structure": lambda _request: {"num_rows": 0, "num_cols": 0, "cells": []},
        "image_table": lambda _request: {"html": "<table><tr><td>scan</td></tr></table>"},
    })
    doc, info = process_pdf(broken_pdf, [1, 2], docling_pages=pages, doc_id="mixed",
                            repair_client=client, image_reader=VlmImageTableReader(client))
    assert [(region["kind"], region["route"]) for region in info["regions"]] == [
        ("table", "pdf_text"), ("scanned_page", "image_model"),
    ]
    assert [table["source_path"] for table in doc["tables"]] == ["pdf_text", "image_model"]
    assert [request.task for request in client.requests] == ["repair_structure", "image_table"]
    assert info["schema_errors"] == []
    assert info["counts"]["table_regions"] == 1
    assert info["counts"]["scanned_pages"] == 1
    assert info["counts"]["table_regions_with_vlm"] == info["counts"]["vlm_target_regions"] == 2
    assert info["counts"]["vlm_blocked"] == 0


def test_raster_overlap_does_not_create_a_scanned_page():
    """중복·겹친 bbox와 영역 밖 면적을 덮임에 중복 집계하지 않는다."""
    boxes = [[-10, 0, 30, 100], [20, 0, 45, 100], [20, 0, 45, 100]]
    assert region_stats([0, 0, 100, 100], [], boxes)["raster_cover"] == 0.45
    assert route_page(1, {}, [], boxes, [100, 100]) == []
    assert route_page(1, {}, [], [[0, 0, 40, 100]] * 2, [100, 100]) == []

