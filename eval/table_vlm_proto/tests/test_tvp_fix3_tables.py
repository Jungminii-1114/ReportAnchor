"""빈 이미지 표 응답의 검토 상태와 스캔 경로 집계를 검증한다."""

import pytest

from eval.table_vlm_proto.path_b import VlmImageTableReader
from eval.table_vlm_proto.pipeline import process_pdf
from eval.table_vlm_proto.schema_validator import assert_valid
from eval.table_vlm_proto.synth import default_table_specs, make_scan_copy, make_table_pdf
from eval.table_vlm_proto.table_build import empty_document
from eval.table_vlm_proto.vlm_client import MockVlmClient


@pytest.fixture(params=[["표 없음"], None], ids=["no-table-with-issue", "empty-without-issues"])
def empty_table_response(request):
    """빈 HTML과 선택적인 표 없음 사유를 모의 응답으로 만든다."""
    issues = request.param
    response = {"title": None, "unit": None, "html": "<table></table>"}
    if issues is not None:
        response["issues"] = issues
    return response


def test_image_reader_distinguishes_empty_table_from_failure(empty_table_response):
    """빈 HTML에 issues가 있으면 표 없음으로 반환하고 없으면 실패 처리한다."""
    client = MockVlmClient({"image_table": lambda _: empty_table_response})
    reader = VlmImageTableReader(client)
    table = reader.read(b"mock-image", table_id="p0001_t01", page=1, bbox=[0, 0, 100, 100])
    doc = empty_document("scan", "0" * 64, [1])
    doc["tables"].append(table)
    assert_valid(doc)
    assert table["cells"] == []
    if "issues" in empty_table_response:
        assert table["review"]["reasons"] == ["no_table_in_image"]
        assert table["review"]["status"] != "repair_rejected"
        assert table["provenance"]["issues"] == ["표 없음"]
    else:
        assert table["review"] == {"status": "repair_rejected", "reasons": ["image_model_failed"]}


@pytest.fixture
def scanned_pdf(tmp_path):
    """텍스트 레이어가 없는 합성 PDF 한 쪽을 만든다."""
    source = tmp_path / "source.pdf"
    scan = tmp_path / "scan.pdf"
    make_table_pdf(source, default_table_specs()[:1])
    make_scan_copy(source, scan, dpi=72, noise=0, angle=0)
    return scan


def test_scanned_page_empty_table_outcome(scanned_pdf, empty_table_response):
    """스캔에서 표가 없다는 응답은 이미지 판독 실패에 넣지 않는다."""
    client = MockVlmClient({"image_table": lambda _: empty_table_response})
    doc, info = process_pdf(scanned_pdf, [1], docling_pages={}, doc_id="scan",
                            image_reader=VlmImageTableReader(client), crop_dpi=72)
    assert_valid(doc)
    assert doc["tables"] == []
    region, = info["regions"]
    assert region["kind"] == "scanned_page"
    request, = client.requests
    assert request.task == "image_table"
    if "issues" in empty_table_response:
        assert info["counts"]["image_table_failed"] == 0
        assert region["outcome"] == "scanned_page_no_table"
        assert info["errors"] == []
    else:
        assert info["counts"]["image_table_failed"] == 1
        assert region["outcome"] == "error"
        assert info["errors"][0]["error"] == "image_model_failed"
