"""이미지 표 변환과 VLM 응답 실패를 모의 호출로 검증한다."""
import pymupdf
import pytest

from eval.table_vlm_proto.path_b import VlmImageTableReader, html_table_to_cells
from eval.table_vlm_proto.schema_validator import assert_valid
from eval.table_vlm_proto.table_build import empty_document
from eval.table_vlm_proto.vlm_client import DryRunSkipped, LiveCallBlocked, MockVlmClient, VlmResponseError


_TABLE_ID = "p0001_t01"
_BBOX = [0, 0, 100, 70]


@pytest.fixture
def table_image() -> bytes:
    """두 열이 있는 표의 PNG를 메모리에서 만든다."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=100, height=70)
        page.draw_rect((4, 4, 96, 66))
        page.draw_line((4, 35), (96, 35))
        page.draw_line((50, 4), (50, 66))
        for x, y, text in ((10, 23, "Year"), (57, 23, "Sales"), (10, 54, "2025"), (57, 54, "12")):
            page.insert_text((x, y), text)
        return page.get_pixmap().tobytes("png")


def _assert_valid(table: dict) -> None:
    """이미지 표를 문서로 감싸 공통 스키마에 대조한다."""
    doc = empty_document("example", "0" * 64, [1])
    doc["tables"].append(table)
    assert_valid(doc)


def test_html_table_preserves_spans_headers_and_text():
    """머리글, 여러 행의 병합, 원문 글자와 잘못된 span을 처리한다."""
    cells = html_table_to_cells("""
        <table><thead>
          <tr><td rowspan="2">구분</td><th colspan="2">A &amp; <b>B</b><br/>합계</th></tr>
          <tr><td>2024</td><td>2025</td></tr>
        </thead><tbody>
          <tr><th>매출</th><td rowspan="bad" colspan="0">12</td><td></td></tr>
        </tbody></table><table><tr><td>두 번째 표</td></tr></table>
    """)
    assert [(cell["row"], cell["col"], cell["row_span"], cell["col_span"], cell["text"], cell["is_header"])
            for cell in cells] == [
        (0, 0, 2, 1, "구분", True), (0, 1, 1, 2, "A & B 합계", True),
        (1, 1, 1, 1, "2024", True), (1, 2, 1, 1, "2025", True),
        (2, 0, 1, 1, "매출", True), (2, 1, 1, 1, "12", False), (2, 2, 1, 1, "", False),
    ]


def test_colspan_skips_occupied_slots_across_its_entire_width():
    """병합 셀의 시작 칸이 비어 있어도 전체 열 범위의 겹침을 검사한다."""
    html = '<table><tr><td>A<td rowspan="2">B<tr><td colspan="2">C</table>'
    assert [(cell["row"], cell["col"]) for cell in html_table_to_cells(html)] == [(0, 0), (0, 1), (1, 2)]


def test_image_table_reader_builds_valid_source_check_table(table_image):
    """표 요청의 입력, 머리글 연결과 검토 사유를 검증한다."""
    client = MockVlmClient({"image_table": lambda request: {
        "html": "<table><thead><tr><td>연도</td><td>매출</td></tr></thead>"
                "<tr><th>2025</th><td>12</td></tr></table>",
        "title": "연간 실적", "unit": "억원", "issues": ["모서리가 흐림"],
    }})
    reader = VlmImageTableReader(client, model="mock-model")
    table = reader.read(table_image, table_id=_TABLE_ID, page=1, bbox=_BBOX, context={"section": "실적"})
    _assert_valid(table)
    request, = client.requests
    assert (request.task, request.model, request.images, request.json_format) == (
        "image_table", "mock-model", [table_image], True,
    )
    assert '"section":"실적"' in request.prompt
    assert table["title"] == {"text": "연간 실적", "bbox": None}
    assert table["unit"] == {"text": "억원", "bbox": None}
    assert table["source_path"] == "image_model"
    assert (table["num_rows"], table["num_cols"]) == (2, 2)
    assert all(cell["bbox"] is None and cell["word_ids"] == [] for cell in table["cells"])
    assert table["cells"][-1]["header_cell_ids"] == {"row": [f"{_TABLE_ID}_r01_c00"], "col": [f"{_TABLE_ID}_r00_c01"]}
    assert table["review"] == {"status": "needs_source_check", "reasons": ["image_extraction", "model_reported_issues"]}
    assert table["provenance"] == {"reader": "vlm:mock-model", "request_key": request.key(),
                                    "vlm_source": "mock", "issues": ["모서리가 흐림"]}


@pytest.mark.parametrize("data", [{}, {"html": "글자만 있음"}, {"html": None}])
def test_image_table_reader_rejects_missing_table_html(table_image, data):
    """HTML 표가 없는 JSON 응답을 빈 표로 반환한다."""
    reader = VlmImageTableReader(MockVlmClient({"image_table": lambda request: data}))
    table = reader.read(table_image, table_id=_TABLE_ID, page=1, bbox=_BBOX)
    _assert_valid(table)
    assert table["cells"] == []
    assert (table["num_rows"], table["num_cols"]) == (0, 0)
    assert table["review"] == {"status": "repair_rejected", "reasons": ["image_model_failed"]}


@pytest.mark.parametrize("error", [VlmResponseError, LiveCallBlocked, DryRunSkipped])
def test_image_table_reader_handles_client_errors(table_image, error):
    """깨진 응답은 검토 대상으로 남기고 호출 제어 예외는 전달한다."""
    def fail(request):
        """지정된 VLM 예외를 발생시킨다."""
        raise error("mock")

    reader = VlmImageTableReader(MockVlmClient({"image_table": fail}))
    if error is VlmResponseError:
        table = reader.read(table_image, table_id=_TABLE_ID, page=1, bbox=_BBOX)
        _assert_valid(table)
        assert table["cells"] == []
        assert table["review"] == {"status": "repair_rejected", "reasons": ["image_model_failed"]}
    else:
        with pytest.raises(error, match="mock"):
            reader.read(table_image, table_id=_TABLE_ID, page=1, bbox=_BBOX)
