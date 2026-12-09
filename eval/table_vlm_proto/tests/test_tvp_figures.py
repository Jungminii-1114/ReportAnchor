"""모의 VLM 응답으로 그림의 관찰값, 검색용 설명과 검토 상태를 확인한다."""
import pymupdf
import pytest

from eval.table_vlm_proto.figures import VlmFigureAnalyzer, observations_from_response, register_only_figure
from eval.table_vlm_proto.schema_validator import assert_valid
from eval.table_vlm_proto.table_build import empty_document
from eval.table_vlm_proto.vlm_client import MockVlmClient, VlmResponseError


_FIGURE_ID = "p0001_f01"
_BBOX = [0, 0, 110, 80]


@pytest.fixture
def figure_image() -> bytes:
    """값 하나를 인쇄한 막대 차트를 메모리에서 렌더링한다."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=110, height=80)
        page.draw_line((10, 60), (100, 60))
        page.draw_rect((22, 32, 45, 60), fill=(0.5, 0.5, 0.5))
        page.draw_rect((62, 23, 85, 60), fill=(0.5, 0.5, 0.5))
        page.insert_text((23, 27), "1,200")
        return page.get_pixmap().tobytes("png")


def _assert_valid(figure: dict) -> None:
    """그림을 문서에 담아 공통 스키마로 검사한다."""
    doc = empty_document("example", "0" * 64, [1])
    doc["figures"].append(figure)
    assert_valid(doc)


def test_figure_analyzer_requests_observations_and_description_separately(figure_image):
    """인쇄값의 PDF 확인, 축 추정값, 별도 설명 요청을 검증한다."""
    client = MockVlmClient({
        "figure_observations": lambda request: {
            "kind": "bar_chart", "title": "분기 실적 현황",
            "data_labels": [
                {"series": "매출", "category": "1분기", "value": "△1,200"},
                {"series": None, "category": None, "value": "50"},
            ],
            "estimated_values": [{"series": "매출", "category": "2분기", "value": "1,500"}],
            "notes": ["※ 잠정"],
        },
        "figure_description": lambda request: {"description": "두 분기의 매출을 비교하는 막대 차트다."},
    })
    pdf_words = [{"text": text} for text in ("분기", "실적", "현황", "1500", "※", "잠정")]
    pdf_words.extend({"text": text, "bbox": [x, 10, x + width, 20]}
                     for text, x, width in (("매출", 10, 20), ("1분기", 32, 23), ("△", 57, 7),
                                            ("1,", 65, 9), ("200", 75, 15)))
    caption = {"text": "그림 1 분기 실적", "bbox": [0, 81, 110, 90]}
    analyzer = VlmFigureAnalyzer(client, model="mock-model")
    figure = analyzer.analyze(figure_image, figure_id=_FIGURE_ID, page=1, bbox=_BBOX,
                              kind_hint="line_chart", caption=caption, pdf_words=pdf_words)
    _assert_valid(figure)
    observation_request, description_request = client.requests
    assert [request.task for request in client.requests] == ["figure_observations", "figure_description"]
    assert all(request.images == [figure_image] and request.model == "mock-model" for request in client.requests)
    assert '\nReference PDF words (JSON)\n["분기","실적","현황",' in observation_request.prompt
    assert "Reference PDF words (JSON)" not in description_request.prompt
    assert figure["kind"] == "bar_chart"
    assert figure["caption"] == caption
    title, printed, absent, estimate, note = figure["observations"]
    assert title["verified_in_pdf"] is True
    assert printed == {"kind": "data_label", "text": "매출 1분기 △1,200", "origin": "printed_label",
                       "series": "매출", "category": "1분기", "value": "△1,200", "verified_in_pdf": True}
    assert absent["verified_in_pdf"] is False
    assert (estimate["kind"], estimate["origin"], estimate["verified_in_pdf"]) == (
        "estimated_value", "axis_estimate", False,
    )
    assert note["verified_in_pdf"] is True
    assert figure["description"] == {"text": "두 분기의 매출을 비교하는 막대 차트다.", "use": "search_only"}
    assert figure["review"] == {"status": "needs_source_check", "reasons": ["image_extraction", "axis_estimates_present"]}
    assert figure["provenance"] == {"analyzer": "vlm:mock-model", "observation_request_key": observation_request.key(),
                                     "description_request_key": description_request.key(), "vlm_sources": ["mock", "mock"]}


def test_observations_map_other_printed_fields_and_empty_pdf_words():
    """각 인쇄 글자 필드의 형식과 빈 PDF 글자 목록을 확인한다."""
    observations = observations_from_response({
        "axis_titles": ["분기"], "units": ["억원"], "legend": ["국내"], "categories": ["1분기"],
        "notes": ["자료: 실적 보고서"], "nodes": ["A"], "edges": [{"from": "A", "to": "B"}],
        "events": [{"date": "2025", "text": "확장"}],
    }, [])
    assert [(item["kind"], item["text"]) for item in observations] == [
        ("axis_title", "분기"), ("unit", "억원"), ("legend", "국내"), ("category", "1분기"),
        ("note", "자료: 실적 보고서"), ("node", "A"), ("edge", "A → B"), ("event", "2025 확장"),
    ]
    assert all(item["origin"] == "printed_text" and item["verified_in_pdf"] is False for item in observations)


def test_figure_analyzer_can_skip_description(figure_image):
    """설명을 끄면 관찰값만 요청하고 종류 힌트를 유지한다."""
    client = MockVlmClient({"figure_observations": lambda request: {"kind": None, "units": ["억원"]}})
    analyzer = VlmFigureAnalyzer(client, describe=False)
    figure = analyzer.analyze(figure_image, figure_id=_FIGURE_ID, page=1, bbox=_BBOX, kind_hint="bar_chart")
    _assert_valid(figure)
    assert [request.task for request in client.requests] == ["figure_observations"]
    assert figure["kind"] == "bar_chart"
    assert figure["description"] is None
    assert figure["provenance"]["description_request_key"] is None
    assert "verified_in_pdf" not in figure["observations"][0]


def test_pdf_word_limit_applies_to_prompt_only(figure_image):
    """요청에는 PDF 단어 300개를 넣고 검증에는 전체를 사용한다."""
    client = MockVlmClient({"figure_observations": lambda request: {"kind": "other", "title": "마지막 단어"}})
    analyzer = VlmFigureAnalyzer(client, describe=False)
    pdf_words = [{"text": "앞 단어"}] * 300 + [{"text": "마지막 단어"}]
    figure = analyzer.analyze(figure_image, figure_id=_FIGURE_ID, page=1, bbox=_BBOX, pdf_words=pdf_words)
    prompt = client.requests[0].prompt
    assert prompt.count('"앞 단어"') == 300
    assert '"마지막 단어"' not in prompt
    assert figure["observations"][0]["verified_in_pdf"] is True


def test_description_failure_keeps_observations(figure_image):
    """설명 호출이 실패해도 관찰값은 유지된다."""
    def fail(request):
        """파싱할 수 없는 모의 설명 응답을 전달한다."""
        raise VlmResponseError("설명 응답 파싱 실패")

    client = MockVlmClient({"figure_observations": lambda request: {"kind": "other", "title": "실적"},
                            "figure_description": fail})
    figure = VlmFigureAnalyzer(client).analyze(figure_image, figure_id=_FIGURE_ID, page=1, bbox=_BBOX)
    _assert_valid(figure)
    assert figure["observations"] == [{"kind": "title", "text": "실적", "origin": "printed_text"}]
    assert figure["description"] is None
    assert figure["review"] == {"status": "needs_source_check", "reasons": ["image_extraction", "description_failed"]}


def test_figure_analyzer_rejects_malformed_observations(figure_image):
    """관찰값 응답이 깨져도 별도 요청의 설명을 유지한다."""
    client = MockVlmClient({
        "figure_observations": lambda request: {"kind": "bar_chart", "data_labels": [{"value": 1200}]},
        "figure_description": lambda request: {"description": "매출 비교 그래프"},
    })
    figure = VlmFigureAnalyzer(client).analyze(figure_image, figure_id=_FIGURE_ID, page=1, bbox=_BBOX)
    _assert_valid(figure)
    assert figure["observations"] == []
    assert figure["description"] == {"text": "매출 비교 그래프", "use": "search_only"}
    assert figure["review"] == {"status": "repair_rejected", "reasons": ["figure_model_failed"]}


def test_register_only_figure_preserves_caption_and_reason():
    """위치만 등록한 그림도 공통 스키마에 맞는다."""
    caption = {"text": "회사 로고", "bbox": None}
    figure = register_only_figure(_FIGURE_ID, 1, _BBOX, "photo", caption)
    _assert_valid(figure)
    assert figure["source_path"] == "register_only"
    assert figure["caption"] == caption
    assert figure["review"] == {"status": "ok", "reasons": ["photo_or_logo"]}
    assert figure["observations"] == []
    assert figure["description"] is None
