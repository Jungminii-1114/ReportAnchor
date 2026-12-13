from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reportanchor.plugins.chunk_graph import FLAG, MAX_NODES, create_router, plugin_enabled

PATH = "/api/plugins/chunk-graph"


def client_for(documents, turns=()):
    demos = {}
    for doc_id, texts in documents.items():
        lookup, blocks = {}, {}
        for page, text in enumerate(texts, 1):
            key = f"row &{page}"
            lookup[key] = dict(chunk_id=key, pdf_pages=[page], text=text, source_spans=[{"block_id": key}])
            blocks[key] = dict(kind="text", source_locator=dict(type="pdf_page_bbox", pdf_page=page, bbox=[1, 2, 3, 4]))
        demos[doc_id] = SimpleNamespace(lookup=lookup, blocks=blocks)
    rag = SimpleNamespace(documents=lambda: [dict(document_id=key, document_version="v", title=key)
                                             for key in documents], demo=demos.get)
    sessions = SimpleNamespace(get_session=lambda key: {"session_id": key} if key == "s" else None,
                               list_turns=lambda key: turns)
    app = FastAPI()
    app.include_router(create_router(SimpleNamespace(rag=rag, store=SimpleNamespace(sessions=sessions))))
    return TestClient(app)


@pytest.fixture(autouse=True)
def default_flag(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)


def test_flag_read_at_request_time(monkeypatch):
    assert plugin_enabled({})
    client = client_for({})
    for value in ("0", "FALSE", "Off", "no"):
        monkeypatch.setenv(FLAG, value)
        assert client.get(PATH + "/status").json() == {"enabled": False}
        assert client.get(PATH).status_code == 404
    monkeypatch.setenv(FLAG, "true")
    assert client.get(PATH + "/status").json() == {"enabled": True}
    assert client.get(PATH).json() == {"nodes": [], "edges": [], "clusters": []}


def test_similarity_alone_never_creates_influence():
    client = client_for({"a": ["운영비 절감 계획", "운영비 절감 계획"]})
    graph = client.get(PATH).json()
    assert [e["type"] for e in graph["edges"]] == ["related"]
    assert graph["edges"][0]["weight"] == 1
    assert graph == client.get(PATH).json()


@pytest.mark.parametrize(("left", "right"), [
    ("2023년 10억원", "2024년 12억원"), ("10억 원", "20억 원"),
    ("1억원", "120백만원"), ("US$1,821.9", "2,000달러"),
])
def test_contrast_values_are_visible_and_nearby(left, right):
    graph = client_for({"a": ["운영비는 " + left], "b": ["운영비 " + right]}).get(PATH).json()
    edge, = graph["edges"]
    assert edge["type"] == "contrast"
    details = edge["contrast_details"]
    assert details["subject"] == "운영비"
    assert details["metric"] == "운영비"
    assert details["unit"]
    assert details["left"][0] in left and details["right"][0] in right
    first, second = graph["nodes"]
    assert first["id"] != second["id"]
    assert first["cluster_id"] == second["cluster_id"]
    assert abs(first["x"] - second["x"]) <= 150
    assert first["bbox"] == [1, 2, 3, 4]
    assert first["region_image_url"] == "/api/documents/a/pages/1/region?chunk_id=row+%261"


@pytest.mark.parametrize(("metric", "left", "right", "unit"), [
    ("체재기간", "6.5일", "6.3일", "일"),
    ("방문율", "12.3%", "10.1%", "%"),
    ("증감률", "2.0%p", "1.5%p", "%p"),
    ("체재일수", "7박", "6박", "박"),
    ("조사기간", "1분기", "2분기", "분기"),
    ("지출액", "US$1,821.9", "US$1,800", "US$"),
    ("체재 기간", "6.5일", "6.3일", "일"),
])
def test_contrast_names_the_metric_and_both_measurements(metric, left, right, unit):
    graph = client_for({"a": [f"{metric}은 {left}", f"{metric} {right}"]}).get(PATH).json()
    edge, = graph["edges"]
    assert edge["type"] == "contrast"
    assert edge["reason"] == f"{metric}: {left} vs {right}"
    assert edge["contrast_details"] == dict(subject=metric.split()[-1], metric=metric, unit=unit,
                                           left=[left], right=[right])


@pytest.mark.parametrize(("left", "right"), [
    ("서울 지하철 승객 80명", "서울 도서관 예산 30억원"),
    ("서울 80명", "서울 30억원"),
    ("서울 승객 80명, 예산 10억원", "서울 승객 80명, 수익 30억원"),
    ("운영비 현황. 방문자 30명", "운영비 현황. 직원 40명"),
    ("기간 | 1 | 2 | 3", "기간 6.3일"),
    ("기간 1", "기간 6.3일"),
    ("기간 1월", "기간 6.3일"),
    ("기간 1일정", "기간 6.3일"),
    ("기간 12", "기간 13"),
    ("조사 기간 10일", "체재 기간 6.3일"),
    ("운영비 50%", "운영비 50명"),
    ("운영비 세전", "운영비 세후"),
    ("운영비 단위 백만원", "운영비 단위 천원"),
    ("운영비 US$1,821.9", "운영비 1,821백만원"),
    ("운영비 1억 원", "운영비 100백만원"),
    ("운영비 1.5백만원", "운영비 1,500,000원"),
    ("운영비 US$1,821.90", "운영비 1821.9달러"),
    ("운영비 2023년 10억원", "운영비 2024년 10억원"),
])
def test_contrast_requires_different_values_for_the_same_metric(left, right):
    graph = client_for({"a": [left, right]}).get(PATH).json()
    assert not any(edge["type"] == "contrast" for edge in graph["edges"])


def test_contrast_highlights_only_the_values_bound_to_the_shared_metric():
    graph = client_for({"a": ["서울 승객 80명 예산 10억원", "서울 승객 90명 수익 30억원"]}).get(PATH).json()
    edge, = graph["edges"]
    assert edge["contrast_details"] == dict(subject="승객", metric="승객", unit="명", left=["80명"], right=["90명"])


def influences(graph):
    return [(edge["source"], edge["target"]) for edge in graph["edges"]
            if edge["type"] == "influence" and edge["directed"]]


def test_reference_requires_unique_heading_in_same_document():
    graph = client_for({
        "a": ["운영비는 표 3과 그림 2, 제2장을 참고합니다.", "[표 3] 운영비", "그림 2 분포", "제2장 분석",
              "표 4를 참조하세요.", "표 4 참조", "표 5", "표 5", "표 5를 봅니다.", "그림 7을 참조합니다."],
        "b": ["그림 7 분포"],
    }).get(PATH).json()
    assert influences(graph) == [("a:row &1", f"a:row &{i}") for i in (2, 3, 4)]


@pytest.mark.parametrize("mention", [
    "첨부할 그림 2개를 고르세요.", "표 3개를 제출합니다.", "표 3개의 합계", "그림 2 개를 선택합니다.",
    "표 3건", "표 3명", "그림 2쪽", "그림 2장을 추가합니다.", "그림 2 장을 인쇄합니다.",
    "제2장의 개수", "제2장수", "그림 2개수", "표 3이상", "표 3번", "그림 2단계", "표 3.1 참조",
    "첨부할 그림 2(개)", "첨부할 그림 2 개의 크기",
    "그림 2 개만 제출하세요.", "그림 2 개도 충분합니다.",
    "제출할 표 3 건까지", "선택한 그림 2 명씩", "첨부한 표 3 쪽부터", "첨부한 그림 2 장만으로도 충분합니다.",
    "첨부한 그림 2 개뿐입니다.", "제출할 표 3 건, 나머지는 보류", "첨부한 그림 2 장.", "표 3 kg도 충분합니다.",
])
def test_quantities_and_partial_labels_never_create_influence(mention):
    graph = client_for({"a": [mention, "표 3 운영비", "그림 2 분포", "제2장 분석"]}).get(PATH).json()
    assert influences(graph) == []


@pytest.mark.parametrize(("mention", "heading"), [
    ("그림 2 참조", "그림 2 개요"),
    ("그림 2에서", "그림 2 분포"),
    ("표 3과 같이", "표 3 운영비"),
    ("(그림 2)", "그림 2 분포"),
])
def test_reference_constructions_resolve_to_the_caption(mention, heading):
    graph = client_for({"a": [mention, heading]}).get(PATH).json()
    assert influences(graph) == [("a:row &1", "a:row &2")]


@pytest.mark.parametrize("suffix", [
    "", " 참조", ".", "은 다음과 같다", "는", "이", "가", "을", "를", "에", "에서", "의 결과",
    "과", "와", "참조", "참고",
])
def test_reference_boundaries_preserve_explicit_mentions(suffix):
    graph = client_for({"a": ["자세한 내용은 표 3" + suffix, "표 3 개요"]}).get(PATH).json()
    assert influences(graph) == [("a:row &1", "a:row &2")]


def test_sampling_preserves_a_distant_target_and_never_resolves_partial_numbers():
    pages = ["자세한 내용은 표 3을 참고하세요.", "중간 내용", "표 3 운영비"]
    graph = client_for({"a": pages}).get(PATH, params={"max_nodes": 2}).json()
    assert influences(graph) == [("a:row &1", "a:row &3")]
    pages[0] = "가" * 416 + " 표 31 참조"
    assert influences(client_for({"a": pages}).get(PATH).json()) == []


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_co_citation_never_creates_influence_in_either_direction(order):
    citations = [dict(n=n, document_id="a", document_version="v", chunk_id=f"row &{page}")
                 for page, n in enumerate(order, 1)]
    turn = dict(seq=7, status="completed", mode="qa", final_review=dict(answer=dict(citations=citations)))
    client = client_for({"a": ["바다", "농업"]}, [turn])
    graph = client.get(PATH, params={"session_id": "s"}).json()
    assert {node["id"] for node in graph["nodes"]} == {"a:row &1", "a:row &2"}
    assert not any(edge["type"] == "influence" for edge in graph["edges"])
    assert graph == client.get(PATH).json()


def test_filter_limits_and_payload():
    client = client_for({"a": ["수익 " * 400] * 220, "b": ["기타"], "c": ["원가"]})
    graph = client.get(PATH, params={"doc_ids": "b,a", "max_nodes": 12}).json()
    assert len(graph["nodes"]) == 12
    assert {node["doc_id"] for node in graph["nodes"]} == {"a", "b"}
    assert sum(topic["count"] for topic in graph["clusters"]) == 12
    assert all(len(node["snippet"]) <= 420 for node in graph["nodes"])
    assert len(graph["edges"]) <= 24
    assert client.get(PATH, params={"doc_ids": "missing"}).json()["nodes"] == []
    for limit in (0, MAX_NODES + 1):
        assert client.get(PATH, params={"max_nodes": limit}).status_code == 422
