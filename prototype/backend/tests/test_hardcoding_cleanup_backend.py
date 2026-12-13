"""Issue 96 regressions for public hints, N-10, the opt-in pilot and the chunk graph."""

import inspect
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from ollama_fake import BASE, FakeOllama, make_pdf, wait_job
from reportanchor import decision_support, followup, router
from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.llm import ModelError, ModelManager
from reportanchor.plugins.chunk_graph import ChunkGraphConfig, _differences, _graph, _metric_values
from reportanchor.public_view import project_t04


def test_claim_scope_example_uses_only_the_selected_title_and_a_valid_page():
    result = {"claim_result": {"findings": [], "reason": "needs_claim_scope"}}
    docs = {"private-id": {"title": "X27_해양 관측.pdf", "page_count": 1}}
    summary = project_t04(result, docs)["summary"]
    assert "해양 관측" in summary and "1쪽" in summary
    assert all(identifier not in summary for identifier in ("H5", "X27", "private-id"))
    for missing in ({}, {"private-id": {"title": "private-id"}}, {**docs, "other": {"title": "다른 문서"}}):
        assert "선택한 문서의 특정 쪽 주장을 뽑아 검증해 줘" in project_t04(result, missing)["summary"]


@pytest.fixture
def chat(tmp_path, request):
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "no-dist",
                        autodetect_model=False, local_model=getattr(request, "param", "mock-model"))
    fake = FakeOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        ids = []
        for name in ("해양", "기상"):
            pages = tuple(f"{name} 관측 {part}을 설명한다." for part in ("목적", "방법", "지원 대상"))
            upload = client.post("/api/documents/upload",
                                 files={"file": (f"{name}.pdf", make_pdf(pages), "application/pdf")})
            ids.append(wait_job(client, upload.json()["job_id"])["result"]["document_id"])
        session = client.post("/api/sessions", json={"document_ids": ids})
        body = {"session_id": session.json()["session_id"], "document_ids": ids}

        def ask(question, n10=None, *, claims=None):
            fake.n10 = n10
            if claims is not None:
                fake.claims = claims
            start = len(fake.calls)
            response = client.post("/api/queries", json={**body, "question": question})
            assert response.status_code == 202, response.text
            job = wait_job(client, response.json()["job_id"])
            assert job["status"] == "completed", job
            body["previous_turn_job_id"] = job["job_id"]
            return job["result"], fake.calls[start:]

        yield ask


@pytest.mark.parametrize("kind", ["none", "confusion", "complaint"])
def test_n10_decides_how_to_handle_the_same_reaction(chat, kind):
    first = "해양 문서 전체를 요약해줘"
    summary, _ = chat(first, {"route": "T-05"})
    assert summary["answer"]["citations"]
    explanation = "해양 관측을 하는 목적을 소개하는 부분이에요."
    review, calls = chat("무슨 말이야?", {"route": "needs_clarification", "followup_kind": kind},
                         claims=[(explanation, True)])
    expected = ["N-10"] if kind == "none" else ["N-10", "N-04", "N-03"]
    assert [call["kind"] for call in calls] == expected
    assert any(message["content"] == first for message in calls[0]["body"]["messages"])
    if kind != "none":
        assert "해양.pdf" in review["summary_text"] and "1쪽" in review["summary_text"]
        assert explanation in review["summary_text"] and review["answer"]["citations"]
    else:
        assert review["thread_status"] == "clarification" and not review["answer"]["citations"]


@pytest.mark.parametrize("question", ["짧게", "표로 보여줘", "틀렸어", "무슨 말이야?"])
def test_model_none_cannot_be_overridden_by_offline_phrases(question):
    assert followup.classify_followup(question, has_previous=True) != "none"
    decision = router.interpret({"route": "needs_clarification", "followup_kind": "none"},
                                question, 1, has_previous=True)
    assert decision.followup_kind == "none" and decision.output_format is None


@pytest.mark.parametrize("chat", [None], indirect=True)
def test_offline_reaction_uses_the_code_classifier(chat):
    chat("해양 문서 전체를 요약해줘")
    review, calls = chat("무슨 말이야?")
    assert not calls and "해양.pdf" in review["summary_text"] and "1쪽" in review["summary_text"]
    assert review["answer"]["citations"] and review["summary_text"].count("?") == 1


@pytest.mark.parametrize("code", ["unreachable", "bad_json"])
def test_only_an_offline_classifier_can_fall_back_to_phrases(chat, monkeypatch, code):
    chat("해양 문서 전체를 요약해줘", {"route": "T-05"})

    def fail(*args, **kwargs):
        raise ModelError(code, "분류 실패")

    monkeypatch.setattr(ModelManager, "chat_json", fail)
    review, calls = chat("무슨 말이야?")
    if code == "unreachable":
        assert not calls and "해양.pdf" in review["summary_text"] and "1쪽" in review["summary_text"]
        assert review["answer"]["citations"] and review["summary_text"].count("?") == 1
    else:
        assert review["thread_status"] == "error"


@pytest.mark.parametrize("question", ["3쪽을 3줄로", "‘관측’ 3줄로", "표본 40개를 3줄로", "수심 알려줘 3줄로"])
def test_line_count_does_not_preempt_a_new_question(question):
    assert not followup.counted_revision(question)


def test_line_count_name_correction_and_pending_acceptance_skip_n10(chat):
    chat("해양 문서 전체를 1줄로 요약해줘", {"route": "T-05"})
    revised, calls = chat("3줄로")
    assert not calls and len(revised["answer"]["blocks"][0]["sentences"]) == 3
    offer, calls = chat("해양 말고 기상")
    assert not calls and "'응'" in offer["summary_text"]
    accepted, calls = chat("응")
    assert "N-10" not in [call["kind"] for call in calls]
    assert accepted["route"] == "T-05" and accepted["answer"]["blocks"][0]["title"] == "기상.pdf"


@pytest.mark.parametrize(("question", "n10"), [
    ("문서의 지원 대상은 누구야?", {"route": "general_chat", "followup_kind": "confusion"}),
    ("해양 말고 기상 2쪽 내용", {"route": "T-01", "followup_kind": "scope_correction"}),
    ("대상 맞아?", {"route": "needs_clarification", "followup_kind": "confusion"}),
])
def test_factual_requests_take_precedence_over_followups(chat, question, n10):
    summary, _ = chat("해양 문서 전체를 요약해줘", {"route": "T-05"})
    assert summary["answer"]["citations"]
    review, calls = chat(question, n10)
    assert review["route"] == "T-01"
    assert [call["kind"] for call in calls][:2] == ["N-10", "N-04"]


def test_pilot_supplies_its_own_n10_appendix_and_label():
    source = inspect.getsource(router)
    for example in ("경상운영비", "4,550백만원", "사업계획", "예산", "business plan", "budget"):
        assert example not in source
    default = router.build_n10_messages("질문", [])[0]["content"]
    enabled = router.build_n10_messages("질문", [], decision_support=True)[0]["content"]
    assert enabled == default + decision_support.router_prompt_appendix()
    assert decision_support.router_prompt_appendix() not in default
    assert router.PILOT_TOOLS[decision_support.ROUTE] == decision_support.TOOL_LABEL


@pytest.mark.parametrize(("text", "metric"), [
    ("| 수심 (km) | 염도 (%) |\n| --- | --- |\n| 2 | 3 |", "염도"),
    ("| 산호초 | 12개 |", "산호초"),
    ("부화 성공도: 91%", "부화 성공도"),
    ("퇴적물은 3kg", "퇴적물"),
    ("이번 조사에서 평균 수심은 2km", "평균 수심"),
    ("해외 표본 10건", "해외 표본"),
])
def test_metric_labels_come_from_the_source_structure(text, metric):
    assert metric in _metric_values(text)


def test_table_cell_paths_keep_distinct_rows_and_the_original_number():
    context = {"unit": "kg", "cells": [
        {"row_header_path": ["동쪽"], "column_header_path": ["퇴적물"], "value": "3"},
        {"row_header_path": ["서쪽"], "column_header_path": ["퇴적물"], "value": "4"},
        None,
    ]}
    values = _metric_values("| 동쪽 | 3 |\n| 서쪽 | 4 |", context)
    assert values["동쪽 퇴적물"]["kg"][3] == ("3", "kg")
    assert values["서쪽 퇴적물"]["kg"][4] == ("4", "kg")


def test_h4_measurements_with_incompatible_units_never_create_contrast_edges():
    rows = ["평균 체재기간 6.3일", "평균 체재기간 7박", "재방문율 57.1%", "재방문율 2.1%p",
            "1인 평균 지출 경비 US$1,821.9", "1인 평균 지출 경비 130만원"]
    demo = SimpleNamespace(lookup={str(i): {"page": i, "text": text} for i, text in enumerate(rows, 1)})
    rag = SimpleNamespace(documents=lambda: [{"id": "doc", "title": "관광 조사"}], demo=lambda key: demo)
    graph = _graph(SimpleNamespace(rag=rag), None, len(rows))
    assert len(graph["nodes"]) == len(rows) and graph["edges"]
    assert not any(edge["type"] == "contrast" for edge in graph["edges"])


@pytest.mark.parametrize(("left", "right"), [
    ("일", "박"), ("회", "배"), ("개", "곳"), ("%p", "p"), ("%", "%p"), ("명", "건"), ("kg", "톤"),
])
def test_incompatible_units_never_contrast(left, right):
    a = _metric_values(f"표본 3{left}")
    b = _metric_values(f"표본 7{right}")
    assert "표본" in a and "표본" in b
    assert _differences(a["표본"], b["표본"]) is None


@pytest.mark.parametrize("rate", ["표본 3명/일", "표본 3명 / 일", "표본 3명／일"])
def test_compound_units_do_not_contrast_with_plain_counts(rate):
    demo = SimpleNamespace(lookup={"a": {"page": 1, "text": rate}, "b": {"page": 2, "text": "표본 7명"}})
    rag = SimpleNamespace(documents=lambda: [{"id": "doc", "title": "관측"}], demo=lambda key: demo)
    graph = _graph(SimpleNamespace(rag=rag), None, 2)
    assert [edge["type"] for edge in graph["edges"]] == ["related"]


def test_graph_defaults_and_display_limits_are_independent_of_analysis():
    defaults = ChunkGraphConfig()
    assert (defaults.default_nodes, defaults.max_nodes, defaults.influence_multiplier) == (120, 200, 2)
    assert (defaults.max_clusters, defaults.max_topics, defaults.grid_aspect) == (18, 12, 1.4)
    assert (defaults.topic_spacing, defaults.node_spacing) == ((800, 600), (150, 100))
    assert (defaults.similarity_threshold, defaults.similarity_digits) == (0.28, 4)
    assert (defaults.contrast_degree, defaults.related_degree) == (2, 4)
    assert (defaults.max_value_chars, defaults.max_contrast_values) == (32, 4)
    assert (defaults.snippet_chars, defaults.title_chars, defaults.section_chars, defaults.label_chars) == (
        420, 120, 90, 36)
    demo = SimpleNamespace(lookup={str(i): {"page": i, "text": f"관측 기록\n수심 {i}km"} for i in (1, 2)})
    rag = SimpleNamespace(documents=lambda: [{"id": "d", "title": "관측"}], demo=lambda key: demo)
    graph = _graph(SimpleNamespace(rag=rag), None, 2, ChunkGraphConfig(snippet_chars=2))
    assert all(node["snippet"] == "관측" for node in graph["nodes"])
    edge, = graph["edges"]
    assert edge["type"] == "contrast" and edge["contrast_details"]["metric"] == "수심"
