"""금붕어 감사(비하드코딩 T-05·후속 형식) P1 회귀: 코드 경로 가드, N-10 경로 모순, 실제로 보인 양 기준 축약,
문서 10개 초과, 차례 실행의 T-05 형식."""

from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from ollama_fake import BASE, FakeOllama, make_pdf, wait_job
from reportanchor import followup, router
from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.rag_adapter import RagAdapter

SHORT = {"form": "sentences", "length": "short"}
REVISION = {"route": "needs_clarification", "followup_kind": "format_change", "output_format": SHORT}
SHORTER = "더 간단하게 볼 수 없어?"
SIMPLIFY = "이렇게 보니까 너무 어려운데 각 문서 어떤 문서인지 개요만 알려줄 수 있을까?"


@pytest.fixture
def chat(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "no-dist",
                        autodetect_model=False, local_model="audit-test-model")
    fake = FakeOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        ids = []
        for name, subject in (("H1", "의료기기"), ("H4", "관광객"), ("H5", "청소년")):
            pages = tuple(f"{subject} 조사 {part}을 설명한다." for part in ("목적", "방법", "결과", "대상", "결론"))
            upload = client.post("/api/documents/upload",
                                 files={"file": (f"{name}_report.pdf", make_pdf(pages), "application/pdf")})
            assert upload.status_code == 202, upload.text
            ids.append(wait_job(client, upload.json()["job_id"])["result"]["document_id"])
        session = client.post("/api/sessions", json={"document_ids": ids})
        state = {"session_id": session.json()["session_id"]}

        def ask(question, n10, selected=None):
            fake.n10 = n10
            body = {**state, "document_ids": selected or ids, "question": question}
            response = client.post("/api/queries", json=body)
            assert response.status_code == 202, response.text
            job = wait_job(client, response.json()["job_id"])
            assert job["status"] == "completed", job
            state["previous_turn_job_id"] = job["job_id"]
            return job["result"]

        yield ask, ids


def counts(review):
    assert review["route"] == "T-05"
    return [len(block["sentences"]) for block in review["answer"]["blocks"]]


# P1-1: 코드가 먼저 판단한 후속도 수치·쪽 질문은 새 질문이다.
@pytest.mark.parametrize("question", ["30%가 무슨 뜻이야?", "2쪽 짧게", "2025년이 무슨 뜻이야?"])
def test_code_followup_does_not_swallow_figures_or_pages(question):
    assert followup.classify_followup(question, has_previous=True) == "none"


@pytest.mark.parametrize(("question", "kind"), [("무슨 말이야?", "confusion"), ("3줄로 줄여줘", "format_change"),
                                                ("짧게", "format_change")])
def test_code_followup_still_handles_bare_reactions(question, kind):
    assert followup.classify_followup(question, has_previous=True) == kind


# P1-2: N-10이 사실 조회 경로를 고르면서 후속 형식이라고 표시한 모순은 새 질문으로 처리한다.
@pytest.mark.parametrize("question", ["관광보고서.pdf에서 조사 대상은 누구야?", "청소년 음주율 표로 알려줘"])
@pytest.mark.parametrize("kind", ["format_change", "confusion", "complaint"])
def test_model_followup_on_fact_route_is_a_new_question(question, kind):
    assert followup.accept_model_followup(kind, question, has_previous=True, model_output_format=SHORT,
                                          model_route="T-01") == "none"
    decision = router.interpret({"route": "T-01", "requested_tools": ["T-01"], "followup_kind": kind,
                                 "output_format": SHORT}, question, 3, has_previous=True)
    assert decision.followup_kind == "none" and decision.executed_tool == "T-01"


@pytest.mark.parametrize("route", ["T-05", "needs_clarification", "general_chat", None])
def test_model_format_change_still_accepted_off_fact_routes(route):
    for question in (SIMPLIFY, SHORTER):
        assert followup.accept_model_followup("format_change", question, has_previous=True,
                                              model_output_format=SHORT, model_route=route) == "format_change"


# P1-5: 차례 실행에서 T-05가 첫 작업이 아니어도 N-10의 요약 형식을 받는다.
def test_sequential_t05_keeps_model_format_when_not_first():
    decision = router.interpret({"route": "T-01", "requested_tools": ["T-01", "T-05"], "summary_scope": "whole",
                                 "output_format": SHORT}, "조사 대상 찾아주고 문서가 어떤 문서인지 개요만 알려줘", 3)
    assert decision.requested_tools == ("T-01", "T-05")
    assert decision.output_format == SHORT


# P1-3: 축약은 직전에 실제로 보인 문장 수에서 한 단계 줄인다.
def test_step_down_uses_displayed_count_not_requested_limit(chat):
    ask, ids = chat
    first = ask("H1 문서 전체를 10줄로 요약해줘", {"route": "T-05"}, [ids[0]])
    shown, = counts(first)
    assert 1 < shown < 10
    shorter = ask(SHORTER, REVISION, [ids[0]])
    assert counts(shorter) == [shown - 1]


def test_step_down_after_deselecting_documents_counts_only_kept_ones(chat):
    ask, ids = chat
    first = ask("문서 전체를 3줄로 요약해줘", {"route": "T-05"})
    assert counts(first) == [1, 1, 1]
    kept = ask(SHORTER, REVISION, [ids[0]])
    assert counts(kept) == [1]
    assert "이미 한 문장" in kept["scope_notice"]


def test_floor_keeps_newly_requested_form(chat):
    ask, _ = chat
    ask("문서 전체를 3줄로 요약해줘", {"route": "T-05"})
    table = ask(SHORTER, {**REVISION, "output_format": {"form": "bullets", "length": "short"}})
    assert counts(table) == [1, 1, 1]
    assert all(block["form"] == "bullets" for block in table["answer"]["blocks"])
    assert "문서당 한 문장" in table["scope_notice"]


# P1-4: 문서가 10개를 넘으면 총량 한도로 문서를 빼지 않고 문서마다 두 문장에 머문다.
def test_more_than_ten_documents_never_hide_documents():
    ids = [f"d{index}" for index in range(11)]
    docs = {key: {"title": f"문서 {key}"} for key in ids}
    turn: dict = {}
    previous = {"executed": ids, "result": {"answer": {"blocks": [
        {"title": f"문서 {key}", "sentences": [{}, {}]} for key in ids]}}}
    prior = {"output_format": SHORT}
    stub = SimpleNamespace(_shown_counts=RagAdapter._shown_counts)
    fmt = RagAdapter._condensed_format(stub, dict(SHORT), prior, previous, ids, docs, turn)
    assert "max_sentences" not in fmt and fmt["length"] == "short"
    assert "문서 이름" in turn["length_notice"]


def test_ambiguous_titles_fall_back_to_stored_limit():
    ids = ["a", "b"]
    docs = {"a": {"title": "같은 제목"}, "b": {"title": "같은 제목"}}
    previous = {"executed": ids, "result": {"answer": {"blocks": [
        {"title": "같은 제목", "sentences": [{}]}, {"title": "같은 제목", "sentences": [{}, {}]}]}}}
    assert RagAdapter._shown_counts(previous, docs) is None
    stub = SimpleNamespace(_shown_counts=RagAdapter._shown_counts)
    turn: dict = {}
    fmt = RagAdapter._condensed_format(stub, dict(SHORT), {"output_format": {**SHORT, "max_sentences": 4}},
                                       previous, ids, docs, turn)
    assert fmt["max_sentences"] == 3 and "length_notice" not in turn
