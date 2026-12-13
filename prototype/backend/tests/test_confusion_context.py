"""Follow-ups explain a cited sentence using its own page, without a new search."""

import json
from unittest.mock import patch

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from ollama_fake import BASE, FakeOllama, N10_T01, wait_job
from reportanchor import router
from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.rag_adapter import _first_cited_segment


TITLE = "관측 실습.pdf"
OPENING = "가상의 관측소를 이용한 연습 문제"
INTRO = "다음 상황을 가정한다."
FACT = "측정 장치가 멈췄다."
NEIGHBOR = "담당자는 예비 장치를 준비한다."
OTHER_PAGE = "지원 대상은 신규 신청자이다."
EXPLANATION = "연습 문제에서 측정 장치가 멈춘 상황을 가정한 거예요."
CONFUSION = {"route": "needs_clarification", "followup_kind": "confusion"}
DOCUMENT_QUESTION = "문서의 지원 대상은 누구야?"


def scenario_pdf():
    with pymupdf.open() as doc:
        page = doc.new_page()
        for index, text in enumerate((OPENING, INTRO, "관측실은 비어 있다.", FACT, NEIGHBOR)):
            page.insert_text((72, 72 + index * 60), text, fontname="korea", fontsize=16 if index == 0 else 11)
        doc.new_page().insert_text((72, 72), OTHER_PAGE, fontname="korea")
        return doc.tobytes()


@pytest.fixture
def conversation(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "no-dist",
                        autodetect_model=False, local_model="mock-model")
    fake = FakeOllama()
    app = create_app(settings, ollama_transport=httpx.MockTransport(fake))
    with TestClient(app, base_url=BASE) as client:
        upload = client.post("/api/documents/upload", files={"file": (TITLE, scenario_pdf(), "application/pdf")})
        key = wait_job(client, upload.json()["job_id"])["result"]["document_id"]
        session = client.post("/api/sessions", json={"document_ids": [key]})
        body = {"session_id": session.json()["session_id"], "document_ids": [key]}

        def ask(question, n10=CONFUSION):
            fake.n10 = n10
            start = len(fake.calls)
            response = client.post("/api/queries", json={**body, "question": question})
            assert response.status_code == 202, response.text
            job = wait_job(client, response.json()["job_id"])
            assert job["status"] == "completed", job
            body["previous_turn_job_id"] = job["job_id"]
            return job["result"], fake.calls[start:]

        fake.claims = [(FACT, True)]
        first, _ = ask("측정 장치에 무슨 일이 있었나요?", N10_T01)
        assert [claim["claim_text"] for claim in first["verified_claims"]] == [FACT], first
        fake.claims = [(EXPLANATION, True)]
        yield ask, fake, app.state.ra, first["answer"]["citations"][0]


def assert_guidance(review):
    text = review["summary_text"]
    assert TITLE in text and "1쪽" in text and OPENING in text
    assert "줄이면" not in text and FACT not in text
    assert text.count("?") == 1
    assert any(OPENING in citation["quote"] for citation in review["answer"]["citations"])


@pytest.mark.parametrize(("question", "kind"), [("갑자기요?", "confusion"), ("너무 애매해", "complaint")])
def test_reexplains_in_verified_page_context(conversation, question, kind):
    ask, _, state, original = conversation
    review, calls = ask(question, {**CONFUSION, "followup_kind": kind})
    assert [call["kind"] for call in calls] == ["N-10", "N-04", "N-03"]
    for call in calls[1:]:
        payload = json.loads(call["body"]["messages"][-1]["content"])
        context = "\n".join(item["context_text"] for item in payload["evidence"])
        assert all(text in context for text in (OPENING, INTRO, FACT, NEIGHBOR))
        assert OTHER_PAGE not in context
    text = review["summary_text"]
    assert TITLE in text and "1쪽" in text and EXPLANATION in text and FACT not in text
    answer = review["answer"]
    assert answer["blocks"][0]["segments"][0]["cite"] == [c["n"] for c in answer["citations"]]
    assert {c["chunk_id"] for c in answer["citations"]} == {s["chunk_id"] for s in review["sources"]}
    demo = state.rag.demo(original["document_id"])
    highlighted = {demo.blocks[key]["text"].strip() for c in answer["citations"] for key in c["highlight_block_ids"]}
    assert {OPENING, FACT, NEIGHBOR} <= highlighted
    assert all(c["page"] == 1 and c["document_id"] == original["document_id"] for c in answer["citations"])


@pytest.mark.parametrize("question", ["갑자기요?", "너무 애매해", "문서의 이 부분이 이해가 안 돼요?"])
def test_offline_reaction_gives_location_and_one_question(conversation, question):
    ask, _, state, _ = conversation
    state.models.set("local", "", None)
    state.rag.apply_model()
    first, calls = ask(question)
    assert not calls
    assert_guidance(first)
    second, calls = ask("???")
    assert not calls
    assert_guidance(second)
    assert first["summary_text"] != second["summary_text"]


def test_repeated_confusion_skips_generation(conversation):
    ask, _, _, _ = conversation
    first, _ = ask("갑자기요?")
    second, calls = ask("???")
    assert all(call["kind"] == "N-10" for call in calls)
    assert_guidance(second)
    assert first["summary_text"] != second["summary_text"]
    assert first["answer"]["citations"] == second["answer"]["citations"]


def test_nearest_heading_is_kept_but_search_only_neighbors_are_excluded(conversation):
    ask, _, state, original = conversation
    demo = state.rag.demo(original["document_id"])
    blocks = demo.page_blocks[demo.doc_id, demo.version, 1]
    anchor = next(block for block in blocks if block["text"].strip() == FACT)
    heading = {**anchor, "block_id": "section", "text": "장치 점검", "heading_level": 2}
    blocks.insert(2, heading)
    demo.blocks[heading["block_id"]] = heading
    blocks[-1]["search_only"] = True
    review, calls = ask("갑자기요?")
    assert [call["kind"] for call in calls] == ["N-10", "N-04", "N-03"]
    for call in calls[1:]:
        payload = json.loads(call["body"]["messages"][-1]["content"])
        context = payload["evidence"][0]["context_text"]
        assert heading["text"] in context and NEIGHBOR not in context
    citation, = review["answer"]["citations"]
    assert "section" in citation["highlight_block_ids"]
    assert blocks[-1]["block_id"] not in citation["highlight_block_ids"]


@pytest.mark.parametrize("block", [
    {"type": "comparison", "sentence": [{"text": FACT, "cite": [1, 2]}]},
    {"type": "checklist", "items": [{"detail": "확인 전", "verdict": "undetermined", "cite": [1]},
                                   {"detail": FACT, "verdict": "met", "cite": [1, 2]}]},
])
def test_multi_source_statement_requires_every_citation_to_be_current(block):
    citations = [{"n": 1}, {"n": 2}]
    answer = {"blocks": [block], "citations": citations}
    assert _first_cited_segment(answer, lambda c: c["n"] == 1) is None
    assert _first_cited_segment(answer, lambda c: True) == (FACT, citations)


@pytest.mark.parametrize("failure", ["copy", "contradicted", "unavailable"])
def test_rejected_explanation_is_never_published(conversation, failure):
    ask, fake, _, _ = conversation
    if failure == "copy":
        fake.claims = [(f"다시 말하면, {FACT}", True)]
    elif failure == "contradicted":
        fake.verdicts[EXPLANATION] = ("contradicted", "원문과 다름")
    else:
        fake.status["N-03"] = 500
    review, _ = ask("갑자기요?")
    assert_guidance(review)
    assert EXPLANATION not in review["summary_text"]
    assert not review["verified_claims"]


def test_new_fact_question_still_uses_t01(conversation):
    ask, fake, _, _ = conversation
    ask("갑자기요?")
    fake.claims = [(NEIGHBOR, True)]
    question = "1쪽에서 담당자는 무엇을 준비하나요?"
    review, calls = ask(question, {"route": "T-01", "followup_kind": "confusion"})
    assert review["route"] == "T-01"
    draft = next(call for call in calls if call["kind"] == "N-04")
    assert json.loads(draft["body"]["messages"][-1]["content"])["question"] == question
    assert review["verified_claims"][0]["claim_text"] == NEIGHBOR


@pytest.mark.parametrize("kind", ["confusion", "complaint"])
def test_document_question_overrides_clarification_followup(conversation, kind):
    ask, fake, _, _ = conversation
    fake.claims = [(OTHER_PAGE, True)]
    review, calls = ask(DOCUMENT_QUESTION, {"route": "needs_clarification", "followup_kind": kind})
    assert review["route"] == "T-01"
    draft = next(call for call in calls if call["kind"] == "N-04")
    assert json.loads(draft["body"]["messages"][-1]["content"])["question"] == DOCUMENT_QUESTION
    assert review["verified_claims"][0]["claim_text"] == OTHER_PAGE
    assert {citation["page"] for citation in review["answer"]["citations"]} == {2}


@pytest.mark.parametrize("kind", ["confusion", "complaint"])
def test_document_question_rejects_reaction_on_every_n10_route(kind):
    for route in router.ROUTES:
        decision = router.interpret({"route": route, "followup_kind": kind}, DOCUMENT_QUESTION, 1,
                                    has_previous=True, decision_support=True)
        assert decision.followup_kind == "none", route


@pytest.mark.parametrize(("question", "route", "kind", "expected_tool"), [
    ("문서의 마감일은?", "needs_clarification", "confusion", "T-01"),
    ("문서의 지원 대상은 누구야", "needs_clarification", "confusion", "T-01"),
    ("문서의 마감일은", "needs_clarification", "complaint", "T-01"),
    ("문서에 마감일이 있을까", "needs_clarification", "confusion", "T-01"),
    ("자료의 담당자는 누구인가요", "needs_clarification", "complaint", "T-01"),
    ("보고서의 GDP는?", "needs_clarification", "confusion", "T-01"),
    ("문서의 申請期限은", "needs_clarification", "confusion", "T-01"),
    ("문서의 금액은 EUR인가요", "needs_clarification", "complaint", "T-01"),
    ("문서의 금액은 유로화가 아닌가요", "needs_clarification", "confusion", "T-01"),
    ("문서의 지원 대상이 아닌 사람은 누구야", "needs_clarification", "complaint", "T-01"),
    ("문서의 마감일은?", "general_chat", "complaint", "T-01"),
    ("갑자기요?", "needs_clarification", "confusion", None),
    ("???", "needs_clarification", "confusion", None),
    ("무슨 말이야?", "needs_clarification", "confusion", None),
    ("이해가 안 돼", "needs_clarification", "confusion", None),
    ("문서의 내용이 이해가 안 돼", "needs_clarification", "confusion", None),
    ("문서가 이상한데?", "needs_clarification", "complaint", None),
    ("문서의 이 부분이 이해가 안 돼요?", "needs_clarification", "confusion", None),
    ("문서의 이 부분이 이해가 안 돼요", "needs_clarification", "confusion", None),
    ("자료의 신청 조건을 이해하지 못했어요?", "needs_clarification", "confusion", None),
    ("보고서의 지원 기준을 이해할 수 없어요?", "needs_clarification", "complaint", None),
    ("문서 1쪽의 조건이 이해되지 않아요?", "needs_clarification", "confusion", None),
    ("문서의 마감일을 잘 모르겠어요?", "needs_clarification", "confusion", None),
    ("문서의 판단 기준이 헷갈려요?", "needs_clarification", "confusion", None),
    ("문서의 마감일은 언제야? 이해가 안 돼.", "needs_clarification", "confusion", None),
    ("문서의 이 부분은 뭐예요?", "needs_clarification", "confusion", None),
    ("보고서의 그 대목은 무슨 뜻인가요?", "general_chat", "confusion", None),
    ("문서의 마감일은 그거 맞아?", "needs_clarification", "complaint", None),
    ("방금 설명한 문서의 마감일은 언제예요?", "needs_clarification", "confusion", None),
    ("엥?!", "needs_clarification", "confusion", None),
    ("...?!", "needs_clarification", "confusion", None),
    ("이 문서의 지원 대상은 누구야?", "needs_clarification", "confusion", "T-01"),
    ("문서의 대상이 왜 안 되나요?", "needs_clarification", "confusion", "T-01"),
    ("문서에 이해하기 쉬운 예시가 없나요?", "needs_clarification", "confusion", "T-01"),
    ("문서의 이 부분이 이해가 안 돼요?", "T-01", "confusion", "T-01"),
    ("문서의 지원 대상은 누구야?", "T-01", "confusion", "T-01"),
    ("신청자가 지원 기준을 충족하나요?", "T-02", "complaint", "T-02"),
    ("작년보다 올해 매출이 얼마나 늘었어?", "T-03", "complaint", "T-03"),
    ("작년보다 올해 매출이 얼마나 늘었어?", "T-03", "confusion", "T-03"),
    ("문서 1쪽에서 주장을 뽑아 줘", "T-04", "confusion", "T-04"),
    ("문서 전체를 요약해 줘", "T-05", "complaint", "T-05"),
])
def test_reaction_routing(conversation, question, route, kind, expected_tool):
    ask, _, state, _ = conversation
    workspace = state.rag.workspace
    # A re-explanation can inherit the previous T-01 label. Check the actual engine submission.
    with patch.object(workspace, "submit_task", wraps=workspace.submit_task) as submit:
        review, calls = ask(question, {"route": route, "followup_kind": kind})
    assert calls[0]["kind"] == "N-10"
    if expected_tool is None:
        submit.assert_not_called()
        assert [call["kind"] for call in calls] == ["N-10", "N-04", "N-03"]
        assert {citation["page"] for citation in review["answer"]["citations"]} == {1}
        assert EXPLANATION in review["summary_text"]
    else:
        submit.assert_called_once()
        assert submit.call_args.args[:2] == (expected_tool, question)
        assert review["route"] == expected_tool
