"""N-10 의미 기반 요약 형식과 직전 T-05의 단계별 축약을 합성 PDF로 확인한다."""

import httpx
import pytest
from fastapi.testclient import TestClient

from ollama_fake import BASE, FakeOllama, make_pdf, wait_job
from reportanchor import followup, router
from reportanchor.app import create_app
from reportanchor.config import Settings


OVERVIEW = "지금 문서 무슨 문서 나와있는거야?"
SIMPLIFY = "이렇게 보니까 너무 어려운데 각 문서 어떤 문서인지 개요만 알려줄 수 있을까?"
SHORTER = "더 간단하게 볼 수 없어?"
SHORT = {"form": "sentences", "length": "short"}
SUMMARY = {"route": "T-05", "followup_kind": "none", "output_format": SHORT}
REVISION = {"route": "needs_clarification", "followup_kind": "format_change", "output_format": SHORT}
GUARD_QUESTIONS = (
    "청소년 문서에서 %p 감소라는데 그게 무슨 뜻이에요? 쉽게 설명해 주세요.",
    "아닌데 식약처 의료기기 등급 얘기하는건데 다 C등급 맞지?",
)


@pytest.fixture
def conversation(tmp_path, request):
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "no-dist",
                        autodetect_model=False, local_model=getattr(request, "param", "followup-test-model"))
    fake = FakeOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        ids = []
        for name, subject in (("H1", "의료기기"), ("H4", "관광객"), ("H5", "청소년")):
            pages = (f"{subject} 조사 목적을 설명한다.", f"{subject} 조사 방법을 소개한다.",
                     f"{subject} 조사 결과를 정리한다.")
            upload = client.post("/api/documents/upload",
                                 files={"file": (f"{name}_report.pdf", make_pdf(pages), "application/pdf")})
            assert upload.status_code == 202, upload.text
            ids.append(wait_job(client, upload.json()["job_id"])["result"]["document_id"])
        session = client.post("/api/sessions", json={"document_ids": ids})
        assert session.status_code == 201, session.text
        body = {"session_id": session.json()["session_id"], "document_ids": ids}

        def ask(question, n10):
            fake.n10 = n10
            start = len(fake.calls)
            response = client.post("/api/queries", json={**body, "question": question})
            assert response.status_code == 202, response.text
            job = wait_job(client, response.json()["job_id"])
            assert job["status"] == "completed", job
            body["previous_turn_job_id"] = job["job_id"]
            return job["result"], fake.kinds(start)

        yield ask


def sentence_counts(review):
    assert review["route"] == "T-05"
    return [len(block["sentences"]) for block in review["answer"]["blocks"]]


def test_four_turn_overview_uses_short_then_one_sentence_per_document(conversation):
    greeting, _ = conversation("안녕?", {"route": "general_chat", "chat_reply": "안녕하세요."})
    assert greeting["route"] == "general_chat"
    overview, calls = conversation(OVERVIEW, SUMMARY)
    assert "T-05-map" in calls
    assert sentence_counts(overview) == [2, 2, 2]
    assert all(not block["sections"] for block in overview["answer"]["blocks"])
    shorter, calls = conversation(SIMPLIFY, REVISION)
    assert "N-10" in calls and "T-05-map" not in calls
    assert sentence_counts(shorter) == [1, 1, 1]
    assert shorter["answer"] != overview["answer"]
    assert not shorter["scope_notice"]
    floor, _ = conversation(SHORTER, REVISION)
    assert sentence_counts(floor) == [1, 1, 1]
    assert "문서당 한 문장" in floor["scope_notice"] and "문서 이름" in floor["scope_notice"]


def test_single_document_steps_down_and_notice_does_not_persist(conversation):
    first, _ = conversation("H1 문서 전체를 3줄로 요약해줘", {"route": "T-05"})
    assert sentence_counts(first) == [3]
    for count in (2, 1):
        review, _ = conversation(SHORTER, REVISION)
        assert sentence_counts(review) == [count]
        assert review["scope_notice"] == first["scope_notice"]
    floor, _ = conversation(SHORTER, REVISION)
    assert sentence_counts(floor) == [1] and "이미 한 문장" in floor["scope_notice"]
    expanded, _ = conversation("3줄로 보여줘", REVISION)
    assert sentence_counts(expanded) == [3]
    assert expanded["scope_notice"] == first["scope_notice"]


def test_explicit_count_overrides_model_and_is_shared_across_documents(conversation):
    model_format = {"form": "bullets", "length": "short", "max_sentences": 6}
    first, _ = conversation("문서 전체를 3줄로 요약해줘", {**SUMMARY, "output_format": model_format})
    assert sentence_counts(first) == [1, 1, 1]
    assert all(block["form"] == "bullets" for block in first["answer"]["blocks"])
    revised, _ = conversation(SIMPLIFY, {**REVISION, "output_format": model_format})
    assert sentence_counts(revised) == [2, 2, 2]
    assert not revised["scope_notice"]


def test_by_page_stays_by_page_until_a_count_is_requested(conversation):
    first, _ = conversation("H1 문서 각 페이지 내용", SUMMARY)
    revised, _ = conversation(SHORTER, REVISION)
    for review in (first, revised):
        block, = review["answer"]["blocks"]
        assert block["view"] == "by_page" and len(block["pages"]) == 3
    overview, _ = conversation("2줄로", REVISION)
    assert sentence_counts(overview) == [2]
    assert overview["answer"]["blocks"][0]["view"] == "overview"


@pytest.mark.parametrize("conversation", [None], indirect=True)
def test_short_excerpts_without_a_model_are_limited_per_document(conversation):
    overview, calls = conversation("문서 전체를 짧게 요약해줘", None)
    assert calls == [] and overview["route"] == "T-05"
    assert [sum(len(section["passages"]) for section in block["sections"])
            for block in overview["answer"]["blocks"]] == [2, 2, 2]


def test_model_format_without_regex_cue_and_first_turn_summary():
    assert 40 < len(SIMPLIFY) <= 120 and followup.output_format(SIMPLIFY) is None
    decision = router.interpret(REVISION, SIMPLIFY, 3, has_previous=True)
    assert decision.followup_kind == "format_change" and decision.output_format == SHORT
    first = router.interpret(SUMMARY, OVERVIEW, 3)
    assert first.followup_kind == "none" and first.output_format == SHORT
    assert followup.accept_model_followup("format_change", SIMPLIFY, has_previous=True,
                                          model_output_format={"max_sentences": True}) == "none"
    assert followup.accept_model_followup("format_change", SIMPLIFY + " 짧게", has_previous=True) == "format_change"


def test_only_explicit_format_fields_override_model_values():
    model = {"form": "bullets", "length": "detailed", "max_sentences": 4}
    assert followup.merge_output_format("표로", model) == {**model, "form": "table"}
    assert followup.merge_output_format("짧게", model) == {**model, "length": "short"}
    assert followup.merge_output_format("3줄로", model) == {**model, "max_sentences": 3}
    decision = router.interpret({**SUMMARY, "output_format": model}, "각 페이지 내용", 3)
    assert decision.summary_view == "overview"
    assert not followup.new_inquiry_signal("H1에서 3줄로 보여줘")
    table = router.interpret(REVISION, "이렇게 보니까 너무 어려운데 표로 알려줄 수 있을까?", 3, has_previous=True)
    assert table.followup_kind == "format_change" and table.output_format == {**SHORT, "form": "table"}
    counted = router.interpret({**REVISION, "output_format": {**SHORT, "max_sentences": 3}},
                               "Could you simplify that to 3 sentences?", 3, has_previous=True)
    assert counted.followup_kind == "format_change" and counted.output_format["max_sentences"] == 3


@pytest.mark.parametrize("kind", ["format_change", "confusion", "complaint"])
@pytest.mark.parametrize("question", [
    "참여 기업 40개에 해당하는 지역은 어디야? 3줄로 정리해 줘.",
    "2025년 조사 결과 알려줘", "42% 무슨 뜻?", "2쪽의 조사 방법을 설명해 주세요.", "‘조사 대상’은 누구야?",
    "검증: 모집이 끝났다.", "H4에서 조사 대상은 누구야?", *GUARD_QUESTIONS,
])
def test_model_cannot_swallow_new_inquiries(question, kind):
    response = {"route": "T-01", "followup_kind": kind, "output_format": SHORT}
    decision = router.interpret(response, question, 3, has_previous=True)
    assert decision.followup_kind == "none" and decision.output_format is None


@pytest.mark.parametrize("kind", ["format_change", "confusion", "scope_correction"])
def test_factual_questions_run_new_search_despite_model_kind(conversation, kind):
    conversation(OVERVIEW, SUMMARY)
    for question in GUARD_QUESTIONS:
        review, calls = conversation(question, {"route": "T-01", "followup_kind": kind, "output_format": SHORT})
        assert "N-10" in calls and "N-04" in calls
        assert review["route"] == "T-01"
