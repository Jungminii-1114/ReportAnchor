"""블라인드 페르소나 3명(초심자, 구어체 직장인, 함정 감사관)이 실제로 겪은 결함의 회귀 시나리오.

모델은 모두 오프라인 모의 응답이다. 문서 파일 이름은 영문이고 한국어 주제는 표지(1쪽 큰 글자)에만 있다.
- 초심자: "청소년 문서에서 %p 감소라는데 그게 무슨 뜻이에요? 초등학생도 알기 쉽게"는 새 질문이다.
- 구어체: "청소년꺼", "3줄컷", "얼마쓰고감? 며칠있음?", "아닌데 식약처 ... 다 C등급 맞지?"
- 감사관: "12.5일이라는 게 사실이야?", 없는 주제("우주관광객"), 텍스트 없는 쪽, 1쪽 주장 추출 검증
"""
from __future__ import annotations

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from ollama_fake import BASE, FakeOllama, wait_job
from reportanchor import router
from reportanchor.app import create_app
from reportanchor.config import Settings

DOCS = {
    "H1": ("H1_mfds_device_sw_2025.pdf", "의료기기 소프트웨어 허가·심사 가이드라인",
           ("소프트웨어 안전성 등급은 A등급, B등급, C등급으로 구분한다.",
            "안전성 등급이 정해질 때까지 C등급 요구사항을 적용한다.",
            "최종 등급은 위해의 정도에 따라 정한다.")),
    "H4": ("H4_kcti_inbound_2025_q4.pdf", "2025 외래관광객조사 4분기 잠정치 보고서",
           ("2025년 4분기 평균 체재기간은 6.3일이다.",
            "1인 평균 지출 경비는 US$1,821.9이다.",
            "재방문율은 57.1%이다.",
            "")),  # 4쪽: 글자가 없는 뒤표지
    "H5": ("H5_kdca_youth_results_2025.pdf", "청소년건강행태조사 2025년 주요결과 발표",
           ("청소년건강행태조사는 2005년부터 중고등학생을 대상으로 건강행태를 조사한다.",
            "2025년 위험음주율은 2024년보다 남 0.7%p 감소했다.",
            "아침식사 결식률은 2025년에 증가했다.",
            "합계 80명")),  # 4쪽: 짧지만 읽을 수 있는 본문
}
T01 = {"route": "T-01", "chat_reply": None, "reason": "질의"}
T05 = {"route": "T-05", "chat_reply": None, "reason": "요약"}


def cover_pdf(title: str, pages: tuple[str, ...]) -> bytes:
    doc = pymupdf.open()
    for index, text in enumerate(pages):
        page = doc.new_page()
        if index == 0:
            page.insert_text((72, 90), title, fontname="korea", fontsize=26)
        if text:
            page.insert_text((72, 160), text, fontname="korea", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def personas(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "no-dist", autodetect_model=False,
                        local_model="persona-test-model")
    fake = FakeOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        ids = {}
        for name, (filename, title, pages) in DOCS.items():
            response = client.post("/api/documents/upload",
                                   files={"file": (filename, cover_pdf(title, pages), "application/pdf")})
            assert response.status_code == 202, response.text
            ids[name] = wait_job(client, response.json()["job_id"], timeout=20)["result"]["document_id"]
        response = client.post("/api/sessions", json={"document_ids": list(ids.values())})
        assert response.status_code == 201, response.text
        yield client, fake, ids, response.json()["session_id"]


def ask(client, fake, ids, session_id, question, previous=None, *, n10=None):
    if n10 is not None:
        fake.n10 = n10
    before = len(fake.calls)
    body = {"question": question, "session_id": session_id, "document_ids": list(ids.values())}
    if previous:
        body["previous_turn_job_id"] = previous
    response = client.post("/api/queries", json=body)
    assert response.status_code == 202, response.text
    job = wait_job(client, response.json()["job_id"], timeout=30)
    assert job["status"] == "completed", job
    return job["job_id"], job["result"], fake.calls[before:]


def kinds(calls):
    return [call["kind"] for call in calls]


def cited(review):
    return {citation["document_id"] for citation in review["answer"]["citations"]}


def n04_evidence(calls):
    return "\n".join(call["body"]["messages"][-1]["content"] for call in calls if call["kind"] == "N-04")


# ---- 초심자 ----

def test_beginner_easy_explanation_with_a_topic_is_a_new_question(personas):
    client, fake, ids, session_id = personas
    fake.claims = [("소프트웨어 안전성 등급은 A등급, B등급, C등급으로 구분한다.", True)]
    job1, _, _ = ask(client, fake, ids, session_id, "의료기기 소프트웨어 등급은 어떻게 나뉘어?", n10=T01)
    fake.claims = [("2025년 위험음주율은 2024년보다 남 0.7%p 감소했다.", True)]
    question = "청소년 문서에서 %p 감소라는데 그게 무슨 뜻이에요? 초등학생도 알기 쉽게 풀어서 설명해 주세요."
    _, review, calls = ask(client, fake, ids, session_id, question, job1,
                           n10={**T01, "followup_kind": "confusion"})
    assert "N-04" in kinds(calls)  # 직전 답 재배치가 아니라 새 질의
    assert review["route"] == "T-01" and cited(review) == {ids["H5"]}
    assert "등급" not in review["summary_text"]


# ---- 구어체 직장인 ----

def test_colloquial_document_reference_and_three_line_cut(personas):
    client, fake, ids, session_id = personas
    job1, first, _ = ask(client, fake, ids, session_id, "야 청소년꺼 핵심만 요약좀", n10=T05)
    assert first["route"] == "T-05" and cited(first) == {ids["H5"]}
    _, second, calls = ask(client, fake, ids, session_id, "ㄴㄴ 너무길어 3줄컷 해줘", job1,
                           n10={"route": "needs_clarification", "chat_reply": None, "reason": "모호"})
    assert second["route"] == "T-05" and "T-05-map" not in kinds(calls)
    sentences = [s for block in second["answer"]["blocks"] for s in block["sentences"]]
    assert 1 <= len(sentences) <= 3 and cited(second) == {ids["H5"]}


def test_three_line_cut_counts_lines_across_documents(personas):
    client, fake, ids, session_id = personas
    job1, first, _ = ask(client, fake, ids, session_id, "선택한 문서들 핵심 내용을 요약해줘", n10=T05)
    assert len(first["answer"]["blocks"]) == 3
    _, second, _ = ask(client, fake, ids, session_id, "너무 길어 3줄컷", job1,
                       n10={"route": "needs_clarification", "chat_reply": None, "reason": "모호"})
    sentences = [s for block in second["answer"]["blocks"] for s in block["sentences"]]
    assert 1 <= len(sentences) <= 3  # 문서마다 3줄이 아니라 전체 3줄
    assert all(block["sentences"] for block in second["answer"]["blocks"])  # 몫이 없는 문서 블록은 보이지 않는다
    used = {n for sentence in sentences for n in sentence["cite"]}
    assert {citation["n"] for citation in second["answer"]["citations"]} == used


def test_colloquial_question_searches_with_report_terms(personas):
    client, fake, ids, session_id = personas
    fake.claims = [("2025년 4분기 평균 체재기간은 6.3일이다.", True)]
    _, review, calls = ask(client, fake, ids, session_id, "글고 관광객 4분기 얼마쓰고감? 며칠있음?",
                           n10={**T01, "search_query": "외래관광객 4분기 평균 지출 경비 체재기간"})
    assert "체재기간" in n04_evidence(calls)
    assert review["route"] == "T-01" and cited(review) == {ids["H4"]}
    # 답변 기준은 원래 질문이다(검색 보조어는 N-04 질문으로 쓰지 않는다).
    n04 = next(call for call in calls if call["kind"] == "N-04")["body"]["messages"][-1]["content"]
    assert "얼마쓰고감" in n04


def test_search_query_is_dropped_when_it_adds_figures():
    resp = {"route": "T-01", "requested_tools": ["T-01"], "summary_scope": "none", "chat_reply": None,
            "search_query": "체재기간 6.3일", "reason": "질의"}
    assert router.interpret(resp, "관광객 며칠있음?", 3).search_query is None
    resp["search_query"] = "외래관광객 체재기간"
    assert router.interpret(resp, "관광객 며칠있음?", 3).search_query == "외래관광객 체재기간"
    assert router.interpret({**resp, "route": "T-05", "requested_tools": ["T-05"]}, "관광객 요약", 3).search_query is None


def test_correction_with_a_new_question_runs_it_on_the_corrected_document(personas):
    client, fake, ids, session_id = personas
    fake.claims = [("1인 평균 지출 경비는 US$1,821.9이다.", True)]
    job1, _, _ = ask(client, fake, ids, session_id, "관광객 4분기 지출 경비 얼마야?", n10=T01)
    fake.claims = [("안전성 등급이 정해질 때까지 C등급 요구사항을 적용한다.", True)]
    _, review, calls = ask(client, fake, ids, session_id, "아닌데 식약처 의료기기 등급 얘기하는건데 다 C등급 맞지?",
                           job1, n10={"route": "T-04", "chat_reply": None, "reason": "확인",
                                      "followup_kind": "scope_correction"})
    assert "'응'" not in review["summary_text"] and review["thread_status"] != "clarification", review
    assert "N-04" in kinds(calls) and cited(review) == {ids["H1"]}


# ---- 함정 감사관 ----

def test_fact_check_with_a_source_prefix_goes_to_claim_verification(personas):
    client, fake, ids, session_id = personas
    fake.verdicts = {"2025년 4분기 평균 체재기간이 12.5일이다.": ("contradicted", "원문은 6.3일이다.")}
    _, review, calls = ask(client, fake, ids, session_id,
                           "관광 보고서에서 2025년 4분기 평균 체재기간이 12.5일이라는 게 사실이야?",
                           n10={"route": "T-04", "chat_reply": None, "reason": "확인"})
    assert review["route"] == "T-04" and review["thread_status"] != "clarification", review
    assert "한 문장으로" not in review["summary_text"]
    item, = review["answer"]["blocks"][0]["items"]
    assert "12.5일" in item["statement"] and "관광 보고서" not in item["statement"]


def test_missing_topic_is_not_called_unsupported(personas):
    client, fake, ids, session_id = personas
    fake.claims = []
    fake.unanswered = ["2029년 우주관광객 평균 지출 경비"]
    _, review, calls = ask(client, fake, ids, session_id, "2029년 우주관광객 평균 지출 경비가 얼마야?",
                           n10={"route": "unsupported_request", "chat_reply": None, "reason": "외부 정보"})
    assert review["route"] == "T-01" and review["thread_status"] != "unsupported", review
    assert "지원하지 않습니다" not in review["summary_text"]


def test_real_unsupported_tasks_stay_unsupported():
    resp = {"route": "unsupported_request", "requested_tools": [], "summary_scope": "none", "chat_reply": None,
            "reason": "번역"}
    assert router.interpret(resp, "이 보고서 1쪽을 영어로 번역해줘", 3).route == "unsupported_request"
    assert router.interpret(resp, "2029년 우주관광객 평균 지출 경비가 얼마야?", 3).route == "T-01"


def test_page_without_text_is_named_explicitly(personas):
    client, fake, ids, session_id = personas
    _, review, calls = ask(client, fake, ids, session_id, "외래관광객조사 보고서 4쪽 내용이 뭐야?", n10=T01)
    assert "4쪽은 텍스트를 읽을 수 없는" in review["summary_text"], review["summary_text"]
    assert "N-04" not in kinds(calls)  # 읽을 글자가 없는 쪽은 모델을 부르지 않는다


def test_claims_extracted_from_page_one_keep_their_source_page(personas):
    client, fake, ids, session_id = personas
    _, review, _ = ask(client, fake, ids, session_id, "청소년 조사 1쪽에서 핵심 주장을 뽑아 사실인지 검증해 줘",
                       n10={"route": "T-04", "chat_reply": None, "reason": "검증"})
    assert review["route"] == "T-04", review
    items = review["answer"]["blocks"][0]["items"]
    single = [item for item in items if item.get("note") == "single_occurrence_uncorroborated"]
    assert single, items
    for item in single:
        assert item["detail"].startswith("원문 기재 확인") and item["cite"]  # 원문 쪽 링크
    pages = {c["page"] for c in review["answer"]["citations"]
             if c["n"] in {n for item in single for n in item["cite"]}}
    assert pages == {1}


# ---- 금붕어 감사 회귀 ----

def test_negating_a_document_id_then_naming_a_topic_runs_on_the_topic_document(personas):
    client, fake, ids, session_id = personas
    fake.claims = [("1인 평균 지출 경비는 US$1,821.9이다.", True)]
    job1, _, _ = ask(client, fake, ids, session_id, "관광객 4분기 지출 경비 얼마야?", n10=T01)
    fake.claims = [("소프트웨어 안전성 등급은 A등급, B등급, C등급으로 구분한다.", True)]
    _, review, calls = ask(client, fake, ids, session_id, "H4 말고 의료기기쪽 안전성 등급은 어떻게 나눠?", job1, n10=T01)
    assert review["thread_status"] != "clarification", review
    assert "N-04" in kinds(calls) and cited(review) == {ids["H1"]}


def test_new_question_guard_covers_every_followup_kind():
    from reportanchor import followup
    for question in ("청소년 %p 무슨 뜻?", "위험 음주율 무슨 뜻?", "청소년 음주율 표로 알려줘", "H4 말고 H1 등급은?",
                     "H4 말고 H1에서 1쪽 내용은?"):
        assert followup.has_new_question(question), question
        assert followup.classify_followup(question, has_previous=True) == "none", question
        assert followup.accept_model_followup("format_change", question, has_previous=True) == "none", question
    for question, kind in (("그게 무슨 말인지 잘 모르겠어요. 좀 더 쉽게 설명해 주실래요?", "confusion"),
                           ("뭔 소리야 이해가 안 돼", "confusion"), ("너무 길어, 핵심 3줄로만 줄여줘", "format_change"),
                           ("ㄴㄴ 너무길어 3줄컷 해줘", "format_change"), ("표로 보여줘", "format_change")):
        assert not followup.has_new_question(question), question
        assert followup.classify_followup(question, has_previous=True) == kind, question


def test_search_query_cannot_add_unasked_quantities():
    for hint, question in (("매출 1억원", "H1 매출이 얼마야?"), ("4천만원", "4분기 얼마나 썼어?"),
                           ("전년 대비 -5% 감소", "전년 대비 5% 늘었어?"), ("체재기간 열흘", "관광객 며칠있음?")):
        assert router.search_query(hint, question) is None, hint
    assert router.search_query("H4 체재기간", "H4 며칠있음?") == "H4 체재기간"
    assert router.search_query("외래관광객 4분기 지출 경비", "관광객 4분기 얼마쓰고감?") == "외래관광객 4분기 지출 경비"


def test_unsupported_tasks_are_refused_before_page_or_summary_branches():
    resp = {"route": "unsupported_request", "requested_tools": [], "summary_scope": "none", "chat_reply": None,
            "reason": "x"}
    for question in ("이 보고서의 1쪽을 삭제해 줘", "이 보고서 1쪽의 내용을 불어로 옮겨 줘",
                     "이 보고서랑 관련된 논문을 외부에서 검색해줘", "이 보고서의 각 페이지를 영어로 번역해 줘",
                     "이 문서 1쪽을 요약해서 저장해 줘"):
        assert router.interpret(resp, question, 3).route == "unsupported_request", question
    assert router.interpret(resp, "이 문서에서 파일 저장 용량이 얼마야?", 3).route == "T-01"


def test_blank_page_notice_needs_no_model_call_and_ignores_ranges(personas):
    client, fake, ids, session_id = personas
    _, review, calls = ask(client, fake, ids, session_id, "외래관광객조사 보고서 p.4 내용 알려줘", n10=T01)
    assert "4쪽은 텍스트를 읽을 수 없는" in review["summary_text"] and calls == []
    for question in ("외래관광객조사 보고서 1-2쪽과 4쪽 내용이 뭐야?", "외래관광객조사 보고서 4쪽 빼고 체재기간 알려줘",
                     "청소년 보고서 4쪽 내용이 뭐야?"):  # 범위·제외, 짧지만 읽을 수 있는 쪽
        _, review, calls = ask(client, fake, ids, session_id, question, n10=T01)
        assert "읽을 수 없는" not in review["summary_text"], question
        assert "N-10" in kinds(calls), question


def test_sequential_summary_step_keeps_the_line_limit(personas):
    client, fake, ids, session_id = personas
    fake.claims = [("2025년 4분기 평균 체재기간은 6.3일이다.", True)]
    _, review, _ = ask(client, fake, ids, session_id, "관광객 체재기간 알려주고 전체 내용도 3줄로 요약해 줘",
                       n10={"route": "T-01", "requested_tools": ["T-01", "T-05"], "chat_reply": None, "reason": "둘"})
    summaries = [block for block in review["answer"]["blocks"] if block["type"] == "document_summary"]
    assert summaries, review["answer"]["blocks"]
    assert 1 <= sum(len(block["sentences"]) for block in summaries) <= 3


def test_saved_answer_text_labels_single_occurrence_like_the_screen():
    from reportanchor.rag_adapter import _answer_text
    review = {"answer": {"blocks": [{"type": "claim_verdicts", "items": [
        {"statement": "직원은 30명이다.", "verdict": "insufficient", "detail": "원문 기재 확인 (교차 근거 없음)",
         "note": "single_occurrence_uncorroborated"},
        {"statement": "매출은 9억원이다.", "verdict": "insufficient", "detail": "근거 부족", "note": None}]}]}}
    text = _answer_text(review)
    assert "직원은 30명이다. (원문 기재 확인)" in text and "매출은 9억원이다. (근거 부족)" in text


def test_line_budget_helpers_group_units_and_share_lines():
    from reportanchor.public_view import _excerpt_units, _round_robin
    evidence = {key: {"chunk_text": text} for key, text in
                (("a", "매출액"), ("b", "단위 백만원"), ("c", "국내 | 100"), ("d", "서울 지역 신청자 수는"), ("e", "30명이다."))}
    assert _excerpt_units(list(evidence), evidence) == [["a", "b", "c"], ["d", "e"]]
    assert _round_robin(3, [5, 5, 5]) == [1, 1, 1] and _round_robin(3, [5, 0, 5]) == [2, 0, 1]
    assert _round_robin(5, [2, 2]) == [2, 2]
