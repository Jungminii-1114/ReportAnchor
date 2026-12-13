"""실사용에서 보고된 결함 5건의 재현 시나리오(H1·H4·H5 동시 선택). 모델은 모두 오프라인 모의 응답이다.

1. "H5 문서에 대해 알려줘"  -> H5만 대상으로 T-05 전체 설명(일반 대화로 빠지지 않음), 범위 안내 한 줄
2. "짧게 문장형으로"        -> N-10이 형식 변경을 판정하고 같은 H5 범위·요약 캐시로 짧은 문장형으로 다시 배치
3. "H5 문서 각 페이지 내용"  -> T-05 쪽별 보기(by_page), H5 쪽만 한 행씩
4. "이 문서는 H1 이야기인데?" -> 직전 근거 문서를 밝히고 H1로 다시 할지 1회성 제안
5. "?"                      -> 같은 되묻기(CLARIFY_VAGUE)를 되풀이하지 않고 빠진 한 가지(수락 여부)만 묻는다
"""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from ollama_fake import BASE, FakeOllama, make_pdf, wait_job
from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.router import CLARIFY_VAGUE

DOCS = {
    "H1": ("H1_사업계획.pdf", ("2024년 사업 목적 지역 일자리 창출", "2024년 사업 예산 1,200백만원", "추진 일정 3단계")),
    "H4": ("H4_예산집행.pdf", ("2024년 집행액 980백만원", "집행률 81.6퍼센트", "이월 사업 2건")),
    "H5": ("H5_성과보고.pdf", ("2025년 성과 목표 참여 기업 40개", "2025년 성과 지표 고용 120명", "향후 과제 3건")),
}


class ScenarioOllama(FakeOllama):
    """N-10은 실제 결함 때 모델이 고른 경로를 그대로 흉내 낸다."""

    def __call__(self, request):
        assert request.url.host == "127.0.0.1"
        return super().__call__(request)


@pytest.fixture
def scenario(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "no-dist", autodetect_model=False,
                        local_model="scenario-test-model")
    fake = ScenarioOllama()
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        ids = {}
        for name, (filename, pages) in DOCS.items():
            response = client.post("/api/documents/upload",
                                   files={"file": (filename, make_pdf(pages), "application/pdf")})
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
        body["previous_job_id"] = previous
    response = client.post("/api/queries", json=body)
    assert response.status_code == 202, response.text
    job = wait_job(client, response.json()["job_id"], timeout=30)
    assert job["status"] == "completed", job
    return job["job_id"], job["result"], [call["kind"] for call in fake.calls[before:]], fake.calls[before:]


def cited_documents(review):
    return {citation["document_id"] for citation in review["answer"]["citations"]}


def test_five_live_defects_with_h1_h4_h5_selected(scenario):
    client, fake, ids, session_id = scenario
    h5_title = DOCS["H5"][0]

    # 1. 모델이 일반 대화로 잘못 분류해도 문서 전체 설명(T-05)을 H5만 대상으로 실행한다.
    job1, first, kinds, calls = ask(client, fake, ids, session_id, "H5 문서에 대해 알려줘",
                                    n10={"route": "general_chat", "chat_reply": "무엇을 도와드릴까요?",
                                         "reason": "대화"})
    assert first["route"] == "T-05" and first["thread_status"] in ("complete", "partial")
    assert first["scope_notice"] == "질문에 적힌 H5 문서만 대상으로 했습니다."
    assert cited_documents(first) == {ids["H5"]}
    n10_prompt = calls[0]["body"]["messages"][1]["content"]
    assert kinds[0] == "N-10" and h5_title in n10_prompt
    assert DOCS["H1"][0] not in n10_prompt and DOCS["H4"][0] not in n10_prompt  # N-10에도 좁힌 범위만 보낸다
    block, = first["answer"]["blocks"]
    assert block["type"] == "document_summary" and block["view"] == "overview" and block["sentences"]
    assert block["mode"] == "generated" and block["excerpts"]  # 검증 통과 문장 본문 + 접힌 원문 발췌
    assert "T-05-map" in kinds and "T-05-reduce" in kinds and "N-03" in kinds

    # 2. N-10이 형식 변경을 판정한다. 절 요약·문서 요약은 캐시에서 다시 쓴다.
    job2, second, kinds, _ = ask(client, fake, ids, session_id, "짧게 문장형으로", job1,
                                 n10={"route": "needs_clarification", "followup_kind": "format_change",
                                      "output_format": {"form": "sentences", "length": "short"}})
    assert second["route"] == "T-05" and second["thread_status"] in ("complete", "partial")
    assert kinds == ["N-10"]
    block, = second["answer"]["blocks"]
    assert block["form"] == "sentences" and 1 <= len(block["sentences"]) <= 2
    assert cited_documents(second) == {ids["H5"]}
    assert second["scope_notice"] == first["scope_notice"]

    # 3. "각 페이지 내용"은 쪽 번호 한정(T-01)이 아니라 T-05 쪽별 보기다.
    job3, third, kinds, _ = ask(client, fake, ids, session_id, "H5 문서 각 페이지 내용", job2, n10=dict(
        {"route": "T-01", "chat_reply": None, "reason": "부분 질의"}))
    assert third["route"] == "T-05" and third["scope_notice"] == "질문에 적힌 H5 문서만 대상으로 했습니다."
    block, = third["answer"]["blocks"]
    assert block["view"] == "by_page" and [row["page"] for row in block["pages"]] == [1, 2, 3]
    assert all(row["segments"] for row in block["pages"])
    assert cited_documents(third) == {ids["H5"]}

    # 4. 범위 정정: 직전 근거 문서를 밝히고 H1로 같은 작업을 다시 할지 한 번만 제안한다(도구 실행 없음).
    job4, fourth, kinds, _ = ask(client, fake, ids, session_id, "이 문서는 H1 이야기인데?", job3,
                                 n10={"route": "needs_clarification", "followup_kind": "scope_correction"})
    assert fourth["thread_status"] == "clarification" and fourth["route"] == "needs_clarification"
    assert h5_title in fourth["summary_text"] and DOCS["H1"][0] in fourth["summary_text"]
    assert "각 쪽 내용 보기" in fourth["summary_text"] and "'응'" in fourth["summary_text"]
    assert kinds == ["N-10"] and fourth["scope_notice"] is None

    # 5. "?"는 같은 되묻기 문구를 반복하지 않고, 제안 수락 여부만 다시 묻는다.
    job5, fifth, kinds, _ = ask(client, fake, ids, session_id, "?", job4,
                                n10={"route": "needs_clarification", "followup_kind": "confusion"})
    assert fifth["thread_status"] == "clarification"
    assert fifth["summary_text"] not in (CLARIFY_VAGUE, fourth["summary_text"])
    assert DOCS["H1"][0] in fifth["summary_text"] and "'응'" in fifth["summary_text"]
    assert kinds == ["N-10"]

    # 제안은 1회성이다: 수락하면 H1만 대상으로 쪽별 보기를 실행한다.
    job6, sixth, kinds, _ = ask(client, fake, ids, session_id, "응", job5)
    assert sixth["route"] == "T-05" and "N-10" not in kinds
    block, = sixth["answer"]["blocks"]
    assert block["view"] == "by_page" and cited_documents(sixth) == {ids["H1"]}

    # 일상 대화는 막지 않는다.
    _, thanks, kinds, _ = ask(client, fake, ids, session_id, "고마워", job6,
                              n10={"route": "general_chat", "chat_reply": "천만에요.", "reason": "감사"})
    assert thanks["route"] == "general_chat" and thanks["summary_text"].startswith("천만에요.")
    assert thanks["scope_notice"] is None


def test_pending_intent_never_runs_on_a_document_that_is_no_longer_selected(scenario):
    client, fake, ids, session_id = scenario
    job1, _, _, _ = ask(client, fake, ids, session_id, "H5 문서 각 페이지 내용",
                        n10={"route": "T-01", "chat_reply": None, "reason": "부분 질의"})
    job2, offer, _, _ = ask(client, fake, ids, session_id, "이 문서는 H1 이야기인데?", job1,
                             n10={"route": "needs_clarification", "followup_kind": "scope_correction"})
    assert offer["thread_status"] == "clarification" and "'응'" in offer["summary_text"]
    without_h1 = {key: ids[key] for key in ("H4", "H5")}
    _, accepted, kinds, _ = ask(client, fake, without_h1, session_id, "응", job2)
    assert accepted["thread_status"] == "clarification" and kinds == []
    assert ids["H1"] not in cited_documents(accepted)


def test_clarification_is_not_repeated_after_a_vague_turn(scenario):
    client, fake, ids, session_id = scenario
    vague = {"route": "needs_clarification", "chat_reply": None, "reason": "모호"}
    job1, first, _, _ = ask(client, fake, ids, session_id, "그거 어떻게 됐어", n10=vague)
    assert first["summary_text"] == CLARIFY_VAGUE
    _, second, _, _ = ask(client, fake, ids, session_id, "그거 말이야 그거", job1, n10=vague)
    assert second["thread_status"] == "clarification" and second["summary_text"] != CLARIFY_VAGUE
    assert DOCS["H1"][0].removesuffix(".pdf") in second["summary_text"]  # 선택 문서 이름으로 질문 예를 준다


def test_unselected_document_mention_asks_instead_of_answering_from_others(scenario):
    client, fake, ids, session_id = scenario
    selected = {key: ids[key] for key in ("H1", "H4")}
    _, review, kinds, _ = ask(client, fake, selected, session_id, "H5 문서에 대해 알려줘")
    assert review["thread_status"] == "clarification" and DOCS["H5"][0] in review["summary_text"]
    assert kinds == []
    assert json.dumps(review, ensure_ascii=False).count("선택되어 있지 않습니다") == 2  # summary + answer


def test_followup_guards_from_the_goldfish_audit(scenario):
    client, fake, ids, session_id = scenario
    by_page = {"route": "T-01", "chat_reply": None, "reason": "부분 질의"}
    job1, _, _, _ = ask(client, fake, ids, session_id, "H5 문서 각 페이지 내용", n10=by_page)

    # 부정한 이름(H5)은 정정 대상에서 빠지고 H1만 제안한다.
    job2, offer, kinds, _ = ask(client, fake, ids, session_id, "H5가 아니라 H1", job1)
    assert offer["thread_status"] == "clarification" and kinds == []
    assert f"{DOCS['H1'][0]} 문서로 같은 작업" in offer["summary_text"]
    assert f"{DOCS['H5'][0]} 문서로 같은 작업" not in offer["summary_text"]

    # 연속 "?"는 직전과 다른 문구로 수락 여부만 묻는다.
    job3, first_q, _, _ = ask(client, fake, ids, session_id, "?", job2,
                               n10={"route": "needs_clarification", "followup_kind": "confusion"})
    job4, second_q, _, _ = ask(client, fake, ids, session_id, "?", job3)
    assert first_q["summary_text"] != second_q["summary_text"]
    assert all(DOCS["H1"][0] in review["summary_text"] for review in (first_q, second_q))

    # 새 질문("예산은?")은 수락이 아니다.
    fake.n10 = {"route": "needs_clarification", "chat_reply": None, "reason": "모호"}
    _, not_accept, kinds, _ = ask(client, fake, ids, session_id, "예산은?", job4)
    assert "N-10" in kinds and not any(kind.startswith("T-05") for kind in kinds)

    # 같은 제안 잡으로 "응"을 두 번 보내도 한 번만 실행한다.
    _, accepted, kinds, _ = ask(client, fake, ids, session_id, "응", job4)
    assert accepted["route"] == "T-05" and cited_documents(accepted) == {ids["H1"]}
    _, again, kinds, _ = ask(client, fake, ids, session_id, "응", job4)
    assert again["thread_status"] == "clarification" and kinds == []


def test_value_correction_is_not_a_scope_correction(scenario):
    client, fake, ids, session_id = scenario
    job1, _, _, _ = ask(client, fake, ids, session_id, "H5 문서 각 페이지 내용",
                        n10={"route": "T-01", "chat_reply": None, "reason": "부분 질의"})
    _, review, kinds, _ = ask(client, fake, ids, session_id, "검증: 성과 목표는 30개가 아니라 40개이다", job1,
                              n10={"route": "T-04", "chat_reply": None, "reason": "검증"})
    assert review["route"] == "T-04" and "N-03" in kinds


def test_search_mode_and_document_claims_use_the_written_document(scenario):
    client, fake, ids, session_id = scenario
    response = client.post("/api/queries", json={"question": "H5 성과", "mode": "search",
                                                 "document_ids": list(ids.values())})
    review = wait_job(client, response.json()["job_id"], timeout=30)["result"]
    assert review["scope_notice"] == "질문에 적힌 H5 문서만 대상으로 했습니다."
    assert {source["document_id"] for source in review["sources"]} <= {ids["H5"]}

    _, claims, kinds, _ = ask(client, fake, ids, session_id, "H5 문서 2쪽의 주장을 뽑아 검증해 줘",
                              n10={"route": "T-04", "chat_reply": None, "reason": "검증"})
    assert claims["route"] == "T-04" and "T-04-extract" in kinds
    block, = claims["answer"]["blocks"]
    assert block["type"] == "claim_verdicts" and block["items"]
    assert all("고용 120명" in item["statement"] for item in block["items"])  # 2쪽에서만 뽑는다
