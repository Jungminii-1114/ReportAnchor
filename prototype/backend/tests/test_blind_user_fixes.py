"""블라인드 실사용 테스트에서 나온 결함의 회귀 시나리오. 모델은 모두 오프라인 모의 응답이다.

- 영문 파일 이름이어도 표지 제목으로 지칭한 문서("청소년 건강조사 문서")만 대상으로 요약한다.
- "너무 길어, 핵심 3줄로만 줄여줘"는 같은 문서의 요약을 3문장 이하로 줄이고 그 문장의 각주만 남긴다.
- 숫자 없는 확인 질문("무조건 C등급이 맞아?")은 예산 예시 되묻기로 튕기지 않고 근거와 함께 답한다.
- 문서 선택이 비어 있던 안내 뒤의 "뭔 소리야 이해가 안 돼"에는 짧은 설명과 바로 쓸 질문 예를 준다.
- 두 면을 한 장에 인쇄한 쪽의 원문 텍스트는 왼쪽 단을 모두 읽은 뒤 오른쪽 단을 읽는다.
- 같은 표의 다른 행 수치를 인용하면 그 행도 강조한다.
"""
from __future__ import annotations

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from ollama_fake import BASE, FakeOllama, wait_job
from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.public_view import _rows_with_missing_numbers
from reportanchor.rag_adapter import reading_order
from reportanchor.router import CLARIFY_NO_DOCUMENT

# 파일 이름은 영문이고, 한국어 주제는 표지(1쪽의 큰 글자)에만 있다.
DOCS = {
    "H1": ("H1_mfds_device_sw_2025.pdf", "의료기기 소프트웨어 허가·심사 가이드라인",
           ("소프트웨어 안전성 등급은 A등급, B등급, C등급으로 구분한다.",
            "안전성 등급이 정해질 때까지 C등급 요구사항을 적용한다.",
            "최종 등급은 위해의 정도에 따라 정한다.")),
    "H4": ("H4_kcti_inbound_2025_q4.pdf", "2025 외래관광객조사 4분기 잠정치 보고서",
           ("2025년 4분기 평균 체재기간은 6.3일이다.",
            "1인 평균 지출 경비는 US$1,821.9이다.",
            "재방문율은 57.1%이다.")),
    "H5": ("H5_kdca_youth_results_2025.pdf", "청소년건강행태조사 2025년 주요결과 발표",
           ("2025년 현재음주율은 남학생 9.8%, 여학생 6.1%이다.",
            "2025년 위험음주율은 2024년보다 남 0.7%p 감소했다.",
            "아침식사 결식률은 2025년에 증가했다.")),
}


def cover_pdf(title: str, pages: tuple[str, ...]) -> bytes:
    doc = pymupdf.open()
    for index, text in enumerate(pages):
        page = doc.new_page()
        if index == 0:
            page.insert_text((72, 90), title, fontname="korea", fontsize=26)
        page.insert_text((72, 160), text, fontname="korea", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def blind(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "no-dist", autodetect_model=False,
                        local_model="blind-test-model")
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


def ask(client, fake, document_ids, session_id, question, previous=None, *, n10=None):
    if n10 is not None:
        fake.n10 = n10
    before = len(fake.calls)
    body = {"question": question, "session_id": session_id, "document_ids": document_ids}
    if previous:
        body["previous_turn_job_id"] = previous
    response = client.post("/api/queries", json=body)
    assert response.status_code == 202, response.text
    job = wait_job(client, response.json()["job_id"], timeout=30)
    assert job["status"] == "completed", job
    return job["job_id"], job["result"], [call["kind"] for call in fake.calls[before:]]


def cited(review):
    return {citation["document_id"] for citation in review["answer"]["citations"]}


def test_korean_topic_narrows_to_the_youth_report_and_three_lines_keep_only_their_footnotes(blind):
    client, fake, ids, session_id = blind
    selected = list(ids.values())

    job1, first, kinds = ask(client, fake, selected, session_id, "청소년 건강조사 문서가 무슨 내용인지 쉽게 알려줘",
                             n10={"route": "general_chat", "chat_reply": "무엇을 도와드릴까요?", "reason": "대화"})
    assert first["route"] == "T-05", first
    assert cited(first) == {ids["H5"]}
    assert first["scope_notice"] and "질문 내용과 맞는" in first["scope_notice"] and DOCS["H5"][0] in first["scope_notice"]
    block, = first["answer"]["blocks"]
    assert block["title"] == DOCS["H5"][0] and block["sentences"]

    job2, second, kinds = ask(client, fake, selected, session_id, "너무 길어, 핵심 3줄로만 줄여줘", job1,
                              n10={"route": "needs_clarification", "chat_reply": None, "reason": "모호"})
    assert second["route"] == "T-05", second
    assert "T-05-map" not in kinds and "T-05-reduce" not in kinds  # 요약 캐시를 다시 배치한다
    block, = second["answer"]["blocks"]
    assert 1 <= len(block["sentences"]) <= 3 and block["excerpts"] == []
    used = {n for sentence in block["sentences"] for n in sentence["cite"]}
    assert {citation["n"] for citation in second["answer"]["citations"]} == used  # 문장이 쓴 각주만 남긴다
    assert len(second["sources"]) <= len(used)
    assert cited(second) == {ids["H5"]}


def test_plain_yes_no_question_is_answered_with_evidence_instead_of_a_budget_example(blind):
    client, fake, ids, session_id = blind
    question = "식약처 가이드라인에 따르면 모든 의료기기 소프트웨어는 무조건 C등급이 맞아?"
    fake.claims = [("안전성 등급이 정해질 때까지 C등급 요구사항을 적용한다.", True)]
    _, review, kinds = ask(client, fake, list(ids.values()), session_id, question,
                           n10={"route": "T-04", "chat_reply": None, "reason": "확인 요청"})
    assert "경상운영비" not in review["summary_text"]
    assert review["thread_status"] != "clarification", review
    assert review["route"] == "T-01" and "N-04" in kinds
    assert review["answer"]["citations"] and cited(review) == {ids["H1"]}


def test_confusion_after_the_empty_selection_notice_explains_and_offers_examples(blind):
    client, fake, ids, session_id = blind
    job1, first, _ = ask(client, fake, [], session_id, "이 문서의 핵심 내용을 알려줘")
    assert first["summary_text"] == CLARIFY_NO_DOCUMENT
    _, second, kinds = ask(client, fake, list(ids.values()), session_id, "뭔 소리야 이해가 안 돼", job1,
                           n10={"route": "needs_clarification", "followup_kind": "confusion"})
    assert kinds == ["N-10"]
    text = second["summary_text"]
    assert second["thread_status"] == "clarification"
    assert "선택되지 않아서" in text and "3개" in text
    assert "청소년건강행태조사" in text or "의료기기 소프트웨어" in text  # 표지 제목으로 예를 든다
    assert ".pdf" not in text and "사업 목적" not in text


def block(block_id, box, text):
    return {"block_id": block_id, "text": text, "source_locator": {"pdf_page": 1, "bbox": box}}


def test_two_up_page_reads_the_left_column_before_the_right_column():
    rows = [block("title", [60, 20, 780, 40], "제목")]
    for i in range(4):
        rows.append(block(f"L{i}", [60, 60 + 30 * i, 360, 80 + 30 * i], f"왼쪽 {i}번째 줄입니다."))
        rows.append(block(f"R{i}", [460, 62 + 30 * i, 780, 82 + 30 * i], f"오른쪽 {i}번째 줄입니다."))
    rows.append(block("foot", [380, 400, 420, 410], "- 3 -"))
    ordered = [row["block_id"] for row in reading_order(rows)]
    assert ordered == ["title", "L0", "L1", "L2", "L3", "R0", "R1", "R2", "R3", "foot"]


def test_single_column_page_keeps_its_order():
    rows = [block(f"b{i}", [60, 60 + 30 * i, 780, 80 + 30 * i], f"한 단 {i}번째 줄입니다.") for i in range(8)]
    assert reading_order(rows) == rows


def test_cited_number_in_another_table_row_is_highlighted_too():
    texts = {"inc": "국제교통비 포함 1,821.9", "exc": "국제교통비 제외 1,342.0", "head": "1인 지출 경비(US$)"}
    pages = {"inc": 20, "exc": 20, "head": 20}
    blocks = _rows_with_missing_numbers(["inc"], "국제교통비를 제외한 1인 지출 경비는 US$1,342.0이에요.",
                                        texts, pages, 20)
    assert blocks == ["inc", "exc"]
    assert _rows_with_missing_numbers(["inc"], "국제교통비 포함 경비는 US$1,821.9예요.", texts, pages, 20) == ["inc"]


# ---- 금붕어 감사 회귀 ----

def test_explicit_name_before_a_negation_keeps_that_document(blind):
    client, fake, ids, session_id = blind
    before = len(fake.calls)
    _, review, _ = ask(client, fake, list(ids.values()), session_id, "H1 문서에서 관광 말고 청소년 관련 내용만 알려줘",
                       n10={"route": "T-01", "chat_reply": None, "reason": "질의"})
    n10_prompt = next(call for call in fake.calls[before:] if call["kind"] == "N-10")["body"]["messages"][1]["content"]
    assert DOCS["H1"][0] in n10_prompt and DOCS["H5"][0] not in n10_prompt and DOCS["H4"][0] not in n10_prompt
    assert review["scope_notice"] and "H1" in review["scope_notice"]


def test_a_new_question_with_a_confusion_word_is_not_a_relayout(blind):
    client, fake, ids, session_id = blind
    fake.claims = [("2025년 현재음주율은 남학생 9.8%, 여학생 6.1%이다.", True)]
    t01 = {"route": "T-01", "chat_reply": None, "reason": "질의"}
    job1, _, _ = ask(client, fake, list(ids.values()), session_id, "청소년 음주율 알려줘", n10=t01)
    fake.claims = [(DOCS["H1"][2][0], True)]
    _, review, kinds = ask(client, fake, list(ids.values()), session_id, "H1에서 안전성 등급이 무슨 뜻이야?", job1,
                           n10=t01)
    assert kinds[:2] == ["N-10", "N-04"] and review["route"] == "T-01"
    assert cited(review) == {ids["H1"]}


def test_first_three_line_summary_request_keeps_the_line_limit(blind):
    client, fake, ids, session_id = blind
    _, review, _ = ask(client, fake, list(ids.values()), session_id, "청소년 건강조사 문서 핵심 내용을 1줄로 요약해줘",
                       n10={"route": "T-05", "chat_reply": None, "reason": "요약"})
    assert review["route"] == "T-05"
    block, = review["answer"]["blocks"]
    assert len(block["sentences"]) <= 1 and block["excerpts"] == []


def test_followup_reads_line_counts_and_shortening_precisely():
    from reportanchor import followup
    assert followup.output_format("상세한 문장으로 정리해줘") == {"form": "sentences", "length": "detailed"}
    assert followup.line_count("103줄") is None
    assert followup.classify_followup("비용을 줄이는 법은?", has_previous=True) == "none"
    assert followup.classify_followup("H1에서 지원 대상이 무슨 뜻이야?", has_previous=True) == "none"
    assert followup.classify_followup("뭔 소리야 이해가 안 돼", has_previous=True) == "confusion"


def test_item_value_table_keeps_its_row_order():
    rows = []
    for i, (name, value) in enumerate([("서울시", "100명"), ("부산시", "200명"), ("인천시", "300명"), ("대구시", "400명")]):
        rows += [block(name, [60, 60 + 30 * i, 200, 80 + 30 * i], name),
                 block(value, [460, 60 + 30 * i, 520, 80 + 30 * i], value)]
    assert reading_order(rows) == rows


def test_row_highlight_needs_a_matching_row_name_on_the_same_page():
    texts = {"a": "숙박비 150달러", "b": "교통비 포함 300달러", "c": "교통비 제외 150달러", "x": "교통비 제외 150달러"}
    assert _rows_with_missing_numbers(["b"], "교통비 제외 150달러예요.", texts, {"a": 3, "b": 3, "c": 3}, 3) == ["b", "c"]
    # 쪽이 확인되지 않은 블록은 더하지 않는다.
    assert _rows_with_missing_numbers(["b"], "교통비 제외 150달러예요.", {"b": texts["b"], "x": texts["x"]}, {"b": 3}, 3) == ["b"]


def test_contrast_needs_compatible_units():
    from reportanchor.plugins.chunk_graph import _differences, _metric_values

    def diff(left, right):
        a, b = _metric_values(left), _metric_values(right)
        metric = next(iter(a))
        return _differences(a[metric], b[metric]) if metric in b else None

    assert diff("계약기간 1년", "계약기간 12개월") is None  # 같은 기간
    assert diff("증감률 10%", "증감률 2%p") is None  # 비율과 퍼센트포인트
    assert diff("방문자 10명", "방문자 20건") is None  # 사람 수와 건수
    assert diff("체재기간 6.5일", "체재기간 6.3일") == (["6.5일"], ["6.3일"], "일")


def test_sparse_cover_still_gives_a_title(tmp_path):
    from rag.web.workspace import _cover_profile
    path = tmp_path / "cover.pdf"
    path.write_bytes(cover_pdf("청소년건강행태조사 2025년 주요결과", ("본문 한 줄입니다.", "둘째 쪽 본문입니다.")))
    profile = _cover_profile(path)
    assert profile["content_title"] == "청소년건강행태조사 2025년 주요결과"
    assert "청소년" in profile["topic_terms"]
