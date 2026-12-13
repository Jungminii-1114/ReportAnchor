import hashlib
import sys
from pathlib import Path

import pymupdf
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient

from ollama_fake import API_KEY, BASE, FakeOllama, make_pdf, run_query, wait_job
from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.decision_support import (BudgetRequest, StatedReason, analyze, augment, candidates, find_stated_reason,
                                           next_step, parse, route_hint, rule_choice, rule_order)
from reportanchor.decision_support import reported_change_mismatch as decision_support_mismatch
from reportanchor.public_view import compose_text
from rag.llm.zoro import Choice, ZoroClient, ZoroError

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
# 모델 경로는 앱에서 빠져 오프라인 평가 모듈로 옮겼다(2026-12-10). 평가 스크립트가 계속 같은 동작을 쓰므로 여기서 함께 검사한다.
from zoro_decide import (DECISION_QUESTION, DECISION_QUESTION_STATED, NEUTRAL_IDS, Decision, decide,  # noqa: E402
                         decision_question, model_state)


QUESTION = "2024년과 2025년 경상운영비를 비교하고, 차년도 상한은 4,550백만원이야. 어떤 대안을 검토할까?"


def test_budget_request_keeps_the_user_bound_and_rejects_additional_conditions():
    request = parse(QUESTION)
    assert request.years == (2024, 2025)
    assert request.metric == "경상운영비"
    assert request.limit == Decimal("4550")
    assert request.operator == "<="
    assert parse(QUESTION + " 인력은 5명 이상 유지해야 해.") is None
    assert parse(QUESTION.replace("차년도 상한", "내년 실적")) is None
    assert parse(QUESTION.replace("4,550백만원", "4,550백만원 초과")) is None


@pytest.mark.parametrize(("question", "expected_missing"), [
    ("2024년 대비 2025년 경상운영비를 비교하고, 내년 상한 4,550백만원이면 뭘 먼저 검토해야 하나요?", []),
    ("2024년과 2025년 경상운영비를 비교하고, 2026년 예산은 4,550백만원 이하라면 뭘 먼저 검토할까요?", []),
    ("2024년과 2025년 경상운영비와 인건비를 비교하고, 내년 상한 4,550백만원이면 뭘 검토할까요?", ["metric"]),
    ("2024년과 2025년 경상운영비를 비교하고, 내년 상한 4,550백만원이면 인력 5명 이상 유지해야 해.", ["extra_condition"]),
])
def test_budget_request_reads_natural_phrasings_and_asks_only_for_missing_parts(question, expected_missing):
    request, missing = analyze(question)
    assert missing == expected_missing
    if expected_missing:
        assert request is None
    else:
        assert request.years == (2024, 2025)
        assert request.metric == "경상운영비"
        assert request.limit == Decimal("4550")
        assert request.operator == "<="


@pytest.mark.parametrize(("question", "expected"), [
    (QUESTION, "complete_budget_request"),
    ("작년 대비 경상운영비가 어떻게 변했고, 차년도 상한이 4,550백만원이면 뭘 먼저 검토해야 하나요?", "budget_years_required"),
    ("2024년과 2025년 경상운영비를 비교하고, 2026년 예산은 4,550백만원 이하라면 뭘 먼저 검토할까요?",
     "complete_budget_request"),
    ("의사결정: " + QUESTION, "explicit_decision_support"),
    # 다음 행동을 묻지 않는 금액 기준 질문은 N-10·T-02가 맡는다.
    ("2025년 경상운영비가 상한 5,000백만원 이하야?", None),
    ("2024년과 2025년 경상운영비가 각각 상한 5,000백만원 이하인지 확인해줘", None),
    ("2025년 경상운영비가 5,000백만원 이하인지 검토해줘", None),
    ("2024년과 2025년 경상운영비 비교해줘", None),
])
def test_only_next_year_decision_requests_skip_the_router(question, expected):
    assert route_hint(question) == expected


@pytest.fixture
def routed_budget_app(tmp_path):
    def open_app(*, pilot):
        settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "missing",
                            local_model="qwen2.5:3b", autodetect_model=False, zoro_budget_pilot=pilot)
        ollama = FakeOllama()
        app = create_app(settings, ollama_transport=httpx.MockTransport(ollama))
        return TestClient(app, base_url=BASE), ollama

    return open_app


def _upload_budget_document(client):
    accepted = client.post("/api/documents/upload", files={"file": ("budget.pdf", make_pdf(), "application/pdf")})
    assert accepted.status_code == 202
    job = wait_job(client, accepted.json()["job_id"])
    assert job["status"] == "completed", job
    return job["result"]["document_id"]


def test_decision_prefix_uses_normal_routing_when_pilot_is_off(routed_budget_app):
    client, ollama = routed_budget_app(pilot=False)
    ollama.n10 = {"route": "T-05", "requested_tools": ["T-05"], "summary_scope": "whole"}
    with client:
        document_id = _upload_budget_document(client)
        result = run_query(client, question="의사결정: " + QUESTION, document_ids=[document_id])
        assert result["route"] == "T-05"
        assert ollama.kinds()[0] == "N-10" and set(ollama.kinds()[1:]) <= {"T-05-map", "T-05-reduce", "N-03"}


def test_budget_question_asks_only_for_years_when_metric_and_bound_are_known(routed_budget_app):
    question = "작년 대비 경상운영비가 어떻게 변했고, 차년도 상한이 4,550백만원이면 뭘 먼저 검토해야 하나요?"
    client, ollama = routed_budget_app(pilot=True)
    ollama.n10 = {"route": "T-01", "requested_tools": ["T-01"], "summary_scope": "none"}
    with client:
        document_id = _upload_budget_document(client)
        result = run_query(client, question=question, document_ids=[document_id])
        assert result["route"] == "decision_support"
        assert result["thread_status"] == "clarification"
        assert result["summary_text"] == "다음 정보를 알려 주세요. 비교할 두 연도(예: 2024년과 2025년)."
        assert ollama.kinds() == []


def info_of(text: str) -> str:
    """Recover the information id from a candidate sentence (the model only sees neutral ids and sentences)."""
    if "없는 필수 지출" in text:
        return "essential_floor"
    if text.startswith("줄이거나 미룰 수 있는 비용"):
        return "reducible_items"
    if text.startswith("하한을 맞추는"):
        return "increase_basis"
    return "increase_reason"


def test_budget_pilot_routes_with_real_workspace_and_checks_source_and_boundary(tmp_path, monkeypatch):
    data = make_pdf()
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "missing", api_key=API_KEY,
                        allow_cloud=True, autodetect_model=False, zoro_budget_pilot=True,
                        zoro_public_pdf_shas=frozenset({hashlib.sha256(data).hexdigest()}))
    ollama = FakeOllama()
    from reportanchor import decision_support

    requests = []
    revoke_during_choice = False
    rule = decision_support.rule_choice

    def spy(options):
        # 예산 결정은 모델을 부르지 않고 규칙이 정한다. 규칙이 받은 사실(초점·후보)을 기록한다.
        requests.append(options)
        if revoke_during_choice:
            workspace = app.state.ra.rag.workspace
            with workspace.lock:
                workspace.review_revision += 1
        return rule(options)

    monkeypatch.setattr(decision_support, "rule_choice", spy)
    monkeypatch.setattr(ZoroClient, "from_env", lambda: pytest.fail("the budget pilot must not create a Zoro client"))
    app = create_app(settings, ollama_transport=httpx.MockTransport(ollama))
    with TestClient(app, base_url=BASE) as client:
        def upload(pdf, name):
            job_id = client.post("/api/documents/upload", files={"file": (name, pdf, "application/pdf")}).json()["job_id"]
            return wait_job(client, job_id)["result"]["document_id"]

        public_id = upload(data, "budget.pdf")
        private_id = upload(make_pdf(("review fixture",)), "private.pdf")
        assert client.post("/api/model", json={"provider": "cloud", "model": "mock-cloud"}).status_code == 200
        denied = run_query(client, question="의사결정: " + QUESTION, document_ids=[private_id])
        assert denied["thread_status"] == "unsupported"
        assert requests == []

        ollama.n10 = {"route": "decision_support", "requested_tools": ["decision_support"], "summary_scope": "none"}
        incomplete = run_query(client, question="차년도 대안을 검토해줘", document_ids=[public_id])
        assert incomplete["thread_status"] == "clarification" and incomplete["route"] == "decision_support"
        assert "N-10" in ollama.kinds()
        before = len(ollama.calls)
        # A weaker routing model can choose the wrong path for an already complete budget request.
        ollama.n10 = {"route": "T-05", "requested_tools": ["T-05"], "summary_scope": "whole"}
        review = run_query(client, question=QUESTION, document_ids=[public_id])
        assert "N-10" not in ollama.kinds(before)
        assert review["route"] == "decision_support" and review["thread_status"] == "complete", review
        comparison, checklist = review["answer"]["blocks"]
        assert comparison["type"] == "comparison"
        assert {c["page"] for c in review["answer"]["citations"]} == {1, 2}
        assert [item["verdict"] for item in checklist["items"]] == ["not_met", "met"]
        assert "16백만원" in checklist["items"][0]["detail"]
        assert "18백만원" in checklist["items"][1]["detail"]
        assert all(item["cite"] for item in checklist["items"])
        options = requests[-1]
        assert options.focus == "freeze" and "maintain" not in options.allowed
        assert list(options.allowed) == ["increase_reason", "essential_floor", "reducible_items"]
        # 하나를 추천하지 않고 후보 셋을 모두 안내한다. 순서는 규칙 순서(초과폭 16 < 변동폭 34의 절반 → 줄일 항목 먼저).
        assert review["summary_text"].endswith(
            "동결안이 조건을 충족해요. 이 안을 검토하려면 다음 정보를 함께 요청해 보세요: 조정 가능 비용 항목, 증감 사유, 필수 지출 내역.")
        codes = {notice["code"]: notice["text"] for notice in review["answer"]["notices"]}
        listed = codes["decision_next_action"]
        assert "어느 것을 먼저 볼지는 상황에 따라 달라요" in listed and "먼저 이 정보를" not in listed
        assert listed.index("① 줄이거나 미룰 수 있는 비용") < listed.index("② 2025년 증가분") < listed.index("③ 경상운영비 가운데")
        assert "decision_rule" in codes and "decision_alternatives" not in codes
        for expression, expected in (("이하", "met"), ("미만", "not_met")):
            query = "의사결정: 2024년과 2025년 경상운영비를 비교하고, 차년도 상한은 4,566백만원 " + expression
            result = run_query(client, question=query, document_ids=[public_id])
            assert result["answer"]["blocks"][1]["items"][0]["verdict"] == expected, result

        # 두 가정이 모두 충족하고 여유가 넉넉하면 후보가 하나라 목록 없이 증감 사유만 안내한다.
        both_eligible = run_query(client, question=QUESTION.replace("4,550백만원", "5,000백만원"),
                                  document_ids=[public_id])
        assert both_eligible["thread_status"] == "complete"
        both_codes = [notice["code"] for notice in both_eligible["answer"]["notices"]]
        assert "decision_rule" in both_codes
        assert "먼저 이 정보를 요청해 보세요" in both_eligible["summary_text"] and "①" not in both_eligible["summary_text"]
        assert "증가분 34백만원" in both_eligible["summary_text"]
        assert "현행 예산안(최근 예산 수준 유지안)을 기준으로" in both_eligible["summary_text"]

        # 두 가정 모두 상한을 넘고 초과폭(동결안 32)이 변동폭의 절반(17)보다 크면 필수 지출이 목록 맨 앞이다.
        none_eligible = run_query(client, question=QUESTION.replace("4,550백만원", "4,500백만원"),
                                  document_ids=[public_id])
        assert none_eligible["thread_status"] == "complete"
        assert requests[-1].focus == "cut"
        assert list(requests[-1].allowed) == ["essential_floor", "reducible_items"]
        assert none_eligible["summary_text"].endswith("다음 정보를 함께 요청해 보세요: 필수 지출 내역, 조정 가능 비용 항목.")
        codes = [notice["code"] for notice in none_eligible["answer"]["notices"]]
        assert "decision_low_confidence" not in codes and "decision_alternatives" not in codes

        revoke_during_choice = True
        stale = run_query(client, question="의사결정: " + QUESTION, document_ids=[public_id])
        assert stale["thread_status"] == "clarification"
        assert "승인 상태가 바뀌었어요" in stale["summary_text"]
        assert stale["answer"]["citations"] == []


def test_two_verified_operands_do_not_publish_a_withheld_comparison():
    view = {"status": "partial", "answer": compose_text("개별 원문 두 값이 확인됐어요.")}
    result = {"comparison_result": {
        "outcome": "comparison_withheld",
        "calculations": [],
        "verified_values": [
            {"target_id": "2024", "parsed_decimal_str": "4532"},
            {"target_id": "2025", "parsed_decimal_str": "4566"},
        ],
    }}
    decision = augment(result, view, parse(QUESTION), "sha", "document", None)
    assert decision["status"] == "withheld"
    assert [notice.code for notice in view["answer"].notices] == ["decision_withheld"]


def test_distinct_targets_keep_two_citations_when_year_values_match_on_one_source_block():
    from reportanchor.public_view import compose_comparison

    entry = {"document_id": "d_1", "document_version": "v1", "pages": [109], "chunk_id": "chunk",
             "source_refs": [{"block_id": "same-block"}], "chunk_text": "1,765"}
    answer = compose_comparison([("2024년", ["chunk#2024"]), ("2025년", ["chunk#2025"])], None,
                                {"chunk#2024": entry, "chunk#2025": entry},
                                {"d_1": {"title": "문서"}}, distinct_targets=True)
    assert [segment.cite for segment in answer.blocks[0].sentence] == [[1], [2]]
    assert [citation.quote for citation in answer.citations] == ["1,765", "1,765"]


def test_bound_check_keeps_normal_routing_when_pilot_is_on(routed_budget_app):
    client, ollama = routed_budget_app(pilot=True)
    ollama.n10 = {"route": "T-02", "requested_tools": ["T-02"], "summary_scope": "none"}
    with client:
        document_id = _upload_budget_document(client)
        start = len(ollama.calls)
        result = run_query(client, question="2025년 경상운영비가 상한 5,000백만원 이하야?", document_ids=[document_id])
        assert result["route"] != "decision_support"
        assert ollama.kinds(start)[:1] == ["N-10"]


def budget(limit, operator="<="):
    return BudgetRequest("경상운영비", (2024, 2025), Decimal(limit), "백만원", operator)


AMOUNTS = {2024: Decimal("4532"), 2025: Decimal("4566")}


@pytest.mark.parametrize(("limit", "operator", "focus", "offered"), [
    ("4500", "<=", "cut", ["essential_floor", "reducible_items"]),
    ("4550", "<=", "freeze", ["increase_reason", "essential_floor", "reducible_items"]),
    ("4566", "<", "freeze", ["increase_reason", "essential_floor", "reducible_items"]),
    ("5000", "<=", "both_ample", ["increase_reason"]),
    ("4600", "<=", "both_ample", ["increase_reason"]),  # 여유 34 = 변동폭 34
    ("4580", "<=", "both_tight", ["increase_reason", "reducible_items"]),
    ("4566", "<=", "both_tight", ["increase_reason", "reducible_items"]),
    ("4520", ">=", "both_tight", ["increase_reason"]),
    ("4400", ">=", "both_ample", ["increase_reason"]),
    ("4550", ">=", "maintain", ["increase_reason"]),
    ("4600", ">=", "raise", ["increase_basis"]),
])
def test_code_sets_the_focus_and_offers_only_information_to_confirm(limit, operator, focus, offered):
    options = candidates(AMOUNTS, budget(limit, operator))
    assert options.focus == focus and list(options.allowed) == offered
    assert not {"maintain", "freeze", "hold", "request_details"} & set(options.allowed)


def test_single_or_no_candidate_is_decided_by_rule_without_the_model():
    options = candidates(AMOUNTS, budget("4600", ">="))
    decision = decide(None, {}, options.allowed)
    assert decision == Decision("increase_basis", "rule") and not decision.low_confidence
    assert "부족한 34백만원" in next_step(decision.action, options, budget("4600", ">="))
    with pytest.raises(ZoroError):
        decide(None, {}, candidates(AMOUNTS, budget("4550")).allowed)
    same = candidates({2024: Decimal("4532"), 2025: Decimal("4532")}, budget("5000"))
    assert same.allowed == {} and decide(None, {}, same.allowed) == Decision(None, "rule")
    assert "현행 수준" in next_step(None, same, budget("5000"))


def test_next_step_names_the_gap_and_handles_an_equal_bound():
    request = budget("4550")
    options = candidates(AMOUNTS, request)
    assert "유지안을 기준값까지 16백만원 줄일 수 있는지" in next_step("reducible_items", options, request)
    assert "동결안(4,532백만원)에서도" in next_step("essential_floor", options, request)
    facility = budget("1780")
    falling = candidates({2024: Decimal("1914"), 2025: Decimal("1765")}, facility)
    message = next_step("increase_reason", falling, facility)
    assert "감소분 149백만원" in message and "다음 해에도 이어지는지" in message and "꼭 필요한 비용" not in message
    strict = budget("4566", "<")
    assert "0백만원" not in next_step("reducible_items", candidates(AMOUNTS, strict), strict)
    lower = budget("4550", ">=")
    assert "이 안이 타당한지" in next_step("increase_reason", candidates(AMOUNTS, lower), lower)


@pytest.mark.parametrize(("probabilities", "low"), [
    ({"freeze": 0.64, "request_details": 0.36}, False),
    ({"freeze": 0.49, "request_details": 0.26, "maintain": 0.25}, True),  # 최고 확률 0.5 미만
    ({"maintain": 0.55, "freeze": 0.46}, True),  # 1·2위 차 0.1 미만
    ({"freeze": 1.0}, False),
])
def test_low_confidence_marks_weak_model_choices(probabilities, low):
    assert Decision("freeze", "model", probabilities).low_confidence is low


def test_both_eligible_uses_the_current_plan_and_flags_a_tight_bound_by_the_change():
    ample = budget("5000")
    assert "현행 예산안(최근 예산 수준 유지안)을 기준으로" in next_step(
        "increase_reason", candidates(AMOUNTS, ample), ample)
    tight = budget("4580")
    options = candidates(AMOUNTS, tight)
    assert (options.slack, options.closest) == (Decimal("14"), "maintain")
    message = next_step("reducible_items", options, tight)
    assert "여유가 14백만원뿐이에요" in message and "여유를 만들 수 있는지" in message
    edge = budget("4566")
    assert "여유가 없어요" in next_step("increase_reason", candidates(AMOUNTS, edge), edge)
    # 나중 연도가 줄었으면 상한에서 빠듯한 쪽은 동결안이라 여유를 만들 정보는 열지 않는다.
    decreased = {2024: Decimal("4566"), 2025: Decimal("4532")}
    options = candidates(decreased, budget("4580"))
    assert options.focus == "both_tight" and options.closest == "freeze"
    assert list(options.allowed) == ["increase_reason"]
    assert "감소분 34백만원" in next_step("increase_reason", options, budget("4580"))


def test_model_sees_neutral_ids_and_the_decision_maps_back():
    options = candidates(AMOUNTS, budget("4550"))
    seen = {}

    class Client:
        def choose(self, state, question, actions):
            seen.update(actions)
            return Choice("b", {"a": 0.2, "b": 0.7, "c": 0.1}, 143)

    decision = decide(Client(), {}, options.allowed)
    assert list(seen) == ["a", "b", "c"] and list(seen.values()) == list(options.allowed.values())
    assert decision == Decision("essential_floor", "model",
                                {"increase_reason": 0.2, "essential_floor": 0.7, "reducible_items": 0.1}, 143)


ROW = "경상운영비\n4,532\n4,566\n34 ∘ 신규인력(5명) 복리후생비 및 공공요금 등 증액\n"


def block(text, block_id="b1", **extra):
    return {"block_id": block_id, "pdf_page": 109, "text": text, **extra}


def test_stated_reason_is_read_from_the_same_row_as_the_values():
    reason = find_stated_reason([block("❍지출계획\n"), block(ROW)], "경상운영비", Decimal("4532"), Decimal("4566"))
    assert reason == StatedReason("신규인력(5명) 복리후생비 및 공공요금 등 증액", 109, "b1", 23, 49)
    assert ROW[reason.start:reason.end] == reason.text
    decrease = "시설비\n1,914\n1,765\n△149 ∘ 전년도 이월금 미반영\n"
    assert find_stated_reason([block(decrease)], "시설비", Decimal("1914"), Decimal("1765")).text == "전년도 이월금 미반영"


@pytest.mark.parametrize("blocks", [
    [block(ROW, review_required=True)],  # 승인 전 블록
    [block(ROW.replace("34 ∘", "35 ∘"))],  # 변동액 불일치
    [block(ROW.replace("34 ∘", "△34 ∘"))],  # 부호 불일치
    [block(ROW.replace("경상운영비", "인건비"))],  # 다른 항목의 줄
    [block(ROW.replace("4,532\n", ""))],  # 한 값만 있는 줄
    [block(ROW), block(ROW.replace("신규인력", "기존인력"), "b2")],  # 사유가 둘이라 모호
    [block("경상운영비 4,532 4,566 34 증가\n")],  # 글머리표 없는 서술
])
def test_stated_reason_is_not_inferred_from_weak_matches(blocks):
    assert find_stated_reason(blocks, "경상운영비", Decimal("4532"), Decimal("4566")) is None


def test_stated_reason_changes_the_request_and_reaches_the_model_state():
    reason = StatedReason("신규인력(5명) 복리후생비 및 공공요금 등 증액", 109, "b1", 23, 49)
    request = budget("4550")
    options = candidates(AMOUNTS, request, reason)
    message = next_step("increase_reason", options, request)
    assert options.allowed["increase_reason"] == message.split(" — ", 1)[1]
    assert "문서에 적힌 증가 사유(‘신규인력(5명)" in message and "항목별 금액" in message
    assert "어떤 항목에서 왜" not in message
    assert model_state(request, options)["document_context"]["change_reason"] == {
        "status": "stated", "text": reason.text, "page": 109}
    unknown = model_state(request, candidates(AMOUNTS, request))["document_context"]
    assert unknown == {"change_reason": {"status": "unknown"}, "essential_costs": {"status": "unknown"}}


def _reason_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "2024년 경상운영비 (본예산, 기관 전체 합계) 4,532백만원", fontname="korea", fontsize=11)
    page = doc.new_page()
    page.insert_text((72, 100), "2025년 경상운영비 (본예산, 기관 전체 합계) 4,566백만원", fontname="korea", fontsize=11)
    # 내장 한글 글꼴에 '∘'가 없어 같은 글머리표 계열인 '·'로 쓴다.
    page.insert_text((72, 300), ROW.rstrip("\n").replace("∘", "·"), fontname="korea", fontsize=11)
    for text in ("정책 사업 계획 및 지침", "독립 항목 및 추진 전략"):
        doc.new_page().insert_text((72, 100), text, fontname="korea", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_document_reason_is_cited_and_used_by_the_rule(tmp_path, monkeypatch):
    data = _reason_pdf()
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "missing", api_key=API_KEY,
                        allow_cloud=True, autodetect_model=False, zoro_budget_pilot=True,
                        zoro_public_pdf_shas=frozenset({hashlib.sha256(data).hexdigest()}))
    from reportanchor import decision_support

    seen = []
    rule = decision_support.rule_choice
    monkeypatch.setattr(decision_support, "rule_choice", lambda options: seen.append(options) or rule(options))
    app = create_app(settings, ollama_transport=httpx.MockTransport(FakeOllama()))
    with TestClient(app, base_url=BASE) as client:
        job_id = client.post("/api/documents/upload", files={"file": ("budget.pdf", data, "application/pdf")}).json()["job_id"]
        document_id = wait_job(client, job_id)["result"]["document_id"]
        assert client.post("/api/model", json={"provider": "cloud", "model": "mock-cloud"}).status_code == 200
        review = run_query(client, question="의사결정: " + QUESTION, document_ids=[document_id])
    assert review["thread_status"] == "complete", review
    paragraph = [b for b in review["answer"]["blocks"] if b["type"] == "paragraph"]
    assert paragraph, review["answer"]["blocks"]
    segment = paragraph[-1]["segments"][0]
    assert segment["text"] == "문서에 적힌 2025년 증가 사유: ‘신규인력(5명) 복리후생비 및 공공요금 등 증액’"
    citation = next(c for c in review["answer"]["citations"] if c["n"] == segment["cite"][0])
    assert citation["page"] == 2 and citation["quote"] == "신규인력(5명) 복리후생비 및 공공요금 등 증액"
    options = seen[-1]
    assert options.reason is not None and options.reason.text.startswith("신규인력(5명)")
    assert options.allowed["increase_reason"].startswith("문서에 적힌 증가 사유(‘신규인력(5명)")
    # 사유가 적혀 있으면 목록은 사유를 다시 묻지 않고 그 사유의 항목별 금액을 적는다.
    assert review["summary_text"].endswith(
        "다음 정보를 함께 요청해 보세요: 조정 가능 비용 항목, 문서에 적힌 사유의 항목별 금액, 필수 지출 내역.")
    listed = next(n["text"] for n in review["answer"]["notices"] if n["code"] == "decision_next_action")
    assert "② 문서에 적힌 증가 사유(‘신규인력(5명)" in listed


# KISTEP 2025 사업계획서 p.105의 구조. 인건비 사유는 합계 행이 아니라 하위 행에만 적혀 있다.
P105 = [
    "\uf000 인건비 (’24년) 29,486백만원 → (’25년) 30,572백만원, 1,086백만원 증\n",
    "❍조달재원\n",
    "구 분\n예산(백만원)\n주요 사유\n’24년\n’25년\n증감\n",
    "출 연 금\n19,841\n20,496\n655 ∘ 신규인력 인건비, 처우개선분(3.0%) 등 증액(+655) \n",
    "수탁사업\n9,067\n9,680\n613 ∘ 수탁사업 인건비 흡수율 증액(+613)\n",
    "기타수입\n578\n396\n△182 ∘ 연구연가, 교육훈련 등 연구개발준비금 감액(△182)\n",
    "합   계\n29,486\n30,572\n1,086\n",
    "❍지출계획\n",
    "구 분\n예산(백만원)\n주요 사유\n’24년\n’25년\n증감\n",
    "일반정규직\n25,312\n26,192\n880 ∘ 신규인력(3명) 인건비 및 처우개선분 증액(+880)\n",
    "무기계약직\n4,174\n4,380\n206 ∘ 신규인력(2명) 인건비 및 처우개선분 증액(+206)\n",
    "합   계\n29,486\n30,572\n1,086\n",
]


def p105(texts=P105, extra=None):
    return [{"block_id": f"b{n:02d}", "pdf_page": 105, "text": text, **(extra or {}).get(n, {})}
            for n, text in enumerate(texts)]


def test_reason_written_only_on_sub_rows_is_read_from_the_spending_table():
    blocks = p105()
    reason = find_stated_reason(blocks, "인건비", Decimal("29486"), Decimal("30572"))
    assert [(part.label, part.block_id, part.text) for part in reason.parts] == [
        ("일반정규직", "b09", "신규인력(3명) 인건비 및 처우개선분 증액(+880)"),
        ("무기계약직", "b10", "신규인력(2명) 인건비 및 처우개선분 증액(+206)")]
    for part in reason.parts:  # 각 사유는 원문 블록의 정확한 부분 문자열이다.
        assert blocks[int(part.block_id[1:])]["text"][part.start:part.end] == part.text
    assert reason.text == ("일반정규직: 신규인력(3명) 인건비 및 처우개선분 증액(+880) · "
                           "무기계약직: 신규인력(2명) 인건비 및 처우개선분 증액(+206)")


def test_parent_row_named_after_the_metric_needs_no_intro_line():
    rows = ["인건비\n29,486\n30,572\n1,086\n", *P105[9:11]]
    reason = find_stated_reason(p105(rows), "인건비", Decimal("29486"), Decimal("30572"))
    assert [part.label for part in reason.parts] == ["일반정규직", "무기계약직"]


@pytest.mark.parametrize("blocks", [
    p105(P105[1:]),  # 합계 행이 인건비의 것이라는 문장이 없음
    p105([*P105[:9], P105[9].replace("26,192", "26,193").replace("880 ∘", "881 ∘"), *P105[10:]]),  # 합이 안 맞음
    p105([*P105[:10], "무기계약직\n4,174\n4,380\n206\n", P105[11]]),  # 한 행에 사유 없음
    p105(extra={10: {"review_required": True}}),  # 승인 전 하위 행
    p105([P105[0], "❍인건비 지출\n", *P105[2:]]),  # 사유가 적힌 지출 표가 둘이라 모호
    p105(P105[:8]),  # 조달 재원 표만 있음(재원은 증감 사유가 아니다)
    p105([P105[0], "일반정규직\n25,312\n26,192\n880 ∘ 증액\n", "합   계\n29,486\n30,572\n1,086\n"]),  # 하위 행 하나
])
def test_sub_row_reason_is_not_inferred_from_weak_tables(blocks):
    assert find_stated_reason(blocks, "인건비", Decimal("29486"), Decimal("30572")) is None


def test_same_row_reason_still_wins_over_sub_rows():
    blocks = p105([*P105[:11], "합   계\n29,486\n30,572\n1,086 ∘ 인력 증원\n"])
    blocks.append({"block_id": "x", "pdf_page": 105, "text": "인건비\n29,486\n30,572\n1,086 ∘ 인력 증원\n"})
    reason = find_stated_reason(blocks, "인건비", Decimal("29486"), Decimal("30572"))
    assert (reason.text, reason.parts) == ("인력 증원", ())


def _sub_row_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "2024년 경상운영비 (본예산, 기관 전체 합계) 4,532백만원", fontname="korea", fontsize=11)
    page = doc.new_page()
    page.insert_text((72, 100), "2025년 경상운영비 (본예산, 기관 전체 합계) 4,566백만원", fontname="korea", fontsize=11)
    rows = ("경상운영비\n4,532\n4,566\n34", "본부\n3,000\n3,020\n20 · 공공요금 인상",
            "지역사무소\n1,532\n1,546\n14 · 임차료 인상")
    for n, row in enumerate(rows):
        page.insert_text((72, 250 + n * 110), row, fontname="korea", fontsize=11)
    for text in ("정책 사업 계획 및 지침", "독립 항목 및 추진 전략"):
        doc.new_page().insert_text((72, 100), text, fontname="korea", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_sub_row_reasons_are_each_cited_in_the_answer(tmp_path):
    data = _sub_row_pdf()
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "missing", api_key=API_KEY,
                        allow_cloud=True, autodetect_model=False, zoro_budget_pilot=True,
                        zoro_public_pdf_shas=frozenset({hashlib.sha256(data).hexdigest()}))
    app = create_app(settings, ollama_transport=httpx.MockTransport(FakeOllama()))
    with TestClient(app, base_url=BASE) as client:
        job_id = client.post("/api/documents/upload", files={"file": ("budget.pdf", data, "application/pdf")}).json()["job_id"]
        document_id = wait_job(client, job_id)["result"]["document_id"]
        assert client.post("/api/model", json={"provider": "cloud", "model": "mock-cloud"}).status_code == 200
        review = run_query(client, question="의사결정: " + QUESTION, document_ids=[document_id])
    assert review["thread_status"] == "complete", review
    segments = [b for b in review["answer"]["blocks"] if b["type"] == "paragraph"][-1]["segments"]
    assert [s["text"] for s in segments] == ["문서에 적힌 2025년 증가 사유(하위 항목별):",
                                             " 본부 ‘공공요금 인상’", " 지역사무소 ‘임차료 인상’"]
    citations = {c["n"]: c for c in review["answer"]["citations"]}
    assert [citations[s["cite"][0]]["quote"] for s in segments[1:]] == ["공공요금 인상", "임차료 인상"]
    assert all(citations[s["cite"][0]]["page"] == 2 for s in segments[1:])


@pytest.mark.parametrize("metric", ["경상운영비", "인건비", "시설비"])
def test_essential_floor_names_the_requested_item_without_item_specific_examples(metric):
    """모델 설명과 사용자 안내가 같은 문구를 쓰고, 비목마다 틀릴 수 있는 예시(인건비 등)를 넣지 않는다."""
    request = BudgetRequest(metric, (2024, 2025), Decimal("4500"), "백만원", "<=")
    options = candidates({2024: Decimal("4532"), 2025: Decimal("4566")}, request)
    phrase = f"{metric} 가운데 줄이거나 미룰 수 없는 필수 지출(이미 맺은 계약, 법정·의무 지출 등) 내역"
    assert options.allowed["essential_floor"].startswith(phrase + ".")
    assert phrase in next_step("essential_floor", options, request)
    assert "{metric}" not in "".join(options.allowed.values())
    assert "고정 운영비" not in options.allowed["essential_floor"] and "임차료" not in options.allowed["essential_floor"]


def test_model_candidates_are_the_sentences_labelers_and_users_read():
    """모델 후보 문장은 사용자 안내에서 앞머리만 뺀 문장이고, 사례의 금액을 담는다."""
    request = budget("4558", "<=")  # 동결안 4,532 충족, 유지안 4,566은 8 초과
    options = candidates(AMOUNTS, request)
    for info, text in options.allowed.items():
        assert next_step(info, options, request).endswith(" — " + text)
    assert "8백만원 줄일 수 있는지" in options.allowed["reducible_items"]


def test_question_matches_whether_the_document_states_the_reason():
    request = budget("4550")
    reason = StatedReason("신규인력(5명) 복리후생비 및 공공요금 등 증액", 109, "b1", 23, 49)
    assert decision_question(model_state(request, candidates(AMOUNTS, request))) == DECISION_QUESTION
    stated = decision_question(model_state(request, candidates(AMOUNTS, request, reason)))
    assert stated == DECISION_QUESTION_STATED and "사유는 문서에 적혀 있지만" in stated
    assert "예산 변동 사유는 문서에서 아직 확인되지 않았습니다" not in stated


@pytest.mark.parametrize("limit, operator, reason, expected", [
    ("4558", "<=", False, "reducible_items"),   # 동결안만 충족, 유지안 초과 8 < 17 → 줄일 항목
    ("4540", "<=", False, "increase_reason"),   # 유지안 초과 26 ≥ 17, 사유 없음 → 사유부터
    ("4540", "<=", True, "essential_floor"),    # 같은 조건, 사유가 적혀 있음 → 필수 지출
    ("4566", "<", True, "reducible_items"),     # 유지안이 미만 상한과 같음(초과 0) → 줄일 항목
    ("4530", "<=", False, "reducible_items"),   # 둘 다 초과, 가까운 안 초과 2 < 17 → 줄일 항목
    ("4400", "<=", False, "essential_floor"),   # 둘 다 초과, 132 ≥ 17 → 필수 지출
    ("4570", "<=", True, "increase_reason"),    # 둘 다 충족·빠듯 → 사유(적혀 있으면 그 항목별 금액)부터
])
def test_rule_choice_follows_the_size_of_the_gap_and_the_stated_reason(limit, operator, reason, expected):
    stated = StatedReason("신규인력(5명) 복리후생비 및 공공요금 등 증액", 109, "b1", 23, 49) if reason else None
    options = candidates(AMOUNTS, budget(limit, operator), stated)
    assert rule_choice(options) == expected and expected in options.allowed


def test_rule_choice_takes_the_only_candidate_or_none():
    assert rule_choice(candidates(AMOUNTS, budget("5000"))) == "increase_reason"
    assert rule_choice(candidates({2024: Decimal("4566"), 2025: Decimal("4566")}, budget("5000"))) is None


def test_rule_order_puts_the_rule_choice_first_and_keeps_every_candidate():
    options = candidates(AMOUNTS, budget("4558"))
    assert rule_order(options) == ["reducible_items", "increase_reason", "essential_floor"]
    assert rule_order(candidates(AMOUNTS, budget("5000"))) == ["increase_reason"]
    assert rule_order(candidates({2024: Decimal("4566"), 2025: Decimal("4566")}, budget("5000"))) == []



@pytest.mark.parametrize("changes, held", [
    ([{"matches": True}], False),
    ([{"matches": False, "rounding_only": True}], False),
    ([{"matches": False, "rounding_only": False}], True),
    ([{"matches": False}], True),
    ([{"matches": False, "rounding_only": True}, {"matches": False, "rounding_only": False}], True),
])
def test_only_a_real_printed_change_mismatch_holds_the_decision_card(changes, held):
    # 이슈 #59: 원문 증감률이 계산값과 마지막 자리만 다르면(0.75% → 0.7%) 금액 기준 카드는 보류하지 않는다.
    assert decision_support_mismatch(changes) is held


def test_rounding_notice_names_both_figures_and_says_the_amounts_were_used():
    from reportanchor.public_view import reported_rounding_notice

    text = reported_rounding_notice([{"matches": False, "rounding_only": True, "reported_text": "+0.7%",
                                      "calculation_at_reported_precision": "0.8%"}])
    assert "+0.7% → 0.8%" in text and "원문 금액 기준" in text
    assert reported_rounding_notice([{"matches": True}]) is None


def test_app_module_no_longer_carries_the_zoro_model_path():
    from reportanchor import decision_support
    assert not hasattr(decision_support, "decide") and not hasattr(decision_support, "ZoroClient")


@pytest.mark.parametrize(("env", "on", "shas"), [
    ({"REPORTANCHOR_BUDGET_PILOT": "1", "REPORTANCHOR_BUDGET_PILOT_PDF_SHAS": "AB, cd"}, True, {"ab", "cd"}),
    ({"REPORTANCHOR_ZORO_BUDGET_PILOT": "true", "REPORTANCHOR_ZORO_PUBLIC_PDF_SHAS": "ef"}, True, {"ef"}),
    ({"REPORTANCHOR_BUDGET_PILOT": "0", "REPORTANCHOR_ZORO_BUDGET_PILOT": "1"}, False, set()),
    ({}, False, set()),
])
def test_pilot_switch_reads_the_new_name_first_and_still_accepts_the_old_one(monkeypatch, env, on, shas):
    for name in ("REPORTANCHOR_BUDGET_PILOT", "REPORTANCHOR_ZORO_BUDGET_PILOT",
                 "REPORTANCHOR_BUDGET_PILOT_PDF_SHAS", "REPORTANCHOR_ZORO_PUBLIC_PDF_SHAS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    settings = Settings.from_env()
    assert settings.zoro_budget_pilot is on and settings.zoro_public_pdf_shas == frozenset(shas)


def test_table_row_basis_notice_names_only_the_missing_bases():
    from reportanchor.public_view import table_row_basis_notice

    issues = [{"dimension": "value_nature", "code": "SAME_TABLE_ROW_BASIS"},
              {"dimension": "aggregation_scope", "code": "SAME_TABLE_ROW_BASIS"},
              {"dimension": "value", "code": "VALUE_NOT_VERIFIED"}]
    text = table_row_basis_notice(issues)
    assert "같은 표의 같은 행" in text and "값의 성격·집계 범위" in text
    assert "집계 범위 표시가" in table_row_basis_notice(issues[1:]) and "값의 성격" not in table_row_basis_notice(issues[1:])
    assert table_row_basis_notice(issues[2:]) is None
