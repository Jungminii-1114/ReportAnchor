"""Budget decision pilot. The engine and exact arithmetic own every fact and bound."""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from rag.contracts import ComparisonPeriod, ComparisonSpec, ComparisonTarget
from rag.llm.zoro import ZoroClient, ZoroError

from .public_view import EXCERPT_CHARS, AnswerNotice, ChecklistBlock, ChecklistItem

ROUTE = "decision_support"
EXAMPLE = ("PDF 한 개를 선택하고 같은 예산 지표, 두 연도와 차년도 금액 조건 하나를 알려 주세요. "
           "예: 2024년과 2025년 경상운영비를 비교하고, 차년도 상한은 4,550백만원이야. 어떤 대안을 검토할까?")
REQUEST = re.compile(r"^\s*의사결정\s*[:：]")
YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*년")
RELATIVE_YEAR = re.compile(r"작년|전년|지난\s*해|올해|금년|당해")
FUTURE = re.compile(r"차년도|내년|다음\s*해|차기|향후")
LIMIT_WORD = re.compile(r"(상한|하한)")
# 다음 행동을 묻는 표현. '이하야?', '확인해줘'처럼 사실 충족만 묻는 기준 검토(T-02)와 구분한다.
NEXT_ACTION = re.compile(r"대안|(?:뭘|무엇을|뭐부터|무엇부터)|먼저\s*(?:검토|봐야|볼|확인|해야)|검토할까|"
                         r"어떻게\s*(?:해야|할까|하면)|추천해|다음\s*(?:행동|단계)")
AMOUNT = re.compile(r"(?P<number>\d{1,3}(?:,\d{3})+|\d{1,15})(?:\.(?P<fraction>\d{1,4}))?\s*"
                    r"(?P<unit>조원|억원|백만원|천원|원)")
BOUND_AFTER = re.compile(r"\s*(이하|미만|이상|초과)")
CONDITION = re.compile(r"상한|하한|이하|미만|이상|초과|넘지|최소|최대|유지해야|확보해야|맞춰야")
METRIC_WORD = re.compile(r"[가-힣A-Za-z][가-힣A-Za-z0-9·]*")
PARTICLE = re.compile(r"(?:을|를|이|가|은|는|의|와|과|도|만)$")
NOT_METRIC = {"대비", "기준", "비교", "변화", "증감", "어떻게", "얼마", "그리고", "및", "예산", "예산안",
              "차년도", "내년", "금액", "상한", "하한", "대안", "검토"}
MISSING_TEXT = {
    "years": "비교할 두 연도(예: 2024년과 2025년)",
    "metric": "비교할 예산 항목 하나(예: 경상운영비)",
    "amount": "차년도 금액 조건 하나(예: 상한 4,550백만원)",
    "bound": "금액 조건의 방향(이하·미만·이상·초과 중 하나)",
}
SCALARS = {"원": 0, "천원": 3, "백만원": 6, "억원": 8, "조원": 12}
OPERATORS = {"이하": "<=", "미만": "<", "이상": ">=", "초과": ">"}
MAX_CANDIDATES = 3  # PRD 파일럿 범위: 검토 후보는 최대 3개
ACTIONS = {
    "maintain": "최근 예산 수준 유지안을 우선 검토하고 실행 가능성을 확인",
    "freeze": "기준 연도 예산 수준 동결안을 우선 검토하고 실행 가능성을 확인",
    "request_details": "필수 운영비와 조정 가능한 비용의 세부 내역을 요청",
}
NEXT_STEP = {
    "maintain": "최근 예산 수준 유지안을 먼저 검토해 보세요. 필수 운영비와 배정 가능 재원을 확인해 주세요.",
    "freeze": "기준 연도 예산 수준 동결안을 먼저 검토해 보세요. 동결이 필수 운영에 미치는 영향을 확인해 주세요.",
    "request_details": "필수 운영비와 조정 가능한 비용의 세부 내역을 먼저 요청해 보세요.",
}
LABELS = {"maintain": "최근 예산 수준 유지안", "freeze": "기준 연도 예산 수준 동결안",
          "request_details": "세부 내역 요청"}
# 보류는 모델이 고르는 행동이 아니다. 근거·질문·상태·모델 문제를 코드가 아래 사유로 기록하고 안내한다.
HOLD_REASONS = ("evidence_unconfirmed", "request_incomplete", "state_changed", "model_unavailable")
# 모델 판단이 약한 기준(초안). 라벨 세트로 다시 맞춘다. 해당하면 제안을 보이되 근거가 약하다고 알린다.
LOW_CONFIDENCE_TOP = 0.5
LOW_CONFIDENCE_MARGIN = 0.1


@dataclass(frozen=True)
class BudgetRequest:
    metric: str
    years: tuple[int, int]
    limit: Decimal
    unit: str
    operator: str

    def comparison(self, ref: str, doc_id: str, version: str) -> ComparisonSpec:
        question = f"{self.years[0]}년을 기준으로 {self.years[1]}년 {self.metric} 차액과 증감률을 비교해줘"
        targets = [ComparisonTarget(str(year), ComparisonPeriod(f"{year}년", year), doc_id, version)
                   for year in self.years]
        return ComparisonSpec(ref, question, self.metric, targets, ["difference", "percent_change"],
                              targets[0].target_id, "explicit")


def _metric(text: str) -> str | None:
    words = []
    for word in METRIC_WORD.findall(text):
        bare = PARTICLE.sub("", word)
        if not words and bare in NOT_METRIC:
            continue  # '2024년 대비 2025년 …', '2025년 예산 …'의 연결어는 건너뛴다.
        if bare in NOT_METRIC or not bare or bare.startswith("비교"):
            break
        words.append(bare)
        if word != bare or len(words) == 2:
            break
    return " ".join(words) or None


def analyze(question: str) -> tuple[BudgetRequest | None, list[str]]:
    """Read each part on its own so the reply can ask only for what is missing or ambiguous."""
    text = REQUEST.sub("", question).strip()
    missing: list[str] = []
    amounts = list(AMOUNT.finditer(text))
    future = FUTURE.search(text)
    limit_word = LIMIT_WORD.search(text)
    amount = amounts[0] if len(amounts) == 1 else None
    if amount is not None and not (future or limit_word):
        # '2026년 예산은 4,550백만원 이하'처럼 비교 연도 뒤의 연도가 차년도를 가리키는 경우
        mentions = list(YEAR.finditer(text[:amount.start()]))
        earlier = {int(m[1]) for m in mentions[:-1]}
        if len(earlier) == 2 and mentions and int(mentions[-1][1]) > max(earlier):
            future = mentions[-1]
    if amount is None or not (future or limit_word):
        missing.append("amount")
    # 비교 연도는 차년도·금액 조건 앞에서만 읽는다. '2026년 상한 …'은 비교 기간이 아니다.
    clause_end = min([m.start() for m in (future, limit_word, amount) if m] or [len(text)])
    years = list(dict.fromkeys(int(m[1]) for m in YEAR.finditer(text[:clause_end])))
    if len(years) != 2 or years[0] == years[1] or (len(years) < 2 and RELATIVE_YEAR.search(text)):
        missing.append("years")
    anchor = None
    if years:
        anchor = list(YEAR.finditer(text[:clause_end]))[-1]
    elif RELATIVE_YEAR.search(text[:clause_end]):
        anchor = list(RELATIVE_YEAR.finditer(text[:clause_end]))[-1]
    metric = _metric(text[anchor.end():clause_end]) if anchor else None
    phrase = ""
    if anchor:
        tail = text[anchor.end():clause_end]
        stop = re.search(r"비교|변화|변했|늘었|줄었|증감|어떻게", tail)
        phrase = tail[:stop.start()] if stop else tail
    # 두 항목·혼합 범위(실적·결산·분기)는 한 지표 비교가 아니다.
    if (not metric or re.search(r"[,;/]|(?:과|와)\s|(?:^|\s)(?:및|또는)(?:\s|$)", phrase)
            or re.search(r"(?:^|\s)(?:실적|결산|분기)", phrase)):
        missing.append("metric")
    operator = None
    if amount is not None:
        after = BOUND_AFTER.match(text, amount.end())
        bound = after[1] if after else {"상한": "이하", "하한": "이상"}.get(limit_word[1] if limit_word else "")
        if not bound or (limit_word and limit_word[1] == "상한" and bound not in ("이하", "미만")) or (
                limit_word and limit_word[1] == "하한" and bound not in ("이상", "초과")):
            missing.append("bound")
        else:
            operator = OPERATORS[bound]
        # 한 금액 조건 외의 다른 조건(인원·비율·두 번째 한도)은 이 파일럿이 다루지 않는다.
        used = [m.span() for m in (limit_word, after) if m]
        rest = "".join(ch for i, ch in enumerate(text) if not any(a <= i < b for a, b in used))
        if len(CONDITION.findall(rest)) or re.search(r"\d+\s*(?:명|%|퍼센트|개)", text):
            return None, ["extra_condition"]
    if missing:
        return None, list(dict.fromkeys(missing))
    earlier, later = sorted(years)
    number = amount["number"].replace(",", "")
    value = Decimal(number + ("." + amount["fraction"] if amount["fraction"] else ""))
    return BudgetRequest(metric, (earlier, later), value, amount["unit"], operator), []


def route_hint(question: str) -> str | None:
    """Pick this pilot before N-10 only for clear next-year decision requests; everything else keeps N-10.

    A local router model may file the PRD question under T-01, so a complete request (or one that only
    lacks the comparison years) with a next-action ask is routed here. Bound checks without that ask
    ("2025년 경상운영비가 상한 5,000백만원 이하야?") stay with N-10 and T-02.
    """
    if REQUEST.match(question):
        return "explicit_decision_support"
    text = question.strip()
    if not NEXT_ACTION.search(text):
        return None
    request, missing = analyze(text)
    if request is not None:
        return "complete_budget_request"
    if missing == ["years"] and FUTURE.search(text):
        return "budget_years_required"
    return None


def parse(question: str) -> BudgetRequest | None:
    return analyze(question)[0]


def clarification(missing: list[str]) -> str:
    if missing == ["extra_condition"]:
        return ("이 파일럿은 금액 조건 하나만 검토해요. 인원·비율 같은 다른 조건은 빼고 다시 알려 주세요. " + EXAMPLE)
    asks = [MISSING_TEXT[item] for item in missing if item in MISSING_TEXT]
    return "다음 정보를 알려 주세요. " + ", ".join(asks) + "." if asks else EXAMPLE


def _display(value: Decimal) -> str:
    if value == 0:
        return "0"
    return format(value, ",f").rstrip("0").rstrip(".") if "." in format(value, "f") else format(value, ",")


def _value_in_unit(value: dict, unit: str) -> Decimal | None:
    original = SCALARS.get(value.get("raw_unit"))
    if original is None:
        return None
    try:
        amount = Decimal(value["parsed_decimal_str"])
    except (KeyError, TypeError, InvalidOperation):
        return None
    if not amount.is_finite() or amount < 0:
        return None
    return amount.scaleb(original - SCALARS[unit])


def _eligible(delta: Decimal, operator: str) -> bool:
    return {"<=": delta <= 0, "<": delta < 0, ">=": delta >= 0, ">": delta > 0}[operator]


DECISION_QUESTION = "확인된 예산 조건으로 먼저 검토할 행동을 하나 고르세요. 운영 효과는 확인되지 않았습니다."
SCENARIOS = (("maintain", 1, "최근 예산 수준 유지안"), ("freeze", 0, "기준 연도 예산 수준 동결안"))


def candidates(amounts: dict[int, Decimal], request: BudgetRequest) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Code-checked options for the model and the scenario facts it sees. Shared with the offline baseline."""
    allowed: dict[str, str] = {}
    scenarios = []
    for action, index, _ in SCENARIOS:
        year = request.years[index]
        delta = amounts[year] - request.limit
        eligible = _eligible(delta, request.operator)
        if eligible:
            allowed[action] = ACTIONS[action]
        scenarios.append({"id": action, "year": year, "budget_assumption": str(amounts[year]),
                          "difference_from_bound": str(delta), "eligible": eligible})
    # 운영 효과가 확인되지 않았으므로 세부 내역 요청은 항상 후보로 둔다(가정 2개 + 요청 1개 = 최대 3개).
    allowed["request_details"] = ACTIONS["request_details"]
    assert len(allowed) <= MAX_CANDIDATES
    return allowed, scenarios


@dataclass(frozen=True)
class Decision:
    action: str
    decided_by: str  # "rule": 후보가 하나뿐이라 모델을 부르지 않음 · "model": Zoro-1이 고름
    probabilities: dict[str, float] | None = None
    input_tokens: int | None = None

    @property
    def low_confidence(self) -> bool:
        if self.decided_by != "model" or not self.probabilities:
            return False
        ranked = sorted(self.probabilities.values(), reverse=True) + [0.0]
        return ranked[0] < LOW_CONFIDENCE_TOP or ranked[0] - ranked[1] < LOW_CONFIDENCE_MARGIN


def decide(client: ZoroClient | None, state: dict[str, Any], allowed: dict[str, str]) -> Decision:
    """Pick the next action. One candidate needs no model; otherwise Zoro-1 chooses (raises ZoroError)."""
    if len(allowed) == 1:
        return Decision(next(iter(allowed)), "rule")
    if client is None:
        raise ZoroError("not_configured")
    choice = client.choose(state, DECISION_QUESTION, allowed)
    return Decision(choice.action, "model", choice.probabilities, choice.input_tokens)


def model_state(request: BudgetRequest, scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    return {"metric": request.metric, "unit": request.unit, "operator": request.operator,
            "user_bound": str(request.limit), "scenarios": scenarios, "operational_impact": "unknown"}


def augment(result: dict[str, Any], view: dict[str, Any], request: BudgetRequest, version: str,
            document_key: str, client: ZoroClient | None) -> dict[str, Any]:
    """Add a review card to an already verified T-03 answer. Return outcome for private traces."""
    comparison = result["comparison_result"]
    answer = view["answer"]
    citations = {citation.n: citation for citation in answer.citations
                 if citation.document_version == version and citation.document_id == document_key
                 and citation.highlight_block_ids}
    targets = {t["target_id"]: t for t in (comparison.get("spec") or {}).get("targets", [])}
    values = {value["target_id"]: value for value in comparison.get("verified_values", [])}
    by_year = {}
    by_target = view.get("value_citations", {})
    for target_id, target in targets.items():
        value = values.get(target_id)
        if value is None or target["document_version"] != version:
            continue
        anchor = (value.get("anchors") or {}).get("value") or {}
        page = (anchor.get("source_locator") or {}).get("pdf_page")
        refs = [n for n in by_target.get(target_id, []) if (citation := citations.get(n)) and citation.page == page
                and citation.chunk_id == anchor.get("chunk_id") and anchor.get("block_id") in citation.highlight_block_ids
                and citation.quote == (anchor.get("text") or "")[:EXCERPT_CHARS]]
        amount = _value_in_unit(value, request.unit)
        if refs and amount is not None:
            by_year[target["period"]["value"]] = (amount, refs)

    operations = {item["operation"]: item for item in comparison.get("calculations", [])}
    zero_base = (comparison.get("outcome") == "partial_calculation"
                 and operations.get("percent_change", {}).get("reason") == "baseline_zero"
                 and operations.get("difference", {}).get("status") == "computed")
    confirmed = view["status"] == "complete" and comparison.get("outcome") == "comparison_confirmed"
    if (not (confirmed or zero_base)
            or set(by_year) != set(request.years) or len(targets) != 2
            or any(not change["matches"] for change in comparison.get("reported_changes", []))):
        answer.notices.append(AnswerNotice(code="decision_withheld",
            text="원문 비교와 인용을 모두 확인한 뒤 대안을 검토할 수 있어요. 대안 추천을 보류했어요."))
        if view["status"] == "complete":
            view["status"] = "partial"
        return {"status": "withheld", "reason": "evidence_unconfirmed"}

    if zero_base:
        answer.notices[:] = [notice for notice in answer.notices if notice.code != "comparison_withheld"]
        answer.notices.append(AnswerNotice(code="decision_zero_baseline",
            text="기준 연도 금액이 0이어서 증감률은 계산할 수 없어요. 차액과 금액 조건은 확인했어요."))
        view["notice"] = answer.notices[-1].text

    items = []
    allowed, candidate_state = candidates({year: by_year[year][0] for year in request.years}, request)
    for (action, index, label), scenario in zip(SCENARIOS, candidate_state):
        amount, refs = by_year[request.years[index]]
        delta, eligible, year = Decimal(scenario["difference_from_bound"]), scenario["eligible"], scenario["year"]
        status = "충족" if eligible else "미충족"
        detail = f"{year}년 수준을 적용하는 가정이에요. {_display(amount)}{request.unit}, 조건 {status}."
        if delta:
            direction = "높음" if delta > 0 else "낮음"
            detail += f" 기준값보다 {_display(abs(delta))}{request.unit} {direction}."
        else:
            detail += " 기준값과 같아요."
        items.append(ChecklistItem(label=label, verdict="met" if eligible else "not_met", detail=detail, cite=refs))
    bound_word = next(word for word, op in OPERATORS.items() if op == request.operator)
    limit = f"{_display(request.limit)}{request.unit} {bound_word}"
    answer.blocks.append(ChecklistBlock(summary=f"차년도 가정 · {limit}", items=items))

    trace: dict[str, Any] = {"status": "scored", "model": client.model if client else None,
                            "revision": client.revision if client else None,
                            "offered_actions": list(allowed)}
    extra = []
    try:
        decision = decide(client, model_state(request, candidate_state), allowed)
        message = NEXT_STEP[decision.action]
        trace.update(action=decision.action, decided_by=decision.decided_by, probabilities=decision.probabilities,
                     input_tokens=decision.input_tokens, low_confidence=decision.low_confidence)
        if decision.decided_by == "rule":
            trace.update(status="rule", model=None, revision=None)
            extra.append(AnswerNotice(code="decision_rule",
                text="조건을 충족하는 예산 수준 가정이 없어 세부 내역 요청을 먼저 안내해요."))
        elif decision.low_confidence:
            options = ", ".join(LABELS[action] for action in allowed)
            extra.append(AnswerNotice(code="decision_low_confidence",
                text=f"추천 근거가 약해요. 검토 후보({options})를 위 조건 검토 결과와 함께 비교해 주세요."))
    except ZoroError as exc:
        message = "다음 검토 제안을 불러오지 못했어요. 위의 조건 검토 결과는 확인할 수 있어요."
        trace.update(status="withheld", reason="model_unavailable", detail=str(exc))
        view["status"] = "partial"
    answer.notices.append(AnswerNotice(code="decision_next_action", text=message))
    answer.notices.extend(extra)
    answer.notices.append(AnswerNotice(code="decision_unknown_impact",
        text="차년도 금액은 입력한 가정이에요. 문서에서 차년도 확정액이나 운영 효과를 확인한 것은 아니에요."))
    view["summary"] += " " + message
    return trace
