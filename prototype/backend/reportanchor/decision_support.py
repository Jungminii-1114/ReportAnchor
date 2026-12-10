"""Budget decision pilot. The engine and exact arithmetic own every fact and bound."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Iterable

from rag.contracts import ComparisonPeriod, ComparisonSpec, ComparisonTarget, is_search_only, is_table_figure_layer
from rag.llm.zoro import ZoroClient, ZoroError

from .public_view import (EXCERPT_CHARS, AnswerNotice, AnswerSegment, ChecklistBlock, ChecklistItem, Citation,
                          ParagraphBlock)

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
# 필수 지출 문구는 모델 후보 문장과 사용자 안내(next_step)·라벨 시트가 함께 쓴다. 항목 이름을 넣고, 비목마다
# 틀릴 수 있는 예시(인건비·임차료 등)는 넣지 않는다. 계약·법정 의무는 어느 비목에서도 줄이기 어려운 지출의 공통 성격이다.
ESSENTIAL_FLOOR = "{metric} 가운데 줄이거나 미룰 수 없는 필수 지출(이미 맺은 계약, 법정·의무 지출 등) 내역"
# 다음에 확인할 정보(Zoro-1의 선택지): increase_reason · essential_floor · reducible_items · increase_basis.
# 어느 예산 수준 가정을 볼지(초점)는 코드가 조건 검사로 정한다. 모델에 보내는 후보 문장은 candidate_text()가
# 사용자 안내·라벨 시트와 같은 문장(사례의 금액 포함)으로 만든다. 라벨러가 본 문장과 모델이 본 문장이 다르면
# 같은 기준으로 채점할 수 없다(2026-12-09: 일반 설명문만 받은 모델이 '조금만 줄이면 되는' 사례를 놓쳤다).
INFO_LABELS = {"increase_reason": "증감 사유", "essential_floor": "필수 지출 내역",
               "reducible_items": "조정 가능 비용 항목", "increase_basis": "증액 근거와 재원"}
INFO_LABELS_STATED = {**INFO_LABELS, "increase_reason": "문서에 적힌 사유의 항목별 금액"}
# 보류는 모델이 고르는 행동이 아니다. 근거·질문·상태·모델 문제를 코드가 아래 사유로 기록하고 안내한다.
HOLD_REASONS = ("evidence_unconfirmed", "request_incomplete", "state_changed")
# 모델 판단이 약한 기준(초안). 라벨 세트로 다시 맞춘다. 해당하면 제안을 보이되 근거가 약하다고 알린다.
LOW_CONFIDENCE_TOP = 0.5
LOW_CONFIDENCE_MARGIN = 0.1
NEUTRAL_IDS = "abc"  # 모델에 보내는 후보 이름. 최대 후보 수만큼 있다.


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


DECISION_QUESTION = ("확인된 예산 조건과 검토 초점에서 다음 결정을 위해 가장 먼저 확인할 정보를 하나 고르세요. "
                     "운영 효과와 예산 변동 사유는 문서에서 아직 확인되지 않았습니다.")
# 문서에 사유가 적혀 있으면 질문도 그렇게 말한다. 예전에는 늘 '사유 미확인'이라고 해 상태(stated)와 어긋났다.
DECISION_QUESTION_STATED = ("확인된 예산 조건과 검토 초점에서 다음 결정을 위해 가장 먼저 확인할 정보를 하나 고르세요. "
                            "예산 변동 사유는 문서에 적혀 있지만 항목별 금액은 확인되지 않았고, "
                            "운영 효과는 아직 확인되지 않았습니다.")


def decision_question(state: dict[str, Any]) -> str:
    stated = state.get("document_context", {}).get("change_reason", {}).get("status") == "stated"
    return DECISION_QUESTION_STATED if stated else DECISION_QUESTION
SCENARIOS = (("maintain", 1, "최근 예산 수준 유지안"), ("freeze", 0, "기준 연도 예산 수준 동결안"))
SCENARIO_LABELS = {action: label for action, _, label in SCENARIOS}


MAX_REASON_CHARS = 200
REASON_LINE = re.compile(r"^(?P<sign>[+△▲-]?)\s*(?P<number>\d{1,3}(?:,\d{3})+|\d+)\s*[∘∙·•○◦]\s*(?P<reason>\S.*?)\s*$")
DECREASE_SIGNS = ("△", "▲", "-")


@dataclass(frozen=True)
class StatedReason:
    text: str  # 원문 블록의 정확한 부분 문자열. parts가 있으면 각 하위 행의 '이름: 사유'를 이어 붙인 글
    page: int
    block_id: str
    start: int
    end: int
    # 사유가 하위 행에만 있을 때 각 행의 사유(각각 원문의 정확한 부분 문자열). 위 위치는 첫 행의 것이다.
    parts: tuple["StatedReason", ...] = ()
    label: str = ""  # 하위 행의 이름(예: '일반정규직')


def find_stated_reason(blocks: Iterable[dict[str, Any]], metric: str, earlier: Decimal,
                       later: Decimal) -> StatedReason | None:
    """Read the change reason written on the same table row as the two compared values.

    A row qualifies when its first line is the metric, it holds both values as their own lines, and a line starts
    with the change amount (sign included) followed by a bullet: '경상운영비 / 4,532 / 4,566 / 34 ∘ 사유'.
    Unapproved (review_required) blocks and ambiguous rows are ignored; nothing is inferred.
    """
    change = later - earlier
    if change == 0:
        return None
    metric_key = re.sub(r"\s+", "", metric)
    wanted = {_display(earlier), _display(later)}
    found: dict[str, StatedReason] = {}
    for block in blocks:
        text = block.get("text") or ""
        if block.get("review_required") or is_table_figure_layer(block) or is_search_only(block) or not text:
            continue
        lines, offset = [], 0
        for raw in text.splitlines(keepends=True):
            lines.append((raw.rstrip("\r\n"), offset))
            offset += len(raw)
        values = [line.strip() for line, _ in lines if line.strip()]
        if not values or re.sub(r"\s+", "", values[0]) != metric_key or not wanted <= set(values):
            continue
        for line, start in lines:
            match = REASON_LINE.match(line.strip())
            if not match or Decimal(match["number"].replace(",", "")) != abs(change):
                continue
            if (change > 0) != (match["sign"] not in DECREASE_SIGNS):
                continue
            reason = match["reason"]
            if len(reason) > MAX_REASON_CHARS:
                continue
            begin = start + line.index(reason)
            found.setdefault(reason, StatedReason(reason, block["pdf_page"], block["block_id"], begin,
                                                  begin + len(reason)))
    if found:
        return next(iter(found.values())) if len(found) == 1 else None
    return _sub_row_reason(blocks, metric_key, earlier, later)


TOTAL_LABELS = {"합계", "계", "총계"}
SECTION_MARK = re.compile(r"^[❍○◦□■▢\uf000]")
# 조달 재원·수입 표의 하위 행은 '어디서 왔는지'이지 증감 사유가 아니다.
FUNDING_SECTION = re.compile(r"재원|수입")


@dataclass(frozen=True)
class _Row:
    block: dict[str, Any]
    label: str
    earlier: Decimal
    later: Decimal
    change: Decimal
    reason: StatedReason | None


def _amount(text: str) -> Decimal | None:
    match = re.fullmatch(r"([+△▲-]?)\s*(\d{1,3}(?:,\d{3})+|\d+)", text.strip())
    if not match:
        return None
    value = Decimal(match[2].replace(",", ""))
    return -value if match[1] in DECREASE_SIGNS else value


def _table_row(block: dict[str, Any]) -> _Row | None:
    """'이름 / 기준값 / 비교값 / 변동[ ∘ 사유]' 네 줄짜리 표 행. 승인 전 블록은 행으로 보지 않는다."""
    text = block.get("text") or ""
    if block.get("review_required") or not text:
        return None
    lines, offset = [], 0
    for raw in text.splitlines(keepends=True):
        if raw.strip():
            lines.append((raw.rstrip("\r\n"), offset))
        offset += len(raw)
    if len(lines) != 4:
        return None
    earlier, later = _amount(lines[1][0]), _amount(lines[2][0])
    line, start = lines[3]
    match = REASON_LINE.match(line.strip())
    change = _amount(f"{match['sign']}{match['number']}") if match else _amount(line)
    if earlier is None or later is None or change is None or later - earlier != change:
        return None
    reason = None
    if match and len(match["reason"]) <= MAX_REASON_CHARS:
        begin = start + line.index(match["reason"])
        reason = StatedReason(match["reason"], block["pdf_page"], block["block_id"], begin, begin + len(match["reason"]))
    return _Row(block, re.sub(r"\s+", "", lines[0][0]), earlier, later, change, reason)


def _sub_row_reason(blocks: Iterable[dict[str, Any]], metric_key: str, earlier: Decimal,
                    later: Decimal) -> StatedReason | None:
    """Read reasons written only on the sub-rows of the metric's table: '일반정규직 +880 ∘ 사유', '무기계약직 +206 ∘ 사유'.

    A table is a run of consecutive row blocks. It qualifies when one row is its total (named '합계' or the metric)
    holding both values, and every other row states a reason and the rows add up exactly to both values. A '합계'
    row is the metric's only if a block before the table on the same page names the metric with both values.
    Tables under a funding-source heading are skipped; two qualifying tables are ambiguous, so nothing is read.
    """
    blocks = list(blocks)
    wanted = (_display(earlier), _display(later))
    found = []
    index = 0
    while index < len(blocks):
        run = []
        while index < len(blocks) and (row := _table_row(blocks[index])):
            run.append(row)
            index += 1
        start = index - len(run)
        index += 0 if run else 1
        totals = [row for row in run if row.label in TOTAL_LABELS | {metric_key}
                  and (row.earlier, row.later) == (earlier, later) and row.reason is None]
        if len(totals) != 1 or len(run) < 3:
            continue
        subs = [row for row in run if row is not totals[0]]
        if (any(row.reason is None for row in subs) or sum(row.earlier for row in subs) != earlier
                or sum(row.later for row in subs) != later):
            continue
        before = blocks[:start]
        heading = next((re.sub(r"\s+", "", b.get("text") or "") for b in reversed(before)
                        if SECTION_MARK.match((b.get("text") or "").strip())), "")
        if FUNDING_SECTION.search(heading):
            continue
        page = totals[0].block["pdf_page"]
        named = any(b.get("pdf_page") == page and not b.get("review_required")
                    and metric_key in re.sub(r"\s+", "", b.get("text") or "")
                    and all(value in (b.get("text") or "") for value in wanted) for b in before)
        if totals[0].label != metric_key and not named:
            continue
        found.append(tuple(replace(row.reason, label=row.label) for row in subs))
    if len(found) != 1:
        return None
    parts = found[0]
    text = " · ".join(f"{part.label}: {part.text}" for part in parts)
    first = parts[0]
    return StatedReason(text, first.page, first.block_id, first.start, first.end, parts=parts)


@dataclass(frozen=True)
class Options:
    """Code-checked facts for one request: which assumption to focus on and which information to offer."""
    allowed: dict[str, str]
    scenarios: list[dict[str, Any]]
    # maintain · freeze: 그 가정 하나만 충족 · both_ample / both_tight: 둘 다 충족(여유가 변동폭 이상 / 미만)
    # cut: 상한 초과 · raise: 하한 미달
    focus: str
    change: Decimal  # 비교 연도 사이 변동(나중 연도 - 기준 연도)
    gap: Decimal | None  # 충족하지 못한 가정 중 기준값에 가장 가까운 차이
    slack: Decimal | None = None  # 둘 다 충족할 때 기준값에 더 가까운 가정의 여유
    closest: str | None = None  # 그 가정의 id
    reason: StatedReason | None = None  # 문서에 적힌 변동 사유(인용 확인됨)


def candidates(amounts: dict[int, Decimal], request: BudgetRequest,
               reason: StatedReason | None = None) -> Options:
    """Shared with the offline baseline so both measure the same options."""
    scenarios = []
    for action, index, _ in SCENARIOS:
        year = request.years[index]
        delta = amounts[year] - request.limit
        scenarios.append({"id": action, "year": year, "budget_assumption": str(amounts[year]),
                          "difference_from_bound": str(delta), "eligible": _eligible(delta, request.operator)})
    eligible = [scenario["id"] for scenario in scenarios if scenario["eligible"]]
    upper = request.operator in ("<=", "<")
    change = amounts[request.years[1]] - amounts[request.years[0]]
    slack = closest = None
    if len(eligible) == 2:
        # 조건이 두 안을 가르지 못한다. 현행 예산안(유지안)을 기준선으로 두고 증감 사유를 먼저 확인한다.
        # 기준값에 더 가까운 가정의 여유가 변동폭보다 작으면 빠듯하다고 알리고, 상한이면 여유를 만들 정보도 연다.
        near = min(scenarios, key=lambda scenario: abs(Decimal(scenario["difference_from_bound"])))
        slack, closest = abs(Decimal(near["difference_from_bound"])), near["id"]
        if slack >= abs(change):
            focus, offered = "both_ample", ["increase_reason"]
        else:
            # 여유를 만들 정보는 상한에서 현행 예산안(유지안)이 빠듯할 때만 의미가 있다.
            room = upper and closest == "maintain"
            focus, offered = "both_tight", ["increase_reason", "reducible_items"] if room else ["increase_reason"]
    elif eligible:
        focus = eligible[0]
        offered = ["increase_reason", "essential_floor", "reducible_items"] if upper else ["increase_reason"]
    else:
        focus, offered = ("cut", ["essential_floor", "reducible_items"]) if upper else ("raise", ["increase_basis"])
    if change == 0:
        offered = [info for info in offered if info != "increase_reason"]
    assert len(offered) <= MAX_CANDIDATES
    gaps = [abs(Decimal(scenario["difference_from_bound"])) for scenario in scenarios if not scenario["eligible"]]
    options = Options(dict.fromkeys(offered, ""), scenarios, focus, change, min(gaps) if gaps else None,
                      slack, closest, reason)
    return replace(options, allowed={info: candidate_text(info, options, request) for info in offered})


def candidate_text(info: str, options: Options, request: BudgetRequest) -> str:
    """The candidate as the user and the labelers read it: next_step() without its lead-in."""
    message = next_step(info, options, request)
    return message.split(" — ", 1)[1] if " — " in message else message


def next_step(info: str | None, options: Options, request: BudgetRequest) -> str:
    unit = request.unit
    if options.focus in SCENARIO_LABELS:
        lead = f"{SCENARIO_LABELS[options.focus]}이 조건을 충족해요. 이 안을 검토하려면"
    elif info is None:  # 두 연도 금액이 같고 조건을 충족
        return "두 연도 예산이 같고 조건을 충족해요. 현행 수준을 그대로 검토할 수 있어요."
    elif options.focus == "both_ample":
        lead = ("두 예산 수준 가정이 모두 조건을 충족해 조건이 선택을 가르지 않아요. "
                "현행 예산안(최근 예산 수준 유지안)을 기준으로 검토하되,")
    elif options.focus == "both_tight":
        room = (f"여유가 {_display(options.slack)}{unit}뿐이에요" if options.slack
                else "여유가 없어요")
        lead = (f"두 예산 수준 가정이 모두 조건을 충족하지만 {SCENARIO_LABELS[options.closest]}은 기준값까지 "
                f"{room}. 두 안을 모두 열어 두고,")
    elif options.focus == "cut":
        lead = "두 예산 수준 가정 모두 기준값을 넘어 추가 절감이 필요해요. 절감 가능성을 보려면"
    else:
        lead = "두 예산 수준 가정 모두 하한에 못 미쳐 증액이 필요해요. 증액 가능성을 보려면"
    word = "증가분" if options.change > 0 else "감소분"
    rising = options.change > 0
    levels = {s["id"]: f"{_display(Decimal(s['budget_assumption']))}{unit}" for s in options.scenarios}
    # 한 가정만 충족하면 '줄일 대상'은 충족하지 못한 다른 가정이다.
    other = next((s["id"] for s in options.scenarios if not s["eligible"]), None)
    if options.gap:
        gap = f"{_display(options.gap)}{unit}"
        trim = (f"{SCENARIO_LABELS[other]}을 기준값까지 {gap} 줄일 수 있는지"
                if options.focus in SCENARIO_LABELS and other else f"기준값을 넘는 {gap}을 줄일 수 있는지")
        add = f"하한까지 부족한 {gap}을 늘릴 수 있는지"
    else:  # '미만'·'초과'에서 기준값과 같은 금액
        trim = add = "기준값과 같은 금액을 조건 안으로 조정할 수 있는지"
    floor = (f"{SCENARIO_LABELS[options.focus]}({levels[options.focus]})에서도"
             if options.focus in SCENARIO_LABELS else "현행 예산안 수준에서도")
    amount = f"{_display(abs(options.change))}{unit}"
    if info == "increase_reason" and options.reason:
        stated = options.reason.text if len(options.reason.text) <= 60 else options.reason.text[:59] + "…"
        target = {"both_ample": "현행 예산안이 타당한지", "maintain": "현행 예산안이 타당한지",
                  "both_tight": "유지안과 동결안 중 어느 쪽이 타당한지"}.get(options.focus, "동결안이 실행 가능한지")
        part = "줄이기 어려운 비용" if rising else "다음 해에도 이어지는 감소 요인"
        return (f"{lead} 먼저 이 정보를 요청해 보세요 — 문서에 적힌 {word[:2]} 사유(‘{stated}’)의 항목별 금액. "
                f"{word} {amount} 가운데 {part}이 얼마인지 알면 {target} 판단할 수 있어요.")
    # 증가는 꼭 필요한 비용인지, 감소는 일시적 요인(이월금 등)인지가 판단을 가른다.
    cause = "증가가 꼭 필요한 비용 때문인지" if rising else "감소 요인이 다음 해에도 이어지는지"
    ask, why = {
        "increase_reason": (f"{request.years[1]}년 {word} {amount}이 어떤 항목에서 왜 생겼는지",
                            (f"{cause} 확인하면 현행 예산안이 타당한지 판단할 수 있어요." if options.focus == "both_ample"
                             else f"{cause}에 따라 유지안과 동결안 중 어느 쪽이 타당한지 달라져요."
                             if options.focus == "both_tight" else f"{cause} 확인하면 이 안이 타당한지 판단할 수 있어요.")),
        "essential_floor": (ESSENTIAL_FLOOR.format(metric=request.metric),
                            "기준값까지 줄여도 필수 운영이 가능한지 판단하는 근거가 돼요." if options.focus == "cut"
                            else f"{floor} 필수 운영이 가능한지 판단하는 근거가 돼요."),
        "reducible_items": ("줄이거나 미룰 수 있는 비용 항목과 금액",
                            "현행 예산안을 택해도 기준값까지 여유를 만들 수 있는지 판단하는 근거가 돼요."
                            if options.focus == "both_tight" else f"{trim} 판단하는 근거가 돼요."),
        "increase_basis": ("하한을 맞추는 데 필요한 추가 소요의 근거와 재원", f"{add} 판단하는 근거가 돼요."),
    }[info]
    return f"{lead} 먼저 이 정보를 요청해 보세요 — {ask}. {why}"


@dataclass(frozen=True)
class Decision:
    action: str | None  # 확인할 정보. 후보가 없으면(두 연도 금액이 같고 모두 충족) None
    decided_by: str  # "rule": 후보가 하나 이하라 모델을 부르지 않음 · "model": Zoro-1이 고름
    probabilities: dict[str, float] | None = None
    input_tokens: int | None = None

    @property
    def low_confidence(self) -> bool:
        if self.decided_by != "model" or not self.probabilities:
            return False
        ranked = sorted(self.probabilities.values(), reverse=True) + [0.0]
        return ranked[0] < LOW_CONFIDENCE_TOP or ranked[0] - ranked[1] < LOW_CONFIDENCE_MARGIN


# 현행 예산안이 기준값을 넘는 폭이 두 연도 변동폭의 절반보다 작으면 '조금만 줄이면 되는' 경우로 본다.
# 2026-12-09 LLM 라벨(Codex·Gemini)에서 라벨러들은 이런 사례에서 줄이거나 미룰 항목부터 물었다. 절반은 이 26건을
# 보고 정한 값이라 새 문서에서 다시 확인해야 한다(docs/zoro-pilot-implementation.md).
SMALL_GAP_SHARE = Decimal("0.5")


def rule_order(options: Options) -> list[str]:
    """All offered information in the rule's order: rule_choice() first, the rest in the order they were offered."""
    first = rule_choice(options)
    return [first, *(info for info in options.allowed if info != first)] if first else []


MARKS = "①②③④"


def checklist(order: list[str], options: Options, request: BudgetRequest) -> tuple[str, str]:
    """(notice, summary) listing every candidate. 2026-12-09 검증에서 '먼저 물을 정보 하나'는 라벨러끼리도
    절반만 일치해, 하나를 추천하지 않고 후보 전체를 함께 안내한다. 순서는 규칙 순서지만 우선순위로 내세우지 않는다."""
    if len(order) <= 1:
        message = next_step(order[0] if order else None, options, request)
        return message, message
    lead = next_step(order[0], options, request).split(" 먼저 이 정보를 요청해 보세요 — ", 1)[0]
    items = " ".join(f"{MARKS[n]} {candidate_text(info, options, request)}" for n, info in enumerate(order))
    labels = INFO_LABELS_STATED if options.reason else INFO_LABELS
    notice = f"{lead} 다음 정보를 함께 요청해 보세요(어느 것을 먼저 볼지는 상황에 따라 달라요). {items}"
    summary = f"{lead} 다음 정보를 함께 요청해 보세요: {', '.join(labels[info] for info in order)}."
    return notice, summary


def rule_choice(options: Options) -> str | None:
    """Pick what to confirm next from the code-checked facts alone (the budget pilot no longer calls a model).

    - 두 안 모두 상한 초과(cut): 가까운 안의 초과폭이 작으면 줄일 항목, 아니면 필수 지출부터.
    - 동결안만 충족(freeze): 현행(유지)안의 초과폭이 작으면 줄일 항목. 아니면 문서에 사유가 있으면 필수 지출,
      없으면 사유부터.
    - 둘 다 충족하지만 빠듯함(both_tight): 증감 사유(적혀 있으면 그 항목별 금액)부터.
    - 그 밖(유지안만 충족, 둘 다 넉넉, 하한 미달): 사유가 있으면 필수 지출, 없으면 사유부터.
    후보에 없는 정보는 건너뛰고 다음 순서로 간다.
    """
    offered = options.allowed
    if len(offered) <= 1:
        return next(iter(offered), None)
    small = options.gap is not None and options.gap < abs(options.change) * SMALL_GAP_SHARE
    default = ("essential_floor", "increase_reason") if options.reason else ("increase_reason", "essential_floor")
    order = {
        "cut": ("reducible_items", "essential_floor") if small else ("essential_floor", "reducible_items"),
        "freeze": ("reducible_items", *default) if small else (*default, "reducible_items"),
        "both_tight": ("increase_reason", "reducible_items"),
    }.get(options.focus, (*default, "reducible_items", "increase_basis"))
    return next(info for info in (*order, *offered) if info in offered)


def decide(client: ZoroClient | None, state: dict[str, Any], allowed: dict[str, str]) -> Decision:
    """Pick what to confirm next. One candidate or none needs no model; otherwise Zoro-1 chooses."""
    if len(allowed) <= 1:
        return Decision(next(iter(allowed), None), "rule")
    if client is None:
        raise ZoroError("not_configured")
    # 후보 ID는 중립 이름(a·b·c)으로 보낸다. 설명적 ID('essential_floor' 등)가 설명문과 별개로 선택을 끌어당기는
    # 것을 확인했다(docs/zoro-order-check-20261209.md). 응답은 원래 ID로 되돌린다.
    names = dict(zip(NEUTRAL_IDS, allowed))
    choice = client.choose(state, decision_question(state), {name: allowed[info] for name, info in names.items()})
    return Decision(names[choice.action], "model", {names[name]: p for name, p in choice.probabilities.items()},
                    choice.input_tokens)


def model_state(request: BudgetRequest, options: Options) -> dict[str, Any]:
    return {"metric": request.metric, "unit": request.unit, "operator": request.operator,
            "user_bound": str(request.limit), "scenarios": options.scenarios, "focus": options.focus,
            "change_between_years": str(options.change),
            # 문서에서 인용으로 확인한 사실만 넣는다. 필수 비용 내역은 아직 읽지 않는다.
            "document_context": {
                "change_reason": ({"status": "stated", "text": options.reason.text, "page": options.reason.page}
                                  if options.reason else {"status": "unknown"}),
                "essential_costs": {"status": "unknown"}},
            "operational_impact": "unknown"}


def _stated_reason(request: BudgetRequest, raw: dict[int, tuple[Decimal, str, int]],
                   page_blocks: Callable[[int], list[dict[str, Any]]] | None,
                   chunk_for_block: Callable[[str], str | None] | None) -> tuple[StatedReason, list[str]] | None:
    """Find the reason on the pages of the cited values; keep it only if a chunk can cite its block."""
    if page_blocks is None or chunk_for_block is None or set(raw) != set(request.years):
        return None
    (earlier, unit, _), (later, later_unit, _) = raw[request.years[0]], raw[request.years[1]]
    if unit != later_unit:
        return None
    pages = dict.fromkeys(page for _, _, page in raw.values() if page)
    blocks = [block for page in pages for block in page_blocks(page)]
    stated = find_stated_reason(blocks, request.metric, earlier, later)
    if not stated:
        return None
    chunks = [chunk_for_block(part.block_id) for part in stated.parts or (stated,)]
    return (stated, chunks) if all(chunks) else None


def _cite(citations: list[Citation], stated: StatedReason, chunk_id: str, document_key: str, version: str) -> int:
    for citation in citations:
        if (citation.chunk_id == chunk_id and citation.page == stated.page and citation.quote == stated.text[:EXCERPT_CHARS]
                and stated.block_id in citation.highlight_block_ids):
            return citation.n
    title = next((citation.title for citation in citations if citation.document_id == document_key), "")
    n = max((citation.n for citation in citations), default=0) + 1
    citations.append(Citation(n=n, document_id=document_key, document_version=version, title=title,
                              chunk_id=chunk_id, page=stated.page, quote=stated.text[:EXCERPT_CHARS],
                              highlight_block_ids=[stated.block_id]))
    return n


def reported_change_mismatch(changes: Iterable[dict]) -> bool:
    """원문 증감 수치가 계산과 실제로 다른지. 마지막 자리 1 차이(반올림·절사)는 불일치로 보지 않는다(이슈 #59)."""
    return any(not change["matches"] and not change.get("rounding_only") for change in changes)


def augment(result: dict[str, Any], view: dict[str, Any], request: BudgetRequest, version: str,
            document_key: str, page_blocks: Callable[[int], list[dict[str, Any]]] | None = None,
            chunk_for_block: Callable[[str], str | None] | None = None) -> dict[str, Any]:
    """Add a review card to an already verified T-03 answer. Return outcome for private traces."""
    comparison = result["comparison_result"]
    answer = view["answer"]
    citations = {citation.n: citation for citation in answer.citations
                 if citation.document_version == version and citation.document_id == document_key
                 and citation.highlight_block_ids}
    targets = {t["target_id"]: t for t in (comparison.get("spec") or {}).get("targets", [])}
    values = {value["target_id"]: value for value in comparison.get("verified_values", [])}
    by_year = {}
    raw: dict[int, tuple[Decimal, str, int]] = {}  # 원문 단위 값·단위·쪽(같은 줄의 변동 사유 찾기용)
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
            try:
                raw[target["period"]["value"]] = (Decimal(value["parsed_decimal_str"]), value.get("raw_unit"), page)
            except (KeyError, TypeError, InvalidOperation):
                pass

    operations = {item["operation"]: item for item in comparison.get("calculations", [])}
    zero_base = (comparison.get("outcome") == "partial_calculation"
                 and operations.get("percent_change", {}).get("reason") == "baseline_zero"
                 and operations.get("difference", {}).get("status") == "computed")
    confirmed = view["status"] == "complete" and comparison.get("outcome") == "comparison_confirmed"
    if (not (confirmed or zero_base)
            or set(by_year) != set(request.years) or len(targets) != 2
            or reported_change_mismatch(comparison.get("reported_changes", []))):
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

    reason = _stated_reason(request, raw, page_blocks, chunk_for_block)
    items = []
    options = candidates({year: by_year[year][0] for year in request.years}, request, reason[0] if reason else None)
    allowed = options.allowed
    for (action, index, label), scenario in zip(SCENARIOS, options.scenarios):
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
    if reason:
        stated, chunk_ids = reason
        word = "증가" if options.change > 0 else "감소"
        if stated.parts:
            # 하위 행마다 따로 인용한다. 이어 붙인 글은 원문에 그대로 있는 문장이 아니기 때문이다.
            segments = [AnswerSegment(text=f"문서에 적힌 {request.years[1]}년 {word} 사유(하위 항목별):", cite=[])]
            for part, chunk_id in zip(stated.parts, chunk_ids):
                n = _cite(answer.citations, part, chunk_id, document_key, version)
                segments.append(AnswerSegment(text=f" {part.label} ‘{part.text}’", cite=[n]))
            answer.blocks.append(ParagraphBlock(segments=segments))
        else:
            n = _cite(answer.citations, stated, chunk_ids[0], document_key, version)
            answer.blocks.append(ParagraphBlock(segments=[AnswerSegment(
                text=f"문서에 적힌 {request.years[1]}년 {word} 사유: ‘{stated.text}’", cite=[n])]))

    # 2026-12-09부터 확인할 정보는 규칙(rule_choice)이 정한다. Zoro-1은 LLM 라벨 대비 단순 규칙보다 낫지 않았다
    # (docs/zoro-pilot-implementation.md). decide()와 모델 경로는 오프라인 평가 스크립트용으로만 남긴다.
    # 확인할 정보 후보는 규칙이 정하고 모두 함께 보여 준다. 하나만 고르는 규칙은 2026-12-09 검증 세트에서
    # 합격선에 못 미쳤다(docs/zoro-labels-heldout/RESULTS.md). rule_choice()는 목록의 순서에만 쓴다.
    order = rule_order(options)
    message, summary = checklist(order, options, request)
    trace: dict[str, Any] = {"status": "rule", "decided_by": "rule", "action": order[0] if order else None,
                             "order": order, "focus": options.focus, "offered_actions": list(allowed),
                             "change_reason": "stated" if reason else "unknown"}
    answer.notices.append(AnswerNotice(code="decision_next_action", text=message))
    answer.notices.append(AnswerNotice(code="decision_rule",
        text="확인할 정보 후보는 조건 검사 결과에 따라 코드 규칙으로 정했어요."))
    answer.notices.append(AnswerNotice(code="decision_unknown_impact",
        text="차년도 금액은 입력한 가정이에요. 문서에서 차년도 확정액이나 운영 효과를 확인한 것은 아니에요."))
    view["summary"] += " " + summary
    return trace
