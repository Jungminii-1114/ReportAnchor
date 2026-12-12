"""T-02 수치 조건의 실제값을 원문에서 찾아 코드로 비교한다. 모호하면 판정하지 않는다."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re

from rag.contracts import (
    ComparisonPeriod, ComparisonSpec, ComparisonTarget, Criterion, CriterionCondition, CriterionVerdict,
    EvidenceItem,
)
from rag.nodes._table_evidence import find_row_value, find_explicit_total
from rag.nodes.check_comparability import _PARTICLE, _UNIT_PATTERN, _UNITS, _collect_candidates

_COMPARATOR = re.compile(r"\s*(?:을|를|보다)?\s*(이상|이하|초과|미만|넘|웃돌|밑돌|크|많|높|작|적|낮)")
_SYMBOL = re.compile(r"(?:>=|<=|≥|≤|>|<)\s*\d")
_THRESHOLD = re.compile(r"(?<![\d,.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*([가-힣A-Za-z%]*)")
_YEAR = re.compile(r"(?<![\d,.])((?:19|20)\d{2})\s*년(?:도)?")
_UNIT_AT = re.compile(r"(" + _UNIT_PATTERN + r")(?![A-Za-z%])")
_LOOSE_NUMERIC = re.compile(
    r"\d[\d,.]*\s*(?:[십백천만억조]*\s*(?:원|달러)|[억조%]|명|건)|"
    r"\d[\d,.]*\s*[가-힣A-Za-z%]{0,6}\s*(?:이상|이하|초과|미만)")
_EXPLICIT_LIMIT = re.compile(
    rf"(?:19|20)\d{{2}}\s*년(?:도)?\s+[가-힣A-Za-z·][가-힣A-Za-z· ]{{0,80}}?"
    rf"\s+(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?\s*(?:{_UNIT_PATTERN})"
    r"\s*(?:을|를)?\s*(?:이상|이하|초과|미만)(?:이어야\s*한다|이여야\s*한다|이다|해야\s*한다)?[.]?"
)
_FLAT_CONNECTOR = re.compile(r"(?:(?<=이상)|(?<=이하)|(?<=초과)|(?<=미만))((?:이)?고|(?:이)?거나)\s+")
_OBLIGATION = re.compile(r"(?:여야|어야|아야|해야|돼야|되어야)\s*(?:한다|합니다|함|하며|하고)?[.]?\s*$")


_LIMIT_UNIT = "|".join(re.escape(unit).replace("백만", r"백\s*만\s*").replace("억", r"억\s*")
                       for unit in sorted(_UNITS, key=len, reverse=True))
_NATURAL_LIMIT = re.compile(
    rf"(?P<subject>[^0-9,!?;:\n]{{1,90}}?)\s*(?:(?P<bound>최소|최대)\s*)?"
    rf"(?P<number>(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)\s*(?P<unit>{_LIMIT_UNIT})"
    r"\s*(?P<tail>[^0-9\n]{0,30})"
)
_THRESHOLD_TAIL = {
    "이상": r"이상(?:이어야|이여야|이다|해야)?",
    "이하": r"이하(?:여야|이어야|이다|해야)?",
    "초과": r"(?:초과(?:해야|여야|이어야|이다)?)|(?:(?:을|를)?\s*(?:넘어야|웃돌아야))|(?:보다\s*(?:커야|많아야|높아야))",
    "미만": r"(?:미만(?:이어야|이다)?)|(?:(?:을|를)?\s*밑돌아야)|(?:보다\s*(?:작아야|적어야|낮아야))",
}
_TAIL_END = r"\s*(?:한다|합니다|함|됩니다|돼야\s*한다)?\s*[.]?"
_BOUND_END = re.compile(r"(?:은|는|이|가)?\s*(?:이어야|여야|되어야|이어야\s*한다|이다)?" + _TAIL_END)


def _natural_limit(text: str, fallback_years=()):
    """Read a complete, literal threshold without accepting extra claims or joined clauses."""
    years = {int(year) for year in _YEAR.findall(text)} or set(fallback_years)
    if len(years) > 1:
        return None
    subject = re.sub(r"\(\s*((?:19|20)\d{2}\s*년(?:도)?)\s*\)", r"\1", text.strip())
    subject = _YEAR.sub(" ", subject).strip()
    match = _NATURAL_LIMIT.fullmatch(subject)
    if not match:
        return None
    metric = re.sub(r"(?:은|는|이|가|의)\s*$", "", match["subject"].strip()).strip()
    metric = re.sub(r"\s*(?:총액|금액)$", "", metric).strip()
    if not re.fullmatch(r"[가-힣A-Za-z·][가-힣A-Za-z· ]{0,80}", metric) or re.search(
        r"(?:그리고|또는|및|[거나고]\s*최소)$", metric
    ):
        return None
    tail = match["tail"].strip()
    comparator = next((op for op, pattern in _THRESHOLD_TAIL.items()
                       if re.fullmatch(r"(?:을|를)?\s*(?:" + pattern + ")" + _TAIL_END, tail)), None)
    if match["bound"]:
        bound = "이상" if match["bound"] == "최소" else "이하"
        if comparator is None and _BOUND_END.fullmatch(tail):
            comparator = bound
        if comparator != bound:
            return None
    if comparator is None:
        return None
    return (next(iter(years), None), metric, Fraction(match["number"].replace(",", "")),
            "".join(match["unit"].split()), comparator)


@dataclass(frozen=True)
class NumericComparison:
    """verdict가 None이면 수치 조건이지만 실제값을 한 개로 확정하지 못했다."""
    verdict: CriterionVerdict | None
    fact: str | None
    reason: str
    source_value: str | None = None
    table_source: tuple[str, int, int] | None = None


def explicit_numeric_limits(original: str) -> tuple[str, list[str]] | None:
    """Return exact input substrings for a flat set of unambiguous numeric conditions."""
    segments = _FLAT_CONNECTOR.split(original.strip())
    limits, connectors = segments[::2], segments[1::2]
    if len(limits) > 8 or any(not _EXPLICIT_LIMIT.fullmatch(limit) and
                              (not (parsed := _natural_limit(limit)) or parsed[0] is None)
                              for limit in limits):
        return None
    operators = {"all" if connector.endswith("고") else "any" for connector in connectors}
    if len(operators) > 1:
        return None
    return next(iter(operators), "all"), limits


def restates_requirement(claim_text: str, criterion: Criterion, condition: CriterionCondition) -> bool:
    """모델이 원문 사실 대신 기준 문장을 되풀이했는지 확인한다."""
    def plain(value):
        return re.sub(r"[\s.,·]", "", value)
    claim = plain(claim_text)
    return (claim in {plain(condition.text), plain(condition.source_quote), plain(criterion.original_text)}
            or bool(_OBLIGATION.search(claim_text.strip())))


def _parse(condition: CriterionCondition, criterion: Criterion):
    """(연도, 지표, 기준값, 단위, 비교) / None(수치 조건 아님) / False(수치 조건이나 해석 불가)"""
    text = condition.text
    if parsed := _natural_limit(text, (int(year) for year in _YEAR.findall(criterion.original_text))):
        return parsed
    found = []
    for match in _THRESHOLD.finditer(text):
        unit = _UNIT_AT.match(text, match.end(2) if match[2] else match.end(1))
        start = match.end(2) if match[2] else match.end(1)
        spaced = re.compile(r"\s*(" + _UNIT_PATTERN + r")(?![A-Za-z%])").match(text, start)
        unit = unit or spaced
        comparator = _COMPARATOR.match(text, unit.end() if unit else start)
        if comparator:
            found.append((match, unit, comparator))
    if not found:
        # '3년 이상'·'>= 10'·'최소 5,000백만원'도 수치 조건이므로 모델 판정만으로 확정하지 않는다.
        return False if _LOOSE_NUMERIC.search(text) or _SYMBOL.search(text) else None
    if len(found) != 1 or found[0][1] is None or found[0][2][1] not in ("이상", "이하", "초과", "미만"):
        return False
    match, unit, comparator = found[0]
    years = {int(y) for y in _YEAR.findall(text)} or {int(y) for y in _YEAR.findall(criterion.original_text)}
    if len(years) > 1:
        return False
    metric = _YEAR.sub(" ", text[:match.start()])
    metric = re.sub(r"(?:은|는|이|가|의)\s*$", "", metric.strip()).strip()
    metric = re.sub(r"\s*(?:총액|금액)$", "", metric).strip()
    if not metric:
        return False
    limit = Fraction((match[1].replace(",", "")) + (match[2] or ""))
    return (next(iter(years), None), metric, limit, unit[1], comparator[1])


def _actual_values(year, metric, unit, items: list[EvidenceItem]):
    items = [item for item in items if not item.search_only]
    dimension = _UNITS[unit][0]
    values = {}

    def add(amount, source_unit, raw=None):
        if source_unit not in _UNITS:
            return  # 환산 규칙이 없는 칸 단위(kg 등)는 기준 금액과 비교하지 않는다.
        source_dimension, power = _UNITS[source_unit]
        if source_dimension == dimension:
            number = Fraction(amount.replace(",", "").replace("−", "-"))
            raw = raw or amount
            values.setdefault(number * 10 ** power, raw if raw.endswith(source_unit) else raw + source_unit)

    if year is None:
        label = r"[ \t]*".join(map(re.escape, "".join(metric.split())))
        pattern = re.compile(r"(?<![\w])" + label + r"[ \t]*(?:은|는|이|가|:|：)?[ \t]*"
                             r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(" + _UNIT_PATTERN + r")(?:$|[\s.,;)]|" + _PARTICLE + ")")
        for item in items:
            for amount, source_unit in pattern.findall(item.context_text):
                add(amount, "".join(source_unit.split()))
        return values, None
    target = ComparisonTarget("target_001", ComparisonPeriod(f"{year}년", year), "doc", "version")
    other = ComparisonTarget("target_002", ComparisonPeriod(f"{year - 1}년", year - 1), "doc", "version")
    spec = ComparisonSpec("criterion", metric, metric, [target, other], [], None, None, [])
    for candidate in _collect_candidates(target, spec, items):
        extraction = candidate.extraction
        if extraction.raw_unit:
            add(extraction.parsed_decimal_str, extraction.raw_unit, extraction.raw_value_text)
    total = find_explicit_total(str(year), metric, items)
    if total is not None:
        add(total.amount, total.unit)
    for row in find_row_value(year, metric, items):
        add(*row)
    return values, total


def compare_condition(criterion: Criterion, condition: CriterionCondition,
                      items: list[EvidenceItem]) -> NumericComparison | None:
    """수치 조건이 아니면 None. 인용한 근거 안에서 실제값이 하나일 때만 비교한다."""
    parsed = _parse(condition, criterion)
    if parsed is None:
        return None
    if parsed is False:
        return NumericComparison(None, None, "수치 조건을 코드로 해석할 수 없어 판정을 보류했다.")
    year, metric, limit, unit, comparator = parsed
    values, total = _actual_values(year, metric, unit, items)
    if len(values) != 1:
        reason = "인용한 근거에서 실제값을 확인하지 못해" if not values else "인용한 근거에 서로 다른 값이 있어"
        return NumericComparison(None, None, reason + " 수치 판정을 보류했다.")
    actual, shown = next(iter(values.items()))
    limit *= 10 ** _UNITS[unit][1]
    met = {"이상": actual >= limit, "이하": actual <= limit,
           "초과": actual > limit, "미만": actual < limit}[comparator]
    subject = f"{year}년 {metric}" if year is not None else metric
    particle = "은" if (ord(metric[-1]) - 0xAC00) % 28 and "가" <= metric[-1] <= "힣" else "는"
    table_source = None
    if total and total.context_range and _UNITS.get(total.unit, (None,))[0] == _UNITS[unit][0]:
        table_source = (total.chunk_id, *total.context_range)
    return NumericComparison(CriterionVerdict.MET if met else CriterionVerdict.NOT_MET,
                             f"{subject}{particle} {shown}이다.", f"원문 값 {shown}을 기준과 코드로 비교했다.",
                             shown, table_source)
