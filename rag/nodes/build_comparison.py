"""N-09 · N-08의 확인값과 환산 계획으로 산술 결과와 원문 값 주장을 구성한다."""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import re

from rag.contracts import (
    ComparabilityReport, ComparisonCalculation, ComparisonClaim, ComparisonFinding,
    ComparisonSpec, ComparisonValue, ConversionPlan, DocumentRef, NodeResult,
    ReportedComparisonChange, StepDiagnostic, TargetExtraction, UnitConversion,
)
from rag.nodes._criteria_support import failure, text
from rag.nodes._source_amounts import _SCALE, _decimal as parse_money_number, _money, find_reported_changes
from rag.nodes.define_comparison import validate_spec

_DECIMAL_TEXT = re.compile(r"[+-]?\d+(?:\.\d+)?\Z")
_APPROX_PRECISION = 28


def _decimal(value: str) -> Decimal:
    if not isinstance(value, str) or len(value) > 96 or not _DECIMAL_TEXT.fullmatch(value):
        raise ValueError("유효한 10진 문자열이 필요합니다.")
    return Decimal(value)


def _validate_result(spec, result):
    if (not isinstance(result, NodeResult) or result.status != "success"
            or not isinstance(result.data, ComparabilityReport) or result.data.request_ref != spec.request_ref):
        raise ValueError("N-08의 정상 결과가 필요합니다.")
    report = result.data
    expected = {"comparable": None, "not_comparable": "not_comparable",
                "insufficient_evidence": "insufficient_evidence"}
    if report.comparability not in expected or result.outcome != expected[report.comparability]:
        raise ValueError("N-08의 상태와 판정이 다릅니다.")
    if (not isinstance(report.incomparability_reasons, list) or not isinstance(report.insufficiency_reasons, list)
            or (report.comparability == "comparable" and
                (report.incomparability_reasons or report.insufficiency_reasons))
            or (report.comparability == "not_comparable" and not report.incomparability_reasons)
            or (report.comparability == "insufficient_evidence" and
                (report.incomparability_reasons or not report.insufficiency_reasons))):
        raise ValueError("N-08 판정과 사유가 일치하지 않습니다.")
    targets = {t.target_id: t for t in spec.targets}
    values = {}
    if not isinstance(report.target_extractions, list) or len(report.target_extractions) != 2:
        raise ValueError("대상별 추출 결과가 2개 필요합니다.")
    for record in report.target_extractions:
        if (not isinstance(record, TargetExtraction) or record.target_id not in targets
                or record.target_id in values or record.extraction_status not in ("extracted", "unresolved")
                or not isinstance(record.evidence_refs, list)
                or not isinstance(record.anchors, dict)):
            raise ValueError("추출 결과의 대상 연결이 올바르지 않습니다.")
        if record.extraction_status == "extracted":
            _decimal(record.parsed_decimal_str)
            if (not text(record.raw_value_text) or not text(record.period_label)
                    or not text(record.metric_label)
                    or record.resolved_period != targets[record.target_id].period.value
                    or not record.evidence_refs or any(not text(ref) for ref in record.evidence_refs)
                    or len(set(record.evidence_refs)) != len(record.evidence_refs)):
                raise ValueError("확인된 값에는 기간·수치·근거 연결이 필요합니다.")
        elif (record.raw_value_text is not None or record.parsed_decimal_str is not None
              or record.evidence_refs or report.comparability == "comparable"):
            raise ValueError("미확인 값은 계산에 포함할 수 없습니다.")
        values[record.target_id] = record
    plan = report.conversion_plan
    if report.comparability != "comparable" or not spec.operations:
        if plan is not None:
            raise ValueError("계산이 없는 판정에 환산 계획이 포함됐습니다.")
        return report, values, {}
    if (not isinstance(plan, ConversionPlan) or not text(plan.target_unit)
            or not isinstance(plan.conversions, list) or len(plan.conversions) != 2):
        raise ValueError("계산에는 두 대상의 환산 계획이 필요합니다.")
    conversions = {}
    for entry in plan.conversions:
        if (not isinstance(entry, UnitConversion) or entry.target_id not in values
                or entry.target_id in conversions or not text(entry.from_unit)
                or entry.from_unit != values[entry.target_id].raw_unit or not text(entry.rule_ref)
                or _decimal(entry.factor_decimal_str) <= 0):
            raise ValueError("단위 환산 계획이 올바르지 않습니다.")
        conversions[entry.target_id] = entry
    return report, values, conversions


def _decimal_string(value: Decimal) -> str:
    if not value:
        return "0"
    result = format(value, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def _fixed_int(value, scale):
    sign = "-" if value < 0 else ""
    digits = str(abs(value)).zfill(scale + 1)
    return sign + (digits[:-scale] + "." + digits[-scale:] if scale else digits)


def _rounded(value: Fraction, scale: int):
    quotient, remainder = divmod(abs(value.numerator) * (10 ** scale), value.denominator)
    if remainder * 2 >= value.denominator:
        quotient += 1
    return _fixed_int(-quotient if value < 0 else quotient, scale)


def _terminating(value: Fraction):
    denominator = value.denominator
    powers = []
    for factor in (2, 5):
        power = 0
        while denominator % factor == 0:
            denominator //= factor
            power += 1
        powers.append(power)
    if denominator != 1:
        return None
    scale = max(powers)
    return _fixed_int(value.numerator * (10 ** scale) // value.denominator, scale)


def claim_for_extraction(record):
    raw, unit = record.raw_value_text, record.raw_unit
    # 단위가 표 머리글에만 있는 값(숫자로 끝남)에만 단위를 붙인다. '45억 3,200만원'·'4,532 백만 원'은 그대로 쓴다.
    if unit and raw.rstrip(")")[-1:].isdigit():
        raw += unit
    label = record.metric_label
    final = ord(label[-1])
    particle = ("은" if (final - 0xAC00) % 28 else "는") if 0xAC00 <= final <= 0xD7A3 else "은(는)"
    extras = [v for v in (record.value_nature, record.aggregation_scope) if v != "unconfirmed"]
    qualifiers = f" ({', '.join(extras)})" if extras else ""
    return ComparisonClaim(f"claim_{record.target_id}", f"{record.period_label} {label}{particle} {raw}이다{qualifiers}.",
                           list(record.evidence_refs), record.target_id)


def _calculate(spec, values, unit, scale):
    baseline = spec.baseline_target_id
    other = next(t.target_id for t in spec.targets if t.target_id != baseline)
    base, comp = values[baseline], values[other]
    operands = [other, baseline]
    transition = ("negative_to_positive" if base < 0 < comp else
                  "positive_to_negative" if comp < 0 < base else None)
    delta = Fraction(comp) - Fraction(base)
    calculations = []
    for op in spec.operations:
        if op == "difference":
            result = _terminating(delta)
            display_unit = "%p" if unit == "%" else unit
            places = len(result.partition(".")[2])
            calculations.append(ComparisonCalculation(op, "computed", "difference_v1", operands,
                display_unit, exact_decimal_str=result, display_value=result, display_scale=places,
                rounding_mode="ROUND_HALF_UP", sign_transition=transition))
            continue
        if base <= 0:
            calculations.append(ComparisonCalculation(op, "not_applicable", "percent_change_v1", operands,
                "%", reason="baseline_zero" if base == 0 else "negative_baseline", sign_transition=transition))
            continue
        ratio = delta * 100 / Fraction(base)
        exact = _terminating(ratio)
        approx = None
        if exact is None:
            with localcontext() as ctx:
                ctx.prec = _APPROX_PRECISION
                approx = _decimal_string(Decimal(ratio.numerator) / Decimal(ratio.denominator))
        calculations.append(ComparisonCalculation(op, "computed", "percent_change_v1", operands, "%",
            exact_decimal_str=exact, exact_ratio=str(ratio) if exact is None else None,
            approx_decimal_str=approx, display_value=_rounded(ratio, scale), display_scale=scale,
            rounding_mode="ROUND_HALF_UP", sign_transition=transition))
    return calculations



def audit_reported_changes(spec, finding, source_blocks):
    """Match source annotations to verified operands at the printed precision."""
    baseline = spec.baseline_target_id
    if not finding.calculations or not baseline:
        return []
    targets = {target.target_id: target for target in spec.targets}
    amounts = {}
    for value in finding.target_values:
        if value.raw_unit not in _SCALE:
            return []
        amounts[value.target_id] = Fraction(value.parsed_decimal_str) * _SCALE[value.raw_unit]
    baseline_target = targets[baseline]
    other = next(target_id for target_id in targets if target_id != baseline)
    if baseline_target.period.value > targets[other].period.value:
        return []
    total_pair = tuple((targets[ref].period.value, amounts[ref]) for ref in (baseline, other))
    document = DocumentRef(baseline_target.document_id, baseline_target.document_version)
    computed_ops = {entry.operation for entry in finding.calculations if entry.status == "computed"}
    delta = amounts[other] - amounts[baseline]
    results = []
    for printed, source, indicated_sign in find_reported_changes(source_blocks, document, spec.metric, total_pair):
        rate = printed.endswith("%")
        operation = "percent_change" if rate else "difference"
        if operation not in computed_ops:
            continue
        if rate:
            reported = parse_money_number(printed[:-1])
            computed = delta * 100 / amounts[baseline]
            suffix = "%"
        else:
            suffix = next(unit for unit in sorted(_SCALE, key=len, reverse=True)
                          if printed.replace(" ", "").endswith(unit))
            reported = _money(printed.replace("△", "-")) / _SCALE[suffix]
            computed = delta / _SCALE[suffix]
        if printed[0].isdigit():
            reported *= indicated_sign
        number = re.match(r"[+−△-]?[\d,]+(?:\.\d+)?", printed).group()
        scale = len(number.partition(".")[2])
        rounded = _rounded(computed, scale)
        matches = Fraction(rounded) == reported
        rounding_only = not matches and abs(Fraction(rounded) - reported) == Fraction(1, 10 ** scale)
        results.append(ReportedComparisonChange(operation, printed, f"{rounded}{suffix}",
                                                matches, source, rounding_only))
    return results


class BuildComparisonNode:
    def __init__(self, *, percent_display_scale: int = 2):
        if type(percent_display_scale) is not int or not 0 <= percent_display_scale <= 12:
            raise ValueError("증감률 표시 자릿수는 0~12 사이 정수여야 합니다.")
        self.percent_display_scale = percent_display_scale

    def run(self, request_ref: str, spec: ComparisonSpec,
            comparability_result: NodeResult[ComparabilityReport]) -> NodeResult[ComparisonFinding]:
        try:
            validate_spec(spec, request_ref)
            report, records, conversions = _validate_result(spec, comparability_result)
        except (TypeError, ValueError, AttributeError):
            return failure("validate_input", "INVALID_COMPARISON_FINDING_INPUT", "추출 결과 또는 환산 계획을 확인하세요.")
        mode = ("values_only_hold" if report.comparability != "comparable"
                else "calculated" if conversions else "side_by_side")
        unit = report.conversion_plan.target_unit if conversions else None
        normalized = {}
        for target_id, entry in conversions.items():
            value = _decimal(records[target_id].parsed_decimal_str)
            factor = _decimal(entry.factor_decimal_str)
            with localcontext() as ctx:
                ctx.prec = len(value.as_tuple().digits) + len(factor.as_tuple().digits)
                normalized[target_id] = value * factor

        target_values, claims = [], []
        for target in spec.targets:
            record = records[target.target_id]
            claim = claim_for_extraction(record) if record.extraction_status == "extracted" else None
            if claim:
                claims.append(claim)
            target_values.append(ComparisonValue(target.target_id, record.raw_value_text, record.parsed_decimal_str,
                record.raw_unit, _decimal_string(normalized[target.target_id]) if conversions else None,
                unit, claim.claim_id if claim else None, list(record.evidence_refs), dict(record.anchors)))
        calculations, formula = [], None
        outcome = "values_only_hold" if mode == "values_only_hold" else None
        if conversions:
            base, other = sorted(spec.targets, key=lambda t: t.target_id != spec.baseline_target_id)
            formula = f"{other.period.value}년 − {base.period.value}년"
            calculations = _calculate(spec, normalized, unit, self.percent_display_scale)
            computed = sum(c.status == "computed" for c in calculations)
            if computed < len(calculations):
                outcome = "partial_calculation" if computed else "calculation_not_applicable"

        finding = ComparisonFinding(request_ref, mode, spec.metric, spec.baseline_target_id,
            spec.baseline_source, formula, target_values,
            [conversions[t.target_id] for t in spec.targets] if conversions else [],
            unit, calculations, claims)
        return NodeResult("success", finding, {
            "validate_input": StepDiagnostic("success"),
            "build_comparison": StepDiagnostic("success", count=len(calculations)),
        }, outcome)
