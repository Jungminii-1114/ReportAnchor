"""Issue #96: retrieval profiles, grounding and unit-safe comparison."""
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

from rag.contracts import ComparisonConstraint, DraftClaim, Verdict
from rag.nodes._source_amounts import verify_source_amount
from rag.nodes._table_evidence import (
    direct_table_values, find_explicit_total, find_row_value, table_year_rows,
    verify_explicit_table_row, verify_explicit_table_total,
)
from rag.nodes.check_comparability import _scope_relation
from rag.nodes.verify_grounding import VerifyGroundingNode
from rag.retrieval.query_expansion import NEUTRAL, PUBLIC_BUDGET, SynonymProfile, expand_query
from test_comparative_analysis import BASE, COMP, check, shared_check, spec
from test_table_evidence import evidence


class ProfileTests(unittest.TestCase):
    def test_default_preserves_expansion_order_and_omits_existing_terms(self):
        question = "R&D 예산 사업비 인건비 집행률 출연금"
        expected = question + " 편성 재원 총사업비 인력비 보수 급여 집행실적 집행액 정부출연금 연구개발"
        with patch.dict(os.environ):
            os.environ.pop("REPORTANCHOR_SYNONYM_PROFILE", None)
            self.assertEqual(expand_query(question), expected)
            self.assertEqual(expand_query(question, PUBLIC_BUDGET), expected)

    def test_explicit_and_configured_profiles(self):
        question = "예산 R&D"
        self.assertIsNone(expand_query(question, NEUTRAL))
        with patch.dict(os.environ, REPORTANCHOR_SYNONYM_PROFILE="neutral"):
            self.assertIsNone(expand_query(question))
            custom = SynonymProfile("custom", {"R&D": ("research",)})
            self.assertEqual(expand_query(question, custom), question + " research")

    def test_single_and_batch_examples_are_domain_neutral(self):
        for batch in (False, True):
            prompt = VerifyGroundingNode._messages({}, {}, batch=batch)[0]["content"]
            self.assertIn("규정에 따른 절차 준수로 신뢰도를 높인다", prompt)
            self.assertIn("규정에 맞게 절차를 지켜 신뢰도를 높인다", prompt)
            self.assertNotIn("예산", prompt)


def year_table(unit):
    return evidence(("❍ 현황", 1), (f"(단위: {unit})", 1), ("구분", 1),
                    ("2024년\n2025년\n증감", 1), ("신청\n10\n12\n2", 1))


def verify(statement, *items):
    return verify_source_amount(DraftClaim("c", statement, ["chunk"]), list(items))


class DeclaredUnitTests(unittest.TestCase):
    def test_original_values_and_units_are_bound_without_won_conversion(self):
        for unit in ("USD", "US$", "%", "명", "건", "일", "개"):
            with self.subTest(unit=unit):
                item = year_table(unit)
                self.assertEqual(find_row_value(2025, "현황 신청", [item]), [("12", unit)])
                self.assertEqual(verify(f"2025년 현황 신청은 12{unit}이다.", item).verdict, Verdict.SUPPORTED)
                self.assertEqual(verify("2025년 현황 신청은 12원이다.", item).verdict, Verdict.INSUFFICIENT)
                self.assertIsNone(verify_explicit_table_row("2025년 현황 신청 금액은 12원이다.", item))
                self.assertIsNone(verify_explicit_table_row("2024년 대비 2025년 현황 신청 증감액은 2원이다.", item))
                self.assertEqual(direct_table_values("2025년 현황 신청은 얼마야?", [item]), [])
                self.assertEqual(direct_table_values("현황 신청은 2024년과 2025년에 각각 얼마이고 얼마나 늘었어?", [item]), [])

    def test_won_scales_are_exact(self):
        for unit, scale in (("원", 1), ("천원", 1000), ("백만원", 1000000), ("억원", 100000000)):
            with self.subTest(unit=unit):
                item = year_table(unit)
                claim = f"2025년 현황 신청 금액은 {12 * scale:,}원이다."
                self.assertTrue(verify_explicit_table_row(claim, item)[0])
                self.assertEqual(verify(claim, item).verdict, Verdict.SUPPORTED)

    def test_incompatible_or_ambiguous_units_are_withheld(self):
        self.assertEqual(verify("2025년 현황 신청은 12명이다.", year_table("건")).verdict, Verdict.INSUFFICIENT)
        mixed = verify("2025년 현황 신청은 12원이다.", year_table("원"), year_table("일"))
        self.assertEqual(mixed.verdict, Verdict.INSUFFICIENT)
        for unit in ("명/일", "USD, 원", "개월", "%p"):
            self.assertEqual(table_year_rows(year_table(unit)), [])

    def test_non_money_total_does_not_enter_currency_checks(self):
        item = evidence(("(단위: 건)", 1), ("구분\n금액", 1), ("2024년 신청(A)\n10", 1),
                        ("합계(B)\n2", 1), ("2025년 신청(A+B)\n12", 1))
        self.assertIsNone(find_explicit_total("2025", "신청", [item]))
        claim = "2025년 신청 총액은 12원입니다."
        self.assertIsNone(verify_explicit_table_total(claim, item))
        self.assertEqual(verify(claim, item).verdict, Verdict.INSUFFICIENT)

    def test_comparison_keeps_units_and_rejects_dimension_changes(self):
        for unit in ("USD", "US$", "%", "명", "건", "일", "개"):
            with self.subTest(unit=unit):
                table = (f"(단위: {unit})\n| 구분 | 2024년 | 2025년 |\n"
                         "|---|---|---|\n| 경상운영비 | 10 | 12 |")
                report = shared_check(table)
                self.assertEqual(report.comparability, "comparable")
                self.assertEqual(report.conversion_plan.target_unit, unit)
                self.assertEqual([c.factor_decimal_str for c in report.conversion_plan.conversions], ["1", "1"])
        for first, second in (("명", "건"), ("일", "개"), ("%", "원"), ("US$", "원")):
            with self.subTest(first=first, second=second):
                _, result = check(BASE.replace("백만원", first), COMP.replace("백만원", second))
                self.assertIsNone(result.data.conversion_plan)
                self.assertIn("UNIT_INCOMPATIBLE", [issue.code for issue in result.data.incomparability_reasons])

    def test_table_unit_cannot_override_a_conflicting_column_or_hide_a_ratio(self):
        for declaration, column in (("원", "(명)"), ("명/일", ""), ("USD, 원", ""), ("", "(개) (건)")):
            with self.subTest(declaration=declaration, column=column):
                table = (f"(단위: {declaration})\n| 구분 | 2024년 {column} | 2025년 {column} |\n"
                         "|---|---|---|\n| 경상운영비 | 10 | 12 |")
                report = shared_check(table)
                self.assertEqual(report.comparability, "insufficient_evidence")
                self.assertIsNone(report.conversion_plan)
        _, result = check(BASE.replace("백만원", "명/일"), COMP.replace("백만원", "명"))
        self.assertIsNone(result.data.conversion_plan)

    def test_requested_won_output_cannot_convert_counts_or_dollars(self):
        definition = replace(spec().data.spec, constraints=[ComparisonConstraint("unit", "원")])
        for unit in ("개", "US$"):
            with self.subTest(unit=unit):
                _, result = check(BASE.replace("백만원", unit), COMP.replace("백만원", unit), definition=definition)
                self.assertIsNone(result.data.conversion_plan)
                self.assertIn("OUTPUT_UNIT_INCOMPATIBLE", [issue.code for issue in result.data.incomparability_reasons])

    def test_unknown_or_compound_column_unit_cannot_inherit_days(self):
        for column in ("2024년 (시간)", "2024년 (명/일)", "2024년 (일/건)", "2024년 (일) (시간)",
                       "2024년 （시간）", "2024년 (일)/건", "2024년 시간"):
            with self.subTest(column=column):
                table = (f"단위: 일\n| 구분 | {column} | 2025년 (일) |\n"
                         "|---|---|---|\n| 경상운영비 | 10 | 12 |")
                report = shared_check(table)
                self.assertEqual(report.comparability, "insufficient_evidence")
                self.assertIsNone(report.conversion_plan)
                self.assertIsNone(report.target_extractions[0].raw_unit)
                self.assertEqual(report.target_extractions[1].raw_unit, "일")

    def test_hour_annotation_blocks_day_comparison(self):
        table = ("단위: 일 (시간 기준)\n| 구분 | 2024년 | 2025년 |\n"
                 "|---|---|---|\n| 경상운영비 | 10 | 12 |")
        report = shared_check(table)
        self.assertEqual(report.comparability, "insufficient_evidence")
        self.assertIsNone(report.conversion_plan)
        self.assertIn("VALUE_OR_HEADER_UNCONFIRMED", [issue.code for issue in report.insufficiency_reasons])

    def test_eur_annotation_blocks_won_comparison(self):
        table = ("단위: 백만원 (EUR 기준)\n| 구분 | 2024년 | 2025년 |\n"
                 "|---|---|---|\n| 경상운영비 | 10 | 12 |")
        report = shared_check(table)
        self.assertEqual(report.comparability, "insufficient_evidence")
        self.assertIsNone(report.conversion_plan)
        self.assertIn("VALUE_OR_HEADER_UNCONFIRMED", [issue.code for issue in report.insufficiency_reasons])

    def test_unit_annotations_distinguish_explanations_from_competing_units(self):
        table = "{}\n| 구분 | 2024년 | 2025년 |\n|---|---|---|\n| 경상운영비 | 10 | 12 |"
        cases = (
            ("단위: 백만원 (VAT 포함)", "백만원"),
            ("단위: 백만원 (유로화 기준)", None),
            ("단위: 백만원 (eur 기준)", None),
            ("단위: 백만원 (EUR 기준)", None),
            ("단위: 백만원 (부가세 포함)", "백만원"),
            ("단위: 백만원 (VAT 미포함)", "백만원"),
            ("단위: 백만원 (GDP 대비)", None),
            ("단위: 백만원 (세금 제외)", "백만원"),
            ("단위: 백만원 (ＥｕＲ 기준)", None),
            ("단위: 백만원 (유로 기준)", None),
            ("단위: 백만원 (유로화로 환산)", None),
            ("단위: 백만원 (Euro 기준)", None),
            ("단위: 백만원 (usd 기준)", None),
            ("단위: 백만원 (엔화 기준)", None),
            ("단위: 백만원 (Cny 기준)", None),
            ("단위: 일 (시간 기준)", None),
            ("단위: 개 (KG 기준)", None),
            ("단위: 일 (휴일 제외)", "일"),
            ("단위: USD (VAT 포함)", "USD"),
            ("단위: 백만원 (USD기준 환산)", None),
            ("단위: 백만원 (NZD 기준)", None),
            ("단위: 백만원 (XYZ 표시)", None),
            ("단위: 백만원 (기타 설명)", None),
            ("단위: 백만원 (전년대비 금액)", None),
            ("단위: 백만원 (VAT 포함 기준)", None),
            ("단위: 백만원 (환산 금액 포함)", None),
            ("단위: 백만원 (USD기준 포함)", None),
            ("단위: 백만원 (ＮＺＤ 제외)", None),
            ("단위: 백만원 (유로화 포함)", None),
            ("단위: 백만원 (달러환산액 제외)", None),
            ("단위: 백만원 (유 로 화 별도)", None),
            ("단위: 일 (시간 제외)", None),
            ("단위: 백만원 (포함 금액)", None),
            ("단위: 백만원 (VAT 별도)", "백만원"),
            ("단위: 백만원 (부가세 포함 금액)", "백만원"),
            ("단위: 백만원 (배송비 제외금액)", "백만원"),
            ("단위: 백만원 (기타 수수료 미포함)", "백만원"),
            ("단위: 백만원 (원천세 제외)", "백만원"),
            ("단위: 백만원 (지원금 포함)", "백만원"),
            ("단위: 백만원 (엔 제외)", None),
            ("단위: 백만원 (달러금액 별도)", None),
        )
        for declaration, expected_unit in cases:
            with self.subTest(declaration=declaration):
                report = shared_check(table.format(declaration))
                if expected_unit is None:
                    self.assertEqual(report.comparability, "insufficient_evidence")
                    self.assertIsNone(report.conversion_plan)
                else:
                    self.assertEqual(report.comparability, "comparable")
                    self.assertEqual(report.conversion_plan.target_unit, expected_unit)
                    for record in report.target_extractions:
                        self.assertEqual(record.raw_unit, expected_unit)
                        self.assertEqual(record.anchors["unit"].text, declaration)

    def test_annotated_won_declaration_preserves_the_unit_and_source(self):
        table = "{}\n| 구분 | 2024년 | 2025년 |\n|---|---|---|\n| 경상운영비 | 10 | 12 |"
        declaration = "단위: 백만원 (부가세 포함)"
        report = shared_check(table.format(declaration))
        self.assertEqual(report.comparability, "comparable")
        self.assertEqual(report.conversion_plan.target_unit, "백만원")
        for record in report.target_extractions:
            self.assertEqual(record.raw_unit, "백만원")
            self.assertEqual(record.anchors["unit"].text, declaration)

        for invalid in ("단위: 백만원 (원)", "단위: 백만원 (USD 기준)", "단위: 백만원/일 (부가세 포함)",
                        "단위: 백만원 (원/일)", "(단위: 백만원) / 일", "단위: 백만원 (부가세 포함), USD"):
            with self.subTest(declaration=invalid):
                report = shared_check(table.format(invalid))
                self.assertEqual(report.comparability, "insufficient_evidence")
                self.assertIsNone(report.conversion_plan)
        columns = table.replace("2024년", "2024년 (백만원)").replace("2025년", "2025년 (백만원)")
        self.assertIsNone(shared_check(columns.format("단위: 백만원/일")).conversion_plan)


class AccountingAxesTests(unittest.TestCase):
    def test_generic_request_accepts_specific_kinds_but_mixed_evidence_is_uncertain(self):
        definition = replace(spec().data.spec, constraints=[ComparisonConstraint("value_nature", "예산")])
        for label, canonical in (("당초예산", "본예산"), ("수정예산", "추경"), ("추가경정예산", "추경"),
                                 ("정부안", "정부안"), ("요구안", "요구안")):
            with self.subTest(label=label):
                left = BASE.replace("본예산", label)
                _, result = check(left, COMP.replace("본예산", canonical), definition=definition)
                self.assertEqual(result.data.comparability, "comparable")
                self.assertEqual(result.data.target_extractions[0].value_nature, canonical)
                _, mixed = check(left, COMP.replace("본예산", "예산"))
                self.assertEqual(mixed.data.comparability, "insufficient_evidence")
        self.assertEqual(check(BASE, COMP.replace("본예산", "추경"))[1].outcome, "not_comparable")

    def test_aggregation_mismatch_requires_the_same_axis(self):
        self.assertEqual(_scope_relation("지출 계획", "지출예산"), "same")
        self.assertEqual(_scope_relation("지출", "수입"), "different")
        self.assertEqual(_scope_relation("연결 기준", "별도"), "different")
        self.assertEqual(_scope_relation("기관 전체 합계", "부서 A"), "different")
        self.assertEqual(_scope_relation("기관 전체", "연결"), "unknown")
