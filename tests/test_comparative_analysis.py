"""Regression coverage for T-03 definition, provenance, arithmetic and publication gates."""
from dataclasses import replace
import json
from pathlib import Path
import unittest
from urllib.error import URLError

from rag.contracts import (
    ComparisonConstraint, ComparisonTask, ContextExpansionConfig, ContextSpan, DocumentRef, EvidenceBundle, EvidenceItem,
    TargetBundle,
)
from rag.nodes.build_comparison import BuildComparisonNode
from rag.nodes.check_comparability import CheckComparabilityNode
from rag.nodes.define_comparison import DefineComparisonNode
from rag.nodes.get_source_context import build_chunk_lookup, load_block_lookup
from rag.retrieval.bm25 import BM25Retriever, load_chunks
from rag.workflows.comparative_analysis import ComparativeAnalysisWorkflow, search_text
import test_get_source_context as source_context_test
from test_get_source_context import block, chunk

METRIC = "경상운영비"
QUESTION = "2024년 대비 2025년 경상운영비 증가액과 증가율을 알려줘"
BASE = "2024년 경상운영비 (본예산, 기관 전체 합계) 4,532백만원"
COMP = "2025년 경상운영비 (본예산, 기관 전체 합계) 4,566백만원"
ROOT = Path(__file__).resolve().parents[1]


class Client:
    model, base_url, provider, api_key, timeout, num_ctx = (
        "mock", "http://127.0.0.1:11434", "local", None, 10, 16384)

    def __init__(self, *, slots=None, edit_picks=None, verdicts=None):
        self.slots = slots
        self.edit_picks = edit_picks
        self.verdicts = verdicts or {}
        self.calls = []
        self.system_prompts = {}

    def chat(self, messages, *, response_format=None):
        self.assert_schema(response_format)
        if "metric" in response_format["properties"]:
            self.calls.append("definition")
            self.system_prompts["definition"] = messages[0]["content"]
            result = {"operations": [], **self.slots} if self.slots is not None else {
                "metric": METRIC, "document_mentions": [], "constraints": [], "operations": [], "unsupported": []}
            return json.dumps(result, ensure_ascii=False)
        if "targets" in response_format["properties"]:
            self.calls.append("comparability")
            self.system_prompts["comparability"] = messages[0]["content"]
            targets = json.loads(messages[1]["content"])["targets"]
            picks = []
            for target in targets:
                first = next(iter(target["candidates"]), None)
                picks.append({"target_id": target["target_id"],
                              "candidate_id": first["candidate_id"] if first else None,
                              "raw_value_text": first["raw_value_text"] if first else None})
            if self.edit_picks:
                self.edit_picks(picks)
            return json.dumps({"targets": picks}, ensure_ascii=False)
        self.calls.append("grounding")
        claim = response_format["properties"]["claim_id"]["enum"][0]
        verdict = self.verdicts.get(claim, "supported")
        return json.dumps({"claim_id": claim, "verdict": verdict, "reason": "원문과 대조"})

    @staticmethod
    def assert_schema(schema):
        if not schema or schema.get("additionalProperties") is not False:
            raise AssertionError("structured JSON schema required")


def spec(question=QUESTION, client=None, **kwargs):
    task = ComparisonTask("test", question, kwargs.pop("document_scope", [DocumentRef("doc", "v1")]), **kwargs)
    return DefineComparisonNode(client or Client()).run(task)


def evidence(target, *texts):
    items = [EvidenceItem(f"{target.target_id}-c{i}", target.document_id, target.document_version,
                         i, text, [], False) for i, text in enumerate(texts, 1)]
    return TargetBundle(target.target_id, "retrieved", EvidenceBundle("test", items, "comparison-context-v1"))


def check(a, b, question=QUESTION, *, llm=None, definition=None):
    definition = definition if definition is not None else spec(question).data.spec
    t1, t2 = definition.targets
    candidates = [evidence(t, s) if isinstance(s, str) else TargetBundle(t.target_id, "no_candidates", None)
                  for t, s in ((t1, a), (t2, b))]
    return definition, CheckComparabilityNode(llm or Client()).run("test", definition, candidates)


class ComparisonNodeTests(unittest.TestCase):
    def test_definition_retains_input_order_and_resolves_explicit_denominator(self):
        result = spec("2025년은 2024년 대비 경상운영비가 몇 % 차이인가요?")
        self.assertIsNone(result.outcome)
        self.assertEqual([t.period.value for t in result.data.spec.targets], [2025, 2024])
        self.assertEqual(result.data.spec.operations, ["percent_change"])
        self.assertEqual(result.data.spec.baseline_target_id, "target_002")

    def test_rate_without_baseline_asks_but_absolute_difference_defaults(self):
        self.assertEqual(spec("2025년과 2024년 경상운영비 증감률").data.missing_fields, ["baseline_target"])
        delta = spec("2025년과 2024년 경상운영비 차이").data.spec
        self.assertEqual(delta.baseline_source, "default_earlier_period")
        self.assertEqual(delta.baseline_target_id, "target_002")
        self.assertIsNone(spec("2025년과 2024년 경상운영비 비교").data.spec.baseline_target_id)

    def test_relative_period_requires_explicit_anchor(self):
        self.assertIn("period", spec("작년 대비 올해 경상운영비 증감률").data.missing_fields)
        result = spec("2025년 전년 대비 경상운영비 증감률")
        self.assertEqual([t.period.value for t in result.data.spec.targets], [2025, 2024])
        self.assertEqual(result.data.spec.baseline_target_id, "target_002")
        explicit = spec("작년 대비 올해 경상운영비 증감률", reference_period=2025)
        self.assertEqual([t.period.value for t in explicit.data.spec.targets], [2024, 2025])

    def test_unsupported_precedes_clarification_and_scope_errors_win(self):
        no_metric = Client(slots={"metric": None, "document_mentions": [], "constraints": [], "unsupported": []})
        result = spec("2023년부터 2025년까지 왜 늘었나?", no_metric)
        self.assertEqual(result.outcome, "unsupported_comparison")
        self.assertEqual(result.data.missing_fields, ["metric"])
        self.assertIn("causal_analysis", result.data.unsupported_reasons)
        outside = Client(slots={"metric": METRIC, "document_mentions": ["other@v2"],
                                "constraints": [], "unsupported": []})
        result = spec(QUESTION + " other@v2", outside)
        self.assertEqual(result.diagnostics["bind_document"].error_code, "DOCUMENT_SCOPE_MISMATCH")

    def test_document_selection_and_no_model_call_for_empty_scope(self):
        llm = Client()
        self.assertEqual(spec(client=llm, document_scope=[]).status, "error")
        self.assertEqual(llm.calls, [])
        result = spec(document_scope=[DocumentRef("doc", "v1"), DocumentRef("other", "v1")])
        self.assertEqual(result.data.missing_fields, ["document"])

    def test_period_slots_do_not_become_document_mentions_or_constraints(self):
        llm = Client(slots={"metric": METRIC, "document_mentions": ["2024년", "2025년"],
            "constraints": [{"type": "value_nature", "value": year, "quote": year}
                            for year in ("2024년", "2025년")],
            "operations": [], "unsupported": []})
        result = spec(client=llm)
        self.assertIsNone(result.outcome)
        self.assertEqual(result.data.spec.constraints, [])
        self.assertEqual([t.period.value for t in result.data.spec.targets], [2024, 2025])

    def test_simple_comparison_recovers_missing_metric_and_explicit_unit(self):
        model = Client(slots={"metric": None, "document_mentions": [], "constraints": [], "unsupported": []})
        for question in ("2024년과 2025년 경상운영비 비교", "2024년과 2025년 경상운영비 금액을 나란히 보여줘."):
            with self.subTest(question):
                definition = spec(question, model).data.spec
                self.assertEqual((definition.metric, definition.operations), (METRIC, []))
        asked = "지출 예산 기준으로 2024년 대비 2025년 경상운영비 차액을 억원으로 알려줘."
        model.slots = {"metric": "지출 예산", "document_mentions": [], "unsupported": [],
                       "constraints": [{"type": "value_nature", "value": "억원", "quote": "억원으로"}]}
        definition = spec(asked, model).data.spec
        self.assertEqual((definition.metric, definition.operations), (METRIC, ["difference"]))
        self.assertEqual(definition.constraints, [ComparisonConstraint("unit", "억원"),
                                                  ComparisonConstraint("aggregation_scope", "지출")])

    def test_model_failure_is_execution_error(self):
        class Unavailable(Client):
            def chat(self, *args, **kwargs):
                raise URLError("offline")
        llm = Unavailable()
        self.assertEqual(spec(client=llm).diagnostics["extract_slots"].error_code, "MODEL_CONNECTION_ERROR")
        _, result = check(BASE, COMP, llm=llm)
        self.assertEqual(result.status, "error")
        self.assertIsNone(result.data)

    def test_kistep_format_and_exact_fraction(self):
        first_line = ("경상운영비 (본예산, 기관 전체 합계)\n"
                      "❍’24년 4,532백만원 ➡ ’25년 4,566백만원(+34백만원, +0.8% 증)")
        llm = Client()
        definition, checked = check(first_line, first_line, llm=llm)
        self.assertIsNone(checked.outcome)
        self.assertEqual(llm.calls, ["comparability"])
        result = BuildComparisonNode().run("test", definition, checked)
        self.assertEqual(result.data.formula_display, "2025년 − 2024년")
        difference, rate = result.data.calculations
        self.assertEqual(difference.exact_decimal_str, "34")
        self.assertEqual(rate.exact_ratio, "850/1133")
        self.assertEqual(rate.display_value, "0.75")
        self.assertNotIn("백만원백만원", result.data.claims_for_verification[1].claim_text)

    def test_two_digit_source_year_is_not_bound_to_requested_century(self):
        line = "경상운영비 (본예산, 기관 전체 합계)\n❍’24년 4,532백만원 ➡ ’25년 4,566백만원"
        _, result = check(line, line, "1924년 대비 1925년 경상운영비 증가액")
        self.assertTrue(all(x.extraction_status == "unresolved" for x in result.data.target_extractions))

    def test_none_to_grounding_when_no_evidence(self):
        llm = Client()
        definition, result = check(None, None, llm=llm)
        self.assertEqual(llm.calls, [])
        self.assertEqual(result.outcome, "insufficient_evidence")
        self.assertEqual(len(result.data.target_extractions), 2)
        finding = BuildComparisonNode().run("test", definition, result)
        self.assertEqual(finding.outcome, "values_only_hold")
        self.assertEqual(finding.data.claims_for_verification, [])

    def test_wrong_numeric_token_cannot_be_selected(self):
        for raw in ("34백만원", "△34", "14,566백만원"):
            llm = Client(edit_picks=lambda picks, raw=raw: picks[1].update(raw_value_text=raw))
            _, result = check(BASE, COMP, llm=llm)
            self.assertEqual(result.outcome, "insufficient_evidence")
            self.assertEqual(result.data.target_extractions[1].issue_reasons[0].code, "VALUE_TOKEN_MISMATCH")

    def test_cross_target_model_reference_is_execution_error(self):
        llm = Client(edit_picks=lambda p: p[1].update(candidate_id=p[0]["candidate_id"]))
        _, result = check(BASE, COMP, llm=llm)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.diagnostics["extract_candidates"].error_code, "EVIDENCE_SCOPE_MISMATCH")

    def test_duplicate_or_wrong_version_bundle_is_rejected_before_model(self):
        definition = spec().data.spec
        t1, t2 = definition.targets
        v2 = replace(t2, document_version="v2")
        for bundles in ([evidence(t1, BASE), evidence(t1, BASE)],
                        [evidence(t1, BASE), evidence(v2, COMP)]):
            llm = Client()
            result = CheckComparabilityNode(llm).run("test", definition, bundles)
            self.assertEqual(result.status, "error")
            self.assertEqual(llm.calls, [])

    def test_attested_sign_and_missing_sign_legend(self):
        dash = COMP.replace("4,566", "△34")
        _, allowed = check(BASE, dash + "\n주: △는 감소 표시")
        self.assertEqual(allowed.data.target_extractions[1].parsed_decimal_str, "-34")
        _, blocked = check(BASE, dash)
        self.assertEqual(blocked.data.target_extractions[1].extraction_status, "unresolved")

    def test_flattened_columns_are_not_inferred_but_markdown_headers_are_used(self):
        flat = "2024년 2025년 증감\n3. 경상운영비 4,532 4,566 34"
        _, held = check(flat, flat)
        self.assertEqual(held.outcome, "insufficient_evidence")
        self.assertTrue(all(x.extraction_status == "unresolved" for x in held.data.target_extractions))
        table = ("(단위: 백만원)\n| 지표 | 2024년 본예산 | 2025년 실적 | 증감 |\n"
                 "| --- | --- | --- | --- |\n| 경상운영비 | 4,532 | 4,566 | 34 |")
        _, result = check(table, table)
        self.assertEqual(result.outcome, "not_comparable")
        self.assertEqual([x.parsed_decimal_str for x in result.data.target_extractions], ["4532", "4566"])

    def test_known_scope_mismatch_outranks_unknown_status(self):
        second = COMP.replace("본예산, 기관 전체 합계", "부서 A")
        _, result = check(BASE, second)
        self.assertEqual(result.outcome, "not_comparable")
        self.assertIn("SCOPE_MISMATCH", [r.code for r in result.data.incomparability_reasons])
        self.assertIn("VALUE_NATURE_UNKNOWN", [r.code for r in result.data.insufficiency_reasons])

    def test_rate_rounding_conversion_and_zero_or_negative_baseline(self):
        for value, reason in (("0", "baseline_zero"), ("−100", "negative_baseline")):
            definition, checked = check(BASE.replace("4,532", value), COMP.replace("4,566백만원", "1.2억원"))
            result = BuildComparisonNode().run("test", definition, checked)
            self.assertEqual(result.outcome, "partial_calculation")
            self.assertEqual(result.data.target_values[1].converted_decimal_str, "120")
            self.assertEqual(result.data.calculations[1].reason, reason)
        definition, checked = check(BASE.replace("4,532", "2,000"), COMP.replace("4,566", "2,014.9"))
        result = BuildComparisonNode().run("test", definition, checked)
        self.assertEqual(result.data.calculations[1].exact_decimal_str, "0.745")
        self.assertEqual(result.data.calculations[1].display_value, "0.75")

    def test_build_rejects_missing_conversion_and_duplicate_targets(self):
        definition, checked = check(BASE, COMP)
        self.assertEqual(BuildComparisonNode().run("test", definition,
            replace(checked, data=replace(checked.data, conversion_plan=None))).status, "error")
        record = checked.data.target_extractions[0]
        self.assertEqual(BuildComparisonNode().run("test", definition, replace(checked, data=replace(
            checked.data, target_extractions=[record, record]))).status, "error")

    def test_explicit_baseline_is_not_reversed_by_year_suffix_or_modifiers(self):
        for question, year in (
            ("2025년도 대비 2024년도 경상운영비 차이", 2025),
            ("2025년 예산 대비 2024년 경상운영비 차이", 2025),
            ("2025년 경상운영비 대비 2024년 경상운영비 차이", 2025),
            ("2025년 예산을 기준으로 2024년 경상운영비 차이", 2025),
            ("2025년에서 2024년을 뺀 경상운영비 차이", 2024),
            ("2025년 경상운영비에서 2024년 경상운영비를 뺀 차이", 2024),
            ("2024년 경상운영비 대비 2025년 경상운영비 증감률", 2024),
        ):
            with self.subTest(question):
                definition = spec(question).data.spec
                baseline = next(t for t in definition.targets if t.target_id == definition.baseline_target_id)
                self.assertEqual((baseline.period.value, definition.baseline_source), (year, "explicit"))
        unclear = spec("2024년 종합감사 대비 2025년 경상운영비 차이")
        self.assertEqual(unclear.data.missing_fields, ["baseline_target"])
        self.assertEqual(spec("작년 대비 올해 경상운영비 증가액").data.missing_fields, ["period"])
        nature_only = spec("2024년 대비 2025년 본예산 기준 경상운영비 증가액").data.spec
        self.assertEqual(nature_only.baseline_target_id, "target_001")

    def test_document_mentions_bind_without_guessing(self):
        question = "{}에서 2024년 대비 2025년 경상운영비 증가액"
        two = [DocumentRef("doc", "v1"), DocumentRef("other", "v1")]
        def run(*mentions, scope=None, text=None):
            llm = Client(slots={"metric": METRIC, "document_mentions": list(mentions),
                                "constraints": [], "unsupported": []})
            extra = {"document_scope": scope} if scope else {}
            return spec(text or question.format(mentions[0]), llm, **extra)
        for mention in ("이 KISTEP 예산 자료", "이 자료", "본 보고서", "doc", "doc@v1"):
            with self.subTest(mention):
                self.assertEqual(run(mention).data.spec.targets[0].document_id, "doc")
        for mention in ("KISTEP 사업계획서", "ETRI"):
            self.assertEqual(run(mention).data.missing_fields, ["document"], mention)
        self.assertEqual(run("이 자료", scope=two).data.missing_fields, ["document"])
        for mention in ("doc@v2", "report.pdf", "other@v2"):
            self.assertEqual(run(mention).status, "error", mention)
        text = "A 보고서랑 B 보고서 2024년 2025년 경상운영비 비교"
        self.assertEqual(run("A 보고서", "B 보고서", scope=two, text=text).data.unsupported_reasons, ["cross_document"])

    def test_two_documents_pair_each_year_with_its_own_document(self):
        """이슈 #59: 앱이 연도마다 문서를 정해 주면 PDF 두 개 비교도 문서별로 값을 찾는다."""
        a, b = DocumentRef("doc", "v1"), DocumentRef("other", "v1")
        def run(pairs, mentions=(), text="2024년 대비 2025년 경상운영비 증가액"):
            llm = Client(slots={"metric": METRIC, "document_mentions": list(mentions), "constraints": [], "unsupported": []})
            return spec(text, llm, document_scope=[a, b], period_documents=pairs)
        paired = run(((2024, a), (2025, b))).data.spec
        self.assertEqual([(t.period.value, t.document_id) for t in paired.targets], [(2024, "doc"), (2025, "other")])
        named = run(((2024, a), (2025, b)), ("A 보고서", "B 보고서"), "A 보고서랑 B 보고서 2024년 대비 2025년 경상운영비 증가액")
        self.assertIsNotNone(named.data.spec)
        for pairs in ((), ((2024, a), (2025, a)), ((2023, a), (2025, b)),
                      ((2024, a), (2025, DocumentRef("doc", "v2")))):
            self.assertEqual(run(pairs).data.missing_fields, ["document"], pairs)

    def test_operations_are_not_silently_dropped_or_added(self):
        both = ["difference", "percent_change"]
        for wording, expected in (
            ("증가분", both[:1]), ("증가폭", both[:1]), ("변화량", both[:1]), ("증액 규모", both[:1]),
            ("얼마나 올랐어", both[:1]), ("얼마나 많아", both[:1]), ("성장률", both[1:]),
            ("몇 % 늘었어", both[1:]), ("얼마나 늘었는지 증가율로", both[1:]),
            ("증가와 증가율", both), ("증가액과 성장률", both), ("비교해줘", []),
        ):
            with self.subTest(wording):
                self.assertEqual(spec("2024년 대비 2025년 경상운영비 " + wording).data.spec.operations, expected)
        def run(question, metric=METRIC, operations=()):
            return spec(question, Client(slots={"metric": metric, "document_mentions": [], "constraints": [],
                "operations": [{"type": t, "quote": q} for t, q in operations], "unsupported": []}))
        question = "2024년 대비 2025년 경상운영비가 어느 정도 불어났어"
        self.assertEqual(run(question, operations=[("difference", "어느 정도 불어났어")]).data.spec.operations, both[:1])
        question = "2024년과 2025년 경상운영비 비교해줘"
        self.assertEqual(run(question, operations=[("difference", "비교해줘")]).data.spec.operations, [])
        # 질문에 없는 구절을 붙인 연산 제안은 응답 전체를 버리지 않고 그 항목만 버린다.
        self.assertEqual(run(question, operations=[("difference", "없는 말")]).data.spec.operations, [])
        question = "2024년과 2025년 고용증가율 비교"
        self.assertEqual(run(question, "고용증가율").data.spec.operations, [])
        for metric in ("증가액", "경상운영비 증가액"):
            result = run("2024년 대비 2025년 경상운영비 증가액", metric)
            self.assertEqual(result.data.missing_fields, ["metric"], metric)
        for wording in ("증가 이유", "증가 배경", "증액 사유"):
            result = spec("2024년 대비 2025년 경상운영비 " + wording)
            self.assertIn("causal_analysis", result.data.unsupported_reasons, wording)

    def test_definition_schema_bounds_every_model_string(self):
        # 로컬 모델이 한 문자열을 끝없이 반복하면 구조화 출력이 끝나지 않는다.
        from rag.nodes.define_comparison import _schema
        def strings(node):
            if isinstance(node, dict):
                if node.get("type") == "string" and "enum" not in node:
                    yield node
                for value in node.values():
                    yield from strings(value)
            elif isinstance(node, list):
                for value in node:
                    yield from strings(value)
        found = list(strings(_schema()))
        self.assertTrue(found)
        self.assertTrue(all(0 < node.get("maxLength", 0) <= 60 for node in found))
        def arrays(node):
            if isinstance(node, dict):
                if node.get("type") == "array":
                    yield node
                for value in node.values():
                    yield from arrays(value)
        self.assertTrue(all(node.get("maxItems") for node in arrays(_schema())))

    def test_weak_model_slots_are_cleaned_without_failing_the_request(self):
        def run(question, **slots):
            base = {"metric": METRIC, "document_mentions": [], "constraints": [], "operations": [], "unsupported": []}
            return spec(question, Client(slots={**base, **slots}))
        question = "2025년도 예산 대비 2024년도 경상운영비 차이"
        result = run(question, constraints=[
            {"type": "value_nature", "value": "2024년도", "quote": "2024년도 경상운영비"},
            {"type": "value_nature", "value": "2025년도", "quote": "2025년도 예산"}])
        self.assertEqual((result.data.spec.constraints, result.data.spec.baseline_target_id), ([], "target_001"))
        result = run("2024년 대비 2025년 경상운영비 증가액", constraints=[
            {"type": "value_nature", "value": "2024년 대비 2025년", "quote": "2024년 대비 2025년"},
            {"type": "value_nature", "value": "경상운영비", "quote": "경상운영비"}])
        self.assertEqual(result.data.spec.constraints, [])
        kept = run("2024년 대비 2025년 경상운영비 본예산 기준 증가액", constraints=[
            {"type": "value_nature", "value": "본예산", "quote": "본예산 기준"}])
        self.assertEqual([c.value for c in kept.data.spec.constraints], ["본예산"])
        result = run("2024년 대비 2025년 경상운영비와 인건비 증가액을 알려줘.", metric="경상운영비, 인건비")
        self.assertEqual((result.outcome, result.data.unsupported_reasons),
                         ("unsupported_comparison", ["multiple_metrics"]))
        self.assertEqual(run(QUESTION, metric="복리후생비").status, "error")
        conflict = run("2024년 대비 2025년 경상운영비 본예산 결산 증가액", constraints=[
            {"type": "value_nature", "value": "본예산", "quote": "본예산"},
            {"type": "value_nature", "value": "결산", "quote": "결산"}])
        self.assertEqual(conflict.status, "error")

    def test_budget_kind_and_scope_axis_are_unknown_not_mismatch(self):
        budget = BASE.replace("본예산", "예산")
        _, result = check(budget, COMP)
        self.assertEqual(result.outcome, "insufficient_evidence")
        definition = spec().data.spec
        wanted = replace(definition, constraints=[ComparisonConstraint("value_nature", "본예산")])
        _, result = check(budget, COMP.replace("본예산", "예산"), definition=wanted)
        self.assertEqual(result.outcome, "insufficient_evidence")
        generic = replace(definition, constraints=[ComparisonConstraint("value_nature", "예산")])
        self.assertIsNone(check(BASE, COMP, definition=generic)[1].outcome)
        outlay = replace(definition, constraints=[ComparisonConstraint("aggregation_scope", "지출 예산 기준")])
        self.assertEqual(check(BASE, COMP, definition=outlay)[1].outcome, "insufficient_evidence")
        self.assertEqual(check(BASE, COMP.replace("기관 전체 합계", "연결 기준"))[1].outcome, "insufficient_evidence")
        for other in ("추경", "결산"):
            self.assertEqual(check(BASE, COMP.replace("본예산", other))[1].outcome, "not_comparable", other)
        self.assertEqual(check(BASE.replace("기관 전체 합계", "부서 A"), COMP.replace("기관 전체 합계", "부서 B"))[1].outcome,
                         "not_comparable")

    def test_conflicting_values_are_compared_after_unit_conversion(self):
        for other, expected in (("45억원", "insufficient_evidence"), ("45.32억원", None)):
            _, result = check(BASE + "\n" + BASE.replace("4,532백만원", other), COMP)
            self.assertEqual(result.outcome, expected, other)

    def test_numbered_footnote_needs_its_own_text(self):
        marked = BASE + "¹)"
        for note in ("", "\n1) 인건비 제외", "\n1) 인건비 100백만원", "\n2) 자료 출처 안내", "\n※ 자료 출처 안내"):
            with self.subTest(note):
                _, result = check(marked + note, COMP)
                self.assertIn("FOOTNOTE_UNRESOLVED", [r.code for r in result.data.insufficiency_reasons])
        _, result = check(BASE + " 1)", COMP)
        self.assertIn("FOOTNOTE_UNRESOLVED", [r.code for r in result.data.insufficiency_reasons])
        self.assertIsNone(check(marked + "\n주 1) 자료 출처 안내", COMP)[1].outcome)

    def test_part_year_heading_is_not_treated_as_annual(self):
        for heading in ("상반기 누계", "2024년 상반기 실적 설명", "1분기 현황"):
            with self.subTest(heading):
                _, result = check(heading + "\n" + BASE, COMP)
                self.assertEqual(result.outcome, "insufficient_evidence")
                self.assertIn("PERIOD_GRANULARITY_UNCONFIRMED", [r.code for r in result.data.insufficiency_reasons])
        table = ("{}(단위: 백만원)\n| 지표 | 2024년 본예산 기관 전체 | 2025년 본예산 기관 전체 |\n"
                 "| --- | --- | --- |\n| 경상운영비 | 4,532 | 4,566 |")
        self.assertIsNone(check(table.format(""), table.format(""))[1].outcome)
        text = table.format("상반기 ")
        self.assertEqual(check(text, text)[1].outcome, "insufficient_evidence")

    def _second_value(self, tail, prefix=""):
        line = prefix + "경상운영비 (본예산, 기관 전체 합계)\n2025년 " + tail
        _, result = check(BASE, line)
        return result.data.target_extractions[1]

    def test_change_amount_is_not_the_value_of_the_year(self):
        for tail in ("34백만원 증가하여 4,566백만원", "34백만원(0.8%) 증가", "34백만원, 0.8% 증가",
                     "34백만원 이상 증가", "34백만원을 증액", "34백만원 순증", "34백만원\n증가하여 4,566백만원"):
            with self.subTest(tail):
                self.assertEqual(self._second_value(tail).extraction_status, "unresolved")
        for tail in ("4,566백만원으로 증가", "4,566백만원(+34백만원, +0.8% 증)", "4,566백만원, 34백만원 증",
                     "4,566백만원이며 정책 확대"):
            with self.subTest(tail):
                self.assertEqual(self._second_value(tail).parsed_decimal_str, "4566")
        for label in ("비중", "절감액", "증가액"):
            text = f"경상운영비 {label} 2024년 (본예산, 기관 전체) 3% / 2025년 (본예산, 기관 전체) 4%"
            _, result = check(text, text)
            self.assertNotEqual(result.outcome, None, label)
        table = ("(단위: 백만원)\n| 구분 | 2024년 본예산 기관 전체 | 2025년 본예산 기관 전체 증감 |\n"
                 "| --- | --- | --- |\n| 경상운영비 | 4,532 | 34 |")
        _, result = check(table, table)
        self.assertEqual(result.data.target_extractions[1].extraction_status, "unresolved")

    def test_unit_is_kept_before_punctuation_and_particles(self):
        for tail in ("4,566백만원, 전년 수준", "4,566백만원.", "4,566백만원이다", "4,566백만원입니다.",
                     "4,566백만원에서", "4,566백만원을 편성"):
            with self.subTest(tail):
                value = self._second_value(tail)
                self.assertEqual((value.raw_value_text, value.raw_unit), ("4,566백만원", "백만원"))

    def test_unknown_or_neighbouring_unit_is_not_replaced(self):
        for tail in ("4,566만원", "4,566천만원", "4.5십억원", "4,566 KRW", "4,566백만불",
                     "4,000~4,566백만원"):
            with self.subTest(tail):
                value = self._second_value(tail, "(단위: 백만원)\n")
                self.assertEqual(value.extraction_status, "unresolved")
        # 이슈 #59: 단위 안의 띄어쓰기는 같은 단위다.
        spaced = self._second_value("4,566백만 원", "(단위: 백만원)\n")
        self.assertEqual((spaced.parsed_decimal_str, spaced.raw_unit), ("4566", "백만원"))
        line = "(단위: 천원)\n" + COMP + ", 전년 수준"
        _, result = check(BASE, line)
        self.assertIn("CONFLICTING_UNIT", [r.code for r in result.data.insufficiency_reasons])
        _, result = check(BASE, COMP.replace("백만원", "") + "\n(단위: 천원)\n| 다른 표 | 값 |")
        self.assertIsNone(result.data.target_extractions[1].raw_unit)
        self.assertEqual(result.outcome, "insufficient_evidence")

    def test_unit_from_previous_page_is_not_inherited(self):
        definition = spec().data.spec
        first, second = definition.targets
        unit, text = "(단위: 백만원)", COMP.replace("백만원", "")
        binding = evidence(second, unit + "\n\n" + text)
        binding.evidence_bundle.evidence_items[0].context_spans = [
            ContextSpan("unit", 0, len(unit), 0, {"pdf_page": 1}, len(unit)),
            ContextSpan("value", len(unit) + 2, len(unit) + 2 + len(text), 0, {"pdf_page": 2}, len(text)),
        ]
        result = CheckComparabilityNode(Client()).run("test", definition, [evidence(first, BASE), binding])
        self.assertEqual(result.outcome, "insufficient_evidence")
        self.assertIsNone(result.data.target_extractions[1].raw_unit)

    def test_compound_amount_is_not_truncated(self):
        # 앞부분(45억)만 읽지 않는다. 이슈 #59부터 '억 + 만원' 한 덩어리는 전체를 정확히 환산해 읽는다.
        for tail in ("45억 6,600만원", "45억6,600만원"):
            with self.subTest(tail):
                value = self._second_value(tail)
                self.assertEqual((value.parsed_decimal_str, value.raw_unit), ("45.66", "억원"))
        for tail in ("45억원 6,600만원", "45억\n6,600만원", "4조 5,660억원"):
            with self.subTest(tail):
                self.assertEqual(self._second_value(tail).extraction_status, "unresolved")

    def test_separator_dash_is_not_a_sign(self):
        for line in (COMP.replace("4,566", "- 4,566"), COMP.replace("4,566", "− 4,566"),
                     "경상운영비 (본예산, 기관 전체 합계)\n2025년-4,566백만원"):
            with self.subTest(line):
                _, result = check(BASE, line)
                self.assertEqual(result.data.target_extractions[1].extraction_status, "unresolved")
        self.assertEqual(self._second_value("-34백만원").parsed_decimal_str, "-34")

    def test_material_footnote_holds_comparison(self):
        _, result = check(BASE, COMP + "*\n* 이 수치는 일부 항목을 제외")
        self.assertEqual(result.outcome, "insufficient_evidence")
        self.assertIn("FOOTNOTE_UNRESOLVED", [r.code for r in result.data.insufficiency_reasons])


def shared_check(text, question=QUESTION):
    """두 대상이 같은 원문 조각을 받는 실제 검색 상황."""
    definition = spec(question).data.spec
    bundles = [TargetBundle(t.target_id, "retrieved", EvidenceBundle(
        "test", [EvidenceItem("shared", t.document_id, t.document_version, 1, text, [], False)],
        "comparison-context-v1")) for t in definition.targets]
    return CheckComparabilityNode(Client()).run("test", definition, bundles).data


def summary(report):
    return (report.comparability,
            sorted({i.code for i in report.incomparability_reasons + report.insufficiency_reasons}),
            [(x.raw_value_text, x.parsed_decimal_str, x.raw_unit) for x in report.target_extractions])


class NotationAndTableRowTests(unittest.TestCase):
    """이슈 #59: 표기 차이로 값을 놓치지 않고, 같은 표 같은 행의 두 칸은 표 기준으로 비교한다."""

    def test_year_suffix_spaced_unit_and_compound_amount_are_read(self):
        cases = {
            "년도": ((BASE.replace("2024년", "2024년도"), COMP.replace("2025년", "2025년도")),
                    [("4,532백만원", "4532", "백만원"), ("4,566백만원", "4566", "백만원")]),
            "백만 원": ((BASE.replace("4,532백만원", "4,532 백만 원"), COMP.replace("4,566백만원", "4,566 백만 원")),
                      [("4,532 백만 원", "4532", "백만원"), ("4,566 백만 원", "4566", "백만원")]),
            "복합 금액": ((BASE.replace("4,532백만원", "45억 3,200만원"), COMP.replace("4,566백만원", "45억 6,600만 원")),
                       [("45억 3,200만원", "45.32", "억원"), ("45억 6,600만 원", "45.66", "억원")]),
        }
        for name, ((a, b), values) in cases.items():
            with self.subTest(name):
                report = check(a, b)[1].data
                self.assertEqual(summary(report), ("comparable", [], values))

    def test_compound_amount_with_ten_thousand_or_more_man_is_not_guessed(self):
        report = check(BASE.replace("4,532백만원", "45억 12,000만원"), COMP)[1].data
        self.assertEqual(report.target_extractions[0].extraction_status, "unresolved")

    def test_compound_amount_claim_and_display_do_not_repeat_the_unit(self):
        from rag.nodes.build_comparison import claim_for_extraction
        report = check(BASE.replace("4,532백만원", "45억 3,200만원"), COMP.replace("4,566백만원", "4,566 백만 원"))[1].data
        claims = [claim_for_extraction(x).claim_text for x in report.target_extractions]
        self.assertEqual(claims, ["2024년 경상운영비는 45억 3,200만원이다 (본예산, 기관 전체 합계).",
                                  "2025년 경상운영비는 4,566 백만 원이다 (본예산, 기관 전체 합계)."])

    def test_unit_in_the_year_header_cell_is_used(self):
        report = shared_check("| 구분 | 2024년(백만원) | 2025년(백만원) |\n|---|---|---|\n| 경상운영비 | 4,532 | 4,566 |")
        self.assertEqual(summary(report), ("comparable", [], [("4,532", "4532", "백만원"), ("4,566", "4566", "백만원")]))
        self.assertEqual(report.target_extractions[0].anchors["unit"].text.strip(), "2024년(백만원)")

    def test_same_table_row_shares_the_table_basis_only_when_neither_column_states_one(self):
        table = "(단위: 백만원)\n| 구분 | {} | {} |\n|---|---|---|\n| 경상운영비 | 4,532 | 4,566 |"
        same = shared_check(table.format("2024년", "2025년"))
        self.assertEqual(summary(same)[:2], ("comparable", []))
        self.assertEqual({(n.dimension, n.code) for n in same.basis_notes},
                         {("value_nature", "SAME_TABLE_ROW_BASIS"), ("aggregation_scope", "SAME_TABLE_ROW_BASIS")})
        self.assertEqual(summary(shared_check(table.format("2024년 결산", "2025년 예산")))[:2],
                         ("not_comparable", ["VALUE_NATURE_MISMATCH"]))
        self.assertEqual(summary(shared_check(table.format("2024년", "2025년 추경")))[:2],
                         ("insufficient_evidence", ["VALUE_NATURE_UNKNOWN"]))

    def test_sentence_and_separately_retrieved_rows_do_not_use_the_table_rule(self):
        sentence = shared_check("경상운영비는 2024년 4,532백만원, 2025년 4,566백만원이다.")
        self.assertEqual(summary(sentence)[:2], ("insufficient_evidence", ["AGGREGATION_SCOPE_UNKNOWN", "VALUE_NATURE_UNKNOWN"]))
        # 같은 글자의 표라도 서로 다른 원문 조각에서 읽었다면 같은 행이라고 볼 수 없다.
        table = "(단위: 백만원)\n| 구분 | 2024년 | 2025년 |\n|---|---|---|\n| 경상운영비 | 4,532 | 4,566 |"
        self.assertEqual(check(table, table)[1].data.basis_notes, [])


class ComparisonWorkflowTests(unittest.TestCase):
    def _workflow(self, llm, second=COMP):
        blocks = {f"b{i}": block(f"b{i}", text, i) for i, text in
                  enumerate((BASE, second, "정책 사업 계획 및 지침", "독립 항목 및 추진 전략"), 1)}
        chunks = [chunk(f"c{i}", blocks, [(key, 0, len(value["text"]))])
                  for i, (key, value) in enumerate(blocks.items(), 1)]
        return ComparativeAnalysisWorkflow(BM25Retriever(chunks), build_chunk_lookup(chunks), blocks, llm,
                                           context_config=ContextExpansionConfig(0, 0, 12000))

    def test_confirmed_workflow_keeps_pdf_source_spans(self):
        llm = Client()
        result = self._workflow(llm).run(ComparisonTask("test", QUESTION, [DocumentRef("doc", "v1")]))
        self.assertEqual(result.outcome, "comparison_confirmed")
        self.assertEqual(result.calculations[0].exact_decimal_str, "34")
        self.assertEqual({x.anchors["value"].source_locator["pdf_page"] for x in result.verified_values}, {1, 2})
        self.assertEqual(llm.calls, ["definition", "comparability", "grounding", "grounding"])
        self.assertIn("Copy metric, document_mentions, value, and quote verbatim from the actual question (Korean).",
                      llm.system_prompts["definition"])
        self.assertIn("Copy raw_value_text verbatim from the source (Korean), including the sign and unit.",
                      llm.system_prompts["comparability"])

    def test_unverified_value_and_calculation_are_withheld(self):
        llm = Client(verdicts={"claim_target_002": "contradicted"})
        result = self._workflow(llm).run(ComparisonTask("test", QUESTION, [DocumentRef("doc", "v1")]))
        self.assertEqual(result.outcome, "comparison_withheld")
        self.assertEqual([x.target_id for x in result.verified_values], ["target_001"])
        self.assertEqual(result.calculations, [])

    def test_change_amount_never_reaches_confirmed_result(self):
        # 검증 모델이 모두 supported로 답해도 변동분으로 계산하지 않는다.
        workflow = self._workflow(Client(), "경상운영비 (본예산, 기관 전체 합계)\n2025년 34백만원 증가하여 4,566백만원")
        result = workflow.run(ComparisonTask("test", QUESTION, [DocumentRef("doc", "v1")]))
        self.assertEqual(result.outcome, "insufficient_evidence")
        self.assertEqual(result.calculations, [])

    def test_clarification_does_not_enter_search(self):
        llm = Client()
        result = self._workflow(llm).run(ComparisonTask("test", "2024년과 2025년 경상운영비 증감률",
                                                        [DocumentRef("doc", "v1")]))
        self.assertEqual(result.outcome, "needs_clarification")
        self.assertEqual(llm.calls, ["definition"])

    def test_kistep_extracted_document_confirms_total_from_single_row_and_matching_total(self):
        key = "kistep_2025_plan_0530d100e085"
        chunk_file = ROOT / "data/processed/rag" / key / "3382f591c928/chunks.jsonl"
        block_file = ROOT / "data/processed/pymupdf_demo" / key / "blocks.jsonl"
        if not chunk_file.exists() or not block_file.exists():
            self.skipTest("local KISTEP extraction fixture not available")
        chunks = load_chunks(chunk_file)
        blocks = load_block_lookup(block_file)
        scope = [DocumentRef(chunks[0]["doc_id"], chunks[0]["version_sha256"])]
        result = ComparativeAnalysisWorkflow(BM25Retriever(chunks), build_chunk_lookup(chunks), blocks,
                                             Client()).run(ComparisonTask("test", QUESTION, scope))
        self.assertEqual(result.outcome, "comparison_confirmed")
        self.assertEqual([calculation.display_value for calculation in result.calculations], ["34", "0.75"])
        rates = [change for change in result.reported_changes if change.operation == "percent_change"]
        rate, = rates
        self.assertEqual((rate.reported_text, rate.calculation_at_reported_precision, rate.matches),
                         ("+0.8%", "0.8%", True))
        self.assertEqual(rate.source_ref["source_locator"]["pdf_page"], 112)
        row = blocks[rate.source_ref["block_id"]]["text"]
        self.assertEqual(row[rate.source_ref["start_char"]:rate.source_ref["end_char"]], "+0.8%")
        values = {x.target_id: x.parsed_decimal_str for x in result.verified_values}
        self.assertEqual(values, {"target_001": "4532", "target_002": "4566"})
        self.assertTrue(all(x.anchors["value"].source_locator["pdf_page"] == 109
                            and "aggregation_total" in x.anchors for x in result.verified_values))

    def test_printed_change_conflict_preserves_operands_and_withholds_calculation(self):
        workflow = self._workflow(Client())
        workflow.block_lookup["audit-heading"] = block("audit-heading", METRIC, 3)
        raw = "❍2024년 4,532백만원 → 2025년 4,566백만원(+34백만원, +0.5% 증)"
        workflow.block_lookup["audit-value"] = block("audit-value", raw, 3)
        workflow.block_lookup["other-source"] = {**block("other-source", METRIC + " " + raw[1:].replace("+0.5%", "+50%"), 3),
                                                "doc_id": "other"}
        result = workflow.run(ComparisonTask("test", QUESTION, [DocumentRef("doc", "v1")]))
        self.assertEqual(result.outcome, "comparison_withheld")
        self.assertEqual(result.calculations, [])
        self.assertEqual([value.parsed_decimal_str for value in result.verified_values], ["4532", "4566"])
        disagree, = [change for change in result.reported_changes if not change.matches]
        self.assertEqual((disagree.reported_text, disagree.calculation_at_reported_precision, disagree.rounding_only),
                         ("+0.5%", "0.8%", False))
        self.assertEqual([issue.code for issue in result.issues], ["REPORTED_CHANGE_MISMATCH"])



    def test_last_digit_rate_difference_is_rounding_and_keeps_the_calculation(self):
        # 이슈 #59: 0.75%를 원문이 0.7%로 적은 경우처럼 마지막 자리 1 차이는 보류하지 않는다.
        workflow = self._workflow(Client())
        workflow.block_lookup["audit-heading"] = block("audit-heading", METRIC, 3)
        raw = "❍2024년 4,532백만원 → 2025년 4,566백만원(+34백만원, +0.7% 증)"
        workflow.block_lookup["audit-value"] = block("audit-value", raw, 3)
        result = workflow.run(ComparisonTask("test", QUESTION, [DocumentRef("doc", "v1")]))
        self.assertEqual(result.outcome, "comparison_confirmed")
        self.assertTrue(result.calculations)
        rate, = [change for change in result.reported_changes if change.operation == "percent_change"]
        self.assertEqual((rate.reported_text, rate.calculation_at_reported_precision, rate.matches, rate.rounding_only),
                         ("+0.7%", "0.8%", False, True))
        self.assertNotIn("REPORTED_CHANGE_MISMATCH", [issue.code for issue in result.issues])

    def test_kistep_disbursement_uses_same_table_not_income_amount(self):
        key = "kistep_2025_plan_0530d100e085"
        chunk_file = ROOT / "data/processed/rag" / key / "3382f591c928/chunks.jsonl"
        block_file = ROOT / "data/processed/pymupdf_demo" / key / "blocks.jsonl"
        if not chunk_file.exists() or not block_file.exists():
            self.skipTest("local KISTEP extraction fixture not available")
        chunks = load_chunks(chunk_file)
        docs = [DocumentRef(chunks[0]["doc_id"], chunks[0]["version_sha256"])]
        workflow = ComparativeAnalysisWorkflow(
            BM25Retriever(chunks), build_chunk_lookup(chunks), load_block_lookup(block_file),
            Client(), prefer_source_evidence=True,
        )
        question = "지출 계획 기준으로 " + QUESTION
        result = workflow.run(ComparisonTask("test", question, docs))
        self.assertEqual(result.outcome, "comparison_confirmed")
        self.assertEqual([value.parsed_decimal_str for value in result.verified_values], ["4532", "4566"])
        self.assertEqual({value.anchors["value"].source_locator["pdf_page"] for value in result.verified_values},
                         {109})
        self.assertEqual([calculation.display_value for calculation in result.calculations], ["34", "0.75"])


class ComparisonSourceMapTests(unittest.TestCase):
    def test_expanded_position_matches_text_and_fallback_has_no_expansion(self):
        source_case = source_context_test.SourceContextTests()
        source_case.setUp()
        item = source_case.run_node(config=ContextExpansionConfig(3, 3, 100)).data.evidence_items[0]
        self.assertEqual([ref["block_id"] for ref in item.expanded_source_refs],
                         ["b900", "b002", "b002", "b001"])
        for span in item.context_spans:
            raw = source_case.blocks[span.block_id]["text"]
            offset = span.context_end - span.context_start
            self.assertEqual(item.context_text[span.context_start:span.context_end],
                             raw[span.source_start:span.source_start + offset])
        item = source_case.run_node(config=ContextExpansionConfig(3, 3, 3)).data.evidence_items[0]
        self.assertEqual(item.context_text, "GHI")
        self.assertEqual(item.expanded_source_refs, [])


class FencedClient(Client):
    """Ollama Cloud 모델처럼 JSON을 코드 블록으로 감싸 보내는 모의 모델."""

    def __init__(self, wrap, **kwargs):
        super().__init__(**kwargs)
        self.wrap = wrap

    def chat(self, messages, *, response_format=None):
        return self.wrap(super().chat(messages, response_format=response_format))


class CodeFenceTests(unittest.TestCase):
    TABLE = "(단위: 백만원)\n| 구분 | 2024년 | 2025년 |\n|---|---|---|\n| 경상운영비 | 4,532 | 4,566 |"

    def run_check(self, wrap):
        d = spec().data.spec
        bundles = [TargetBundle(t.target_id, "retrieved", EvidenceBundle(
            "test", [EvidenceItem("shared", t.document_id, t.document_version, 1, self.TABLE, [], False)],
            "comparison-context-v1")) for t in d.targets]
        return CheckComparabilityNode(FencedClient(wrap)).run("test", d, bundles)

    def test_one_outer_json_fence_is_read(self):
        plain = self.run_check(lambda raw: raw)
        fenced = self.run_check(lambda raw: f"```json\n{raw}\n```")
        self.assertEqual(plain.status, "success")
        self.assertEqual(fenced.status, "success")
        self.assertEqual(fenced.data.comparability, plain.data.comparability)
        self.assertEqual(self.run_check(lambda raw: f"```\n{raw}\n```").status, "success")

    def test_prose_or_partial_fences_are_still_rejected(self):
        for wrap in (lambda raw: f"결과입니다.\n```json\n{raw}\n```", lambda raw: f"```json\n{raw}",
                     lambda raw: f"```json\n{raw}\n```\n```json\n{raw}\n```"):
            result = self.run_check(wrap)
            self.assertEqual(result.status, "error")
            self.assertEqual(result.diagnostics["extract_candidates"].error_code, "MODEL_RESPONSE_ERROR")

    def test_unwrap_helper_only_strips_one_outer_block(self):
        from rag.llm.response_schemas import unwrap_code_fence
        self.assertEqual(unwrap_code_fence('```json\n{"a": 1}\n```'), '{"a": 1}')
        self.assertEqual(unwrap_code_fence('  ```JSON\r\n{"a": 1}\r\n```  '), '{"a": 1}')
        self.assertEqual(unwrap_code_fence('{"a": 1}'), '{"a": 1}')
        self.assertEqual(unwrap_code_fence('설명 ```json\n{}\n```'), '설명 ```json\n{}\n```')
        self.assertIsNone(unwrap_code_fence(None))


class PickPromptTests(unittest.TestCase):
    def test_pick_prompt_spells_out_the_output_shape(self):
        # Ollama Cloud 모델은 형식 스키마를 무시하고 대상 ID를 키로 쓴 객체를 보낸 적이 있다(KISTEP 인건비 비교).
        llm = Client()
        d = spec().data.spec
        table = "(단위: 백만원)\n| 구분 | 2024년 | 2025년 |\n|---|---|---|\n| 경상운영비 | 4,532 | 4,566 |"
        bundles = [TargetBundle(t.target_id, "retrieved", EvidenceBundle(
            "test", [EvidenceItem("shared", t.document_id, t.document_version, 1, table, [], False)],
            "comparison-context-v1")) for t in d.targets]
        CheckComparabilityNode(llm).run("test", d, bundles)
        prompt = llm.system_prompts["comparability"]
        self.assertIn('{"targets": [{"target_id"', prompt)
        self.assertIn("raw_value_text", prompt)


def sourced(target, text, block="p112-b1"):
    """Evidence whose whole text is one PDF block, so anchors carry block offsets."""
    locator = {"pdf_page": 112}
    span = ContextSpan(block, 0, len(text), 0, locator, len(text))
    item = EvidenceItem(f"chunk-{block}", target.document_id, target.document_version, 1, text, [], False, [span])
    return TargetBundle(target.target_id, "retrieved", EvidenceBundle("test", [item], "comparison-context-v1"))


def check_sourced(text, other=None):
    definition = spec().data.spec
    t1, t2 = definition.targets
    node = CheckComparabilityNode(Client(), prefer_anchored_values=True)
    second = sourced(t2, other, "p113-b1") if other else sourced(t2, text)
    return node.run("test", definition, [sourced(t1, text), second])


class ChangeLineTests(unittest.TestCase):
    """A ’24년 A ➡ ’25년 B line states one item at two times and shares its basis, like one table row.

    The layout follows the KISTEP budget page: the item name alone on one line, the change line below it.
    """

    def test_one_arrow_line_under_one_heading_is_comparable(self):
        line = "경상운영비\n❍’24년 4,532백만원 ➡ ’25년 4,566백만원(+34백만원, +0.8% 증)"
        result = check_sourced(line)
        self.assertIsNone(result.outcome)
        self.assertEqual([x.parsed_decimal_str for x in result.data.target_extractions], ["4532", "4566"])
        self.assertEqual({n.code for n in result.data.basis_notes}, {"SAME_CHANGE_LINE_BASIS"})
        built = BuildComparisonNode().run("test", spec().data.spec, result)
        self.assertEqual(built.data.calculations[0].exact_decimal_str, "34")

    def test_stated_different_natures_on_the_line_are_still_not_comparable(self):
        line = "경상운영비\n❍’24년 결산 4,532백만원 ➡ ’25년 추경 4,566백만원"
        self.assertEqual(check_sourced(line).outcome, "not_comparable")

    def test_two_arrows_or_separate_lines_keep_the_hold(self):
        chained = "경상운영비\n❍’24년 4,532백만원 ➡ ’25년 4,566백만원 ➡ ’26년 4,600백만원"
        self.assertEqual(check_sourced(chained).outcome, "insufficient_evidence")
        separate = "경상운영비\n❍’24년 4,532백만원\n❍’25년 4,566백만원"
        self.assertEqual(check_sourced(separate).outcome, "insufficient_evidence")

    def test_values_from_different_sources_keep_the_hold(self):
        first = "경상운영비\n❍’24년 4,532백만원 ➡ ’25년 4,566백만원"
        second = "경상운영비\n❍’24년 4,532백만원 ➡ ’25년 4,566백만원"
        self.assertEqual(check_sourced(first, second).outcome, "insufficient_evidence")

    def test_search_text_includes_the_two_digit_year_form(self):
        self.assertEqual(search_text(2024, "연구직접비"), "2024년 ’24년 연구직접비")
        self.assertEqual(search_text(2005, "인건비"), "2005년 ’05년 인건비")
