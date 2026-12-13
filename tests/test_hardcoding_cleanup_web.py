"""Offline regressions for scope selection, review approvals and T-04/T-05."""
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from rag.contracts import Verdict
from rag.nodes.check_comparability import CheckComparabilityNode
from rag.web.chat import is_document_request
from rag.web.document_scope import ScopeDocument, resolve_document_scope
from rag.web.workspace import Workspace, _table_scope
from rag.workflows.claim_verification import ClaimReviewTask
from rag.workflows.summary_writer import (
    CLOUD_SUMMARY_BUDGET, LOCAL_SUMMARY_BUDGET, SUMMARY_CONFIG, SummaryBudget, _context_mismatch,
)
import test_blind_user_fixes_rag as summary_fixtures
import test_comparative_analysis as comparison
import test_t04_claim_verification_v2 as t04
from test_table_fact_context import LOCATOR, PAGE, ref


class SummaryTests(unittest.TestCase):
    write = summary_fixtures.JoinedSummaryTests.write

    def test_subgroup_across_punctuation_and_optional_possessive(self):
        result = self.write(["여학생: 참여율 8.3%"], "남학생: 참여율 8.3%")
        self.assertEqual((result.mode, result.text), ("extractive", "여학생: 참여율 8.3%"))
        self.assertIn("metric_mismatch", result.reasons)
        source = "여학생의 참여율은 8.3%다."
        equivalent = "여학생 참여율은 8.3%다."
        self.assertEqual(self.write([source], equivalent).mode, "generated")
        self.assertEqual(self.write([equivalent], source).mode, "generated")
        self.assertEqual(self.write([source], "남학생 참여율은 8.3%다.").mode, "extractive")

    def test_subgroup_mismatch_overrides_a_supported_verdict(self):
        result = self.write(["여학생 8.3%"], "남학생 8.3%")
        self.assertEqual((result.mode, result.text), ("extractive", "여학생 8.3%"))
        self.assertIn("metric_mismatch", result.reasons)
        self.assertEqual(self.write(["여학생 8.3%"], "여학생 8.3%").mode, "generated")

    def test_subgroup_and_metric_must_both_match_the_cited_value(self):
        for source, wrong in (
            ("여학생 8.3%", "남학생 8.3%"),
            ("여 8.3%", "남 8.3%"),
            ("여성의 참여율은 8.3%다.", "남성의 참여율은 8.3%다."),
            ("참여율은 여학생 8.3%다.", "이용률은 여학생 8.3%다."),
            ("8.3%는 여학생이다.", "8.3%는 남학생이다."),
            ("8.3%는 여학생의 참여율이다.", "8.3%는 여학생의 이용률이다."),
            ("참여율은 2023년 10%, 2024년 20%다.", "2023년과 2024년 중 2024년 이용률은 20%다."),
        ):
            with self.subTest(source=source):
                excerpts = {"r": SimpleNamespace(kind="text", text=source, pdf_page=1)}
                self.assertEqual(_context_mismatch(wrong, ["r"], excerpts), "metric_mismatch")
                self.assertIsNone(_context_mismatch(source, ["r"], excerpts))

    def test_budget_and_sentence_defaults(self):
        config = SUMMARY_CONFIG
        self.assertEqual(config.local, SummaryBudget(6, 4, 4096, 768, 120.0))
        self.assertEqual(config.cloud, SummaryBudget(12, 6, 8192, 1024, 90.0))
        self.assertEqual((LOCAL_SUMMARY_BUDGET, CLOUD_SUMMARY_BUDGET), (config.local, config.cloud))
        self.assertEqual((config.section_claims, config.document_min_sentences, config.document_max_sentences),
                         (3, 3, 6))
        self.assertEqual((config.short_sentences, config.max_requested_sentences), (2, 10))
        self.assertEqual((config.verify_batch_size, config.korean_chars_per_token), (3, 2))


class DocumentScopeTests(unittest.TestCase):
    def test_attached_document_nouns_select_only_the_youth_report(self):
        fixture = summary_fixtures.ContentScopeTests()
        fixture.setUp()
        for question in ("청소년문서 요약해줘", "청소년파일 요약해줘"):
            with self.subTest(question=question):
                scope = resolve_document_scope(question, fixture.docs)
                self.assertEqual(scope.executed, ["five"])
                self.assertEqual(scope.matched_by, "content")

    def test_titles_aliases_and_cover_terms_with_attached_endings(self):
        docs = [
            ScopeDocument("youth", "청소년건강행태조사.pdf"),
            ScopeDocument("guide", "guide.pdf", aliases=("식약처",)),
            ScopeDocument("travel", "survey.pdf", content_title="외래관광객조사 보고서"),
        ]
        for question, key in (
            ("청소년꺼", "youth"), ("청소년걸로 알려 줘", "youth"), ("청소년꺼에서도", "youth"),
            ("청소년껄로만", "youth"), ("관광보고서에서", "travel"),
            ("식약처에서만", "guide"), ("관광 보고서", "travel"), ("관광객의 연도별 수치 비교", "travel"),
        ):
            with self.subTest(question=question):
                self.assertEqual(resolve_document_scope(question, docs).executed, [key])
        for question in ("관광객과 청소년 비교", "여러 문서의 청소년 수치", "조사 보고서"):
            self.assertEqual(resolve_document_scope(question, docs).reason, "no_mention")

    def test_ordinary_nouns_do_not_match_shorter_aliases(self):
        docs = [ScopeDocument("first", "a.pdf", aliases=("자전", "항공")), ScopeDocument("other", "b.pdf")]
        for question in ("자전거는 어때?", "항공편을 알려줘"):
            self.assertEqual(resolve_document_scope(question, docs).reason, "no_mention")

    def test_financial_terms_alone_do_not_require_a_document(self):
        for question in ("예산이란 무엇이야?", "총액과 금액의 뜻은?"):
            self.assertFalse(is_document_request(question, "qa", []))
        for question in ("이 보고서의 예산은?", "예산이 얼마야?", "2025년 총액은?", "금액이 늘었어?"):
            self.assertTrue(is_document_request(question, "qa", []))


class DecompositionTests(unittest.TestCase):
    workflow = t04.ClaimVerificationTests.workflow

    def assert_opinion_is_not_verifiable(self, claim):
        def classify(payload):
            row, = payload["statements"]
            return {"atoms": [dict(statement_id=row["statement_id"], claim_text=row["text"], kind="opinion")]}

        workflow = self.workflow(respond=classify, decompose=True)
        result = workflow.run(ClaimReviewTask("req", [claim], [t04.DOCUMENT]))
        finding, = result.findings
        self.assertEqual(finding.verdict, Verdict.INSUFFICIENT)
        self.assertEqual(finding.reason_codes, ["not_verifiable"])
        self.assertEqual(len(self.client.requests), 1)
        self.assertFalse(self.retriever.questions or self.verifier.calls)
        workflow = self.workflow(respond=lambda payload: {"atoms": []}, decompose=True)
        incomplete = workflow.run(ClaimReviewTask("req", [claim], [t04.DOCUMENT]))
        self.assertEqual(incomplete.findings[0].verdict, Verdict.INSUFFICIENT)
        self.assertEqual(incomplete.findings[0].reason_codes, ["ambiguous_context"])
        self.assertFalse(self.retriever.questions or self.verifier.calls)

    def test_single_opinion_is_not_verifiable(self):
        self.assert_opinion_is_not_verifiable("이 정책은 바람직하다.")

    def test_numeric_opinion_is_not_verifiable(self):
        self.assert_opinion_is_not_verifiable("지원금 10만원은 바람직하다.")

    def test_evaluative_noun_predicate_is_not_verifiable(self):
        self.assert_opinion_is_not_verifiable("이 정책은 좋은 생각이다.")

    def test_negated_opinions_are_not_verifiable(self):
        for claim in (
            "이 정책은 좋은 생각이 아니다.",
            "이 정책은 좋은 생각은 아니야",
            "이 정책은 좋은 선택이 전혀 아니다.",
            "이 정책은 좋지 않은 생각이다.",
            "이 정책은 바람직하지 않은 선택이 아니다.",
            "지원금 10만원은 바람직하지 않다.",
            "지원금 10달러는 안 좋다.",
        ):
            with self.subTest(claim=claim):
                self.assert_opinion_is_not_verifiable(claim)

    def test_embedded_opinions_require_classification(self):
        for claim in (
            "나는 이 정책이 좋은 생각이 아니라고 생각한다.",
            "나는 이 정책이 좋은 선택이라고 믿는다.",
            "그는 이 정책이 좋다고 생각한다고 밝혔다.",
            "지원금 10만원이 바람직하지 않다고 본다.",
            "이 정책이 좋은 선택이었는지 검토했다.",
            "지원금이 적절한지 확인했다.",
            '그는 "좋은 생각이 아니다"라고 말했다.',
            "이 정책은 좋고 지원자는 20명이다.",
            "이 사업은 성공적이었다고 본다.",
            "이 정책은 효과적이지 않다.",
            "이 방식은 비효율적이다.",
        ):
            with self.subTest(claim=claim):
                self.assert_opinion_is_not_verifiable(claim)

    def assert_slash_claims_split(self, statement):
        atoms = statement.split("/")
        workflow = self.workflow(respond=t04.decomposition(*atoms), decompose=True)
        result = workflow.run(ClaimReviewTask("req", [statement], [t04.DOCUMENT]))
        self.assertEqual([atom.claim_text for atom in result.findings[0].atoms], atoms)
        self.assertEqual(self.retriever.questions, atoms)
        draft = self.verifier.calls[0][1]
        self.assertEqual([claim.claim_text for claim in draft.claims], atoms)
        self.assertEqual(result.model_calls, 3)

    def test_slash_after_quantity_splits_independent_claims(self):
        self.assert_slash_claims_split("매출 10억원/비용 감소")

    def test_slash_with_foreign_subjects_splits_independent_claims(self):
        for claim in (
            "GDP 증가/수출 감소",
            "수출 증가/GDP 감소",
            "輸出 증가/수입 감소",
            "매출 증가/輸入 감소",
            "GDP growth/Exports decline",
            "신청자 10명/GDP 증가",
            "신청자 10명/x 증가",
        ):
            with self.subTest(claim=claim):
                self.assert_slash_claims_split(claim)

    def test_slash_before_independent_clause_after_quantity(self):
        for claim in (
            "신청자 10명/서울에서 행사 개최",
            "예산 10USD/부산에서 행사 개최",
            "회비 10달러/학교에서 행사 개최",
            "매출 10억원/시간이 줄었다.",
            "신청자 10명/시간 단축",
        ):
            with self.subTest(claim=claim):
                self.assert_slash_claims_split(claim)

    def test_unit_qualifier_does_not_hide_an_independent_claim(self):
        for claim in (
            "지원자 10명/인당 지원금 증가",
            "지원자 10명/인당 지원금은 감소했다.",
            "임금 10달러/시간당 수입 증가",
            "비용 10USD/kg당 단가 하락",
            "신청자 10명/시간 기준 변경",
            "매출 10억원/일 단위 수출 증가",
        ):
            with self.subTest(claim=claim):
                self.assert_slash_claims_split(claim)

    def test_qualified_rates_verify_once(self):
        for claim in (
            "주차비는 1000원/시간 기준이다.",
            "주차료는 1000원/시간 단위로 정했다.",
            "가격은 100원/개 기준이다.",
            "운임은 10달러/kg당이다.",
            "회비는 1000원/인당 낸다.",
            "주차비는 1000원/시간당 부과한다.",
        ):
            with self.subTest(claim=claim):
                workflow = self.workflow(decompose=True)
                result = workflow.run(ClaimReviewTask("req", [claim], [t04.DOCUMENT]))
                self.assertEqual(self.client.requests, [])
                self.assertEqual(self.retriever.questions, [claim])
                self.assertEqual(len(self.verifier.calls), 1)
                self.assertEqual(result.model_calls, 1)

    def test_slash_claims_split_but_dates_and_dependent_predicates_verify_once(self):
        self.assert_slash_claims_split("매출 증가/비용 감소")
        for claim in ("행사일은 3월 1일이다.", "행사에 참여한 사람은 20명이다.", "표본은 3명/일이다.",
                      "3월 1일에 10명이 참여했다.", "학생은 1명이라고 밝혔다.", "참여율은 전년 대비 3% 높다.",
                      "참여자는 20명인지 확인했다.", "참여율은 전년 대비 3% 높다고 밝혔다.",
                      "새로운 사업의 참여자는 20명이다."):
            with self.subTest(claim=claim):
                workflow = self.workflow(decompose=True)
                result = workflow.run(ClaimReviewTask("req", [claim], [t04.DOCUMENT]))
                self.assertEqual(result.model_calls, 1)
                self.assertEqual(self.client.requests, [])
                self.assertEqual(len(self.verifier.calls), 1)

    def test_simple_claims_skip_decomposition_and_only_verify_once(self):
        for claim in ("계획 인원은 1,200명이다.", "참여율은 8.3%다.", "2025년 4분기 평균 기간은 12.5일이다.",
                      "참여자는 20명이다.", "참여자는 20명이 아니다.", "요금은 10달러가 아니다.",
                      "3명/일", "원/kg", "표본은 3명/일로 정했다.", "단가는 10원/kg 수준이다.",
                      "인원은 3명/시간으로 제한된다.", "단가는 10USD/kg 수준이다.",
                      "속도는 10km/h로 제한했다.", "가격은 10달러/KG 수준이다."):
            with self.subTest(claim=claim):
                workflow = self.workflow(decompose=True)
                result = workflow.run(ClaimReviewTask("req", [claim], [t04.DOCUMENT]))
                self.assertEqual(self.client.requests, [])
                self.assertEqual(len(self.verifier.calls), 1)
                self.assertEqual(result.model_calls, 1)

    def test_compound_claims_decompose_once_before_verification(self):
        for claim, atoms in (
            ("기온은 상승했으나 강수량은 감소했다.", ["기온은 상승했다.", "강수량은 감소했다."]),
            ("신청자 40명 중 12명이 합격했다.", ["신청자는 40명이다.", "12명이 합격했다."]),
            ("접수와 상담을 진행한다.", ["접수를 진행한다.", "상담을 진행한다."]),
        ):
            with self.subTest(claim=claim):
                workflow = self.workflow(respond=t04.decomposition(*atoms), decompose=True)
                result = workflow.run(ClaimReviewTask("req", [claim], [t04.DOCUMENT]))
                self.assertEqual(len(self.client.requests), 1)
                self.assertEqual(self.retriever.questions, atoms)
                self.assertEqual(result.model_calls, 3)


class TableScopeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.library = Path(directory.name)
        pdf = self.library / "visits.pdf"
        pdf.write_bytes(b"%PDF-1.4 review fixture")
        version = hashlib.sha256(pdf.read_bytes()).hexdigest()
        text = "방문객 수 2024년 2025년 서울 120 140"

        def source(label):
            return ref("table", text.index(label), label)

        cells = [
            dict(value=value, source_cell=source(value), row_header_sources=[source("서울")],
                 column_header_sources=[source("방문객 수"), source(year)])
            for year, value in (("2024년", "120"), ("2025년", "140"))
        ]
        block = dict(block_id="table", pdf_page=PAGE, text=text, source_locator=LOCATOR)
        self.chunk = dict(chunk_id="c", doc_id="doc", version_sha256=version, pdf_pages=[PAGE], text=text,
                          source_span_layout="contiguous_original_window", review_required=True,
                          source_spans=[source(text)["source_span"]], table_context=dict(cells=cells))
        self.demo = SimpleNamespace(pdf=pdf, version=version, doc_id="doc", chunks=[self.chunk],
                                    blocks={"table": block}, lookup={"c": self.chunk},
                                    info=lambda: dict(pdf_name=pdf.name, page_count=PAGE, chunk_count=1, block_count=1))

    def open_workspace(self):
        workspace = Workspace(self.library, None, seed=self.demo)
        self.addCleanup(workspace.close)
        return workspace

    def test_reviewed_budget_titles_do_not_confirm_aggregation_scope(self):
        definition = comparison.spec().data.spec
        bundles = []
        self.demo.chunks.clear()
        self.demo.lookup.clear()
        for target, value in zip(definition.targets, ("4,532", "4,566")):
            year = target.period.value
            text = f"예산(백만원) / {year}년\n경상운영비: {value}"
            bundle = comparison.evidence(target, text)
            bundles.append(bundle)
            key = bundle.evidence_bundle.evidence_items[0].chunk_id
            self.demo.blocks[key] = dict(block_id=key, pdf_page=PAGE, text=text, source_locator=LOCATOR)
            chunk = dict(self.chunk, chunk_id=key, text=text, table_context={"title": "예산"},
                         source_spans=[ref(key, 0, text)["source_span"]])
            self.demo.chunks.append(chunk)
            self.demo.lookup[key] = chunk
        workspace = self.open_workspace()
        for entry in workspace.review_queue(workspace.seed_key)["entries"]:
            decision = workspace.decide_review(workspace.seed_key, entry["chunk_id"], entry["fingerprint"], True)
            self.assertEqual(entry["suggested_table_scope"], "예산")
            self.assertIsNone(decision["human_review"]["table_scope"])
        workspace = self.open_workspace()
        approvals = workspace._review_approvals(workspace.seed_key, self.demo)
        for bundle in bundles:
            item = bundle.evidence_bundle.evidence_items[0]
            item.human_review = approvals[item.chunk_id]
        result = CheckComparabilityNode(comparison.Client()).run("test", definition, bundles)
        self.assertEqual([reason.code for reason in result.data.insufficiency_reasons],
                         ["AGGREGATION_SCOPE_UNKNOWN"])
        self.assertIsNone(result.data.conversion_plan)
        # An old, auto-filled caption is also unconfirmed when restored.
        for review in workspace.records[workspace.seed_key]["human_approvals"].values():
            review["table_scope"] = "예산"
        restored = workspace._review_approvals(workspace.seed_key, self.demo)
        self.assertEqual(len(restored), 2)
        self.assertTrue(all(review["table_scope"] is None for review in restored.values()))

    def test_header_scope_and_explicit_legacy_scopes_survive_reopening(self):
        workspace = self.open_workspace()
        key = workspace.seed_key
        fingerprint = workspace.review_queue(key)["entries"][0]["fingerprint"]
        for explicit in (None, "방문객 수", "지출", "수입", "기관 전체"):
            workspace.decide_review(key, "c", fingerprint, True, table_scope=explicit)
            workspace = self.open_workspace()
            entry, = workspace.review_queue(key, status="approved")["entries"]
            self.assertEqual(entry["suggested_table_scope"], "방문객 수")
            self.assertEqual(entry["human_review"]["table_scope"], explicit)
        with self.assertRaises(ValueError):
            workspace.decide_review(key, "c", fingerprint, True, table_scope="임의 범위")
        workspace.records[key]["human_approvals"]["c"]["table_scope"] = "임의 범위"
        self.assertEqual(workspace.review_queue(key, status="approved")["total"], 0)

    def test_title_precedes_headers_and_unanchored_cells_cannot_supply_scope(self):
        context = self.chunk["table_context"]
        context["title"] = "지역별 방문 통계"
        self.assertEqual(_table_scope(self.chunk, self.demo.blocks), context["title"])
        context["title_source"] = {"block_id": "missing"}
        self.assertEqual(_table_scope(self.chunk, self.demo.blocks), "방문객 수")
        del context["title"]
        context["cells"][0]["value"] = "999"
        self.assertIsNone(_table_scope(self.chunk, self.demo.blocks))
