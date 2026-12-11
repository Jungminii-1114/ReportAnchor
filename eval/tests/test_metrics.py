"""채점 함수 단위 테스트. 엔진 없이 저장된 결과 형식만으로 돈다."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.common import evidence_matches, groups_satisfied, norm, validate_questions  # noqa: E402
from harness.metrics import (_numbers_present, citation_coverage, context_metrics, executed_tasks,  # noqa: E402
                             rank_metrics, score_agent, score_controlled_claim, score_table_cell,
                             value_citations_ok)
from harness.stats import bootstrap_ci, macro_f1, mcnemar_exact, percentile, wilson_ci  # noqa: E402

EV = [{"page": 3, "terms": [["경상운영비"], ["4,532", "4532"]]}]


def paragraph(*texts):
    return {"type": "paragraph", "segments": [{"text": t, "cite": []} for t in texts]}


class NormalizeTest(unittest.TestCase):
    def test_numbers_years_and_spaces(self):
        self.assertEqual(norm("’24년 4,532 백만원"), norm("2024년4532백만원"))
        self.assertTrue(groups_satisfied([["주관기관"], ["중소", "중견"]], "주관기관: AI 중견기업"))
        self.assertFalse(groups_satisfied([["주관기관"], ["대기업"]], "주관기관: AI 중견기업"))

    def test_evidence_needs_page_and_all_groups(self):
        self.assertTrue(evidence_matches(EV[0], [3], "2024년 경상운영비 4,532백만원"))
        self.assertFalse(evidence_matches(EV[0], [4], "2024년 경상운영비 4,532백만원"))
        self.assertFalse(evidence_matches(EV[0], [3], "경상운영비 4,566"))


class RetrievalMetricTest(unittest.TestCase):
    def test_rank_and_context(self):
        candidates = [{"pages": [1], "text": "무관"}, {"pages": [3], "text": "경상운영비 4,532"}]
        metrics = rank_metrics(EV, candidates)
        self.assertEqual((metrics["hit@1"], metrics["hit@3"], metrics["mrr"]), (False, True, 0.5))
        lost = context_metrics(EV, candidates, [{"pages": [1], "text": "무관"}])
        self.assertEqual((lost["context_all"], lost["context_lost"]), (False, 1))

    def test_same_page_and_terms_from_another_document_are_not_evidence(self):
        versions = {"1111111111111111": "D1", "2222222222222222": "D2"}
        wrong = {"chunk_id": "doc_2222222222222222:c1", "pages": [3], "text": "경상운영비 4,532"}
        right = {**wrong, "chunk_id": "doc_1111111111111111:c2"}

        with self.subTest("근거의 doc과 다른 문서 청크는 순위·문맥에서 제외"):
            evidence = [{**EV[0], "doc": "D1"}]
            ranked = rank_metrics(evidence, [wrong, right], versions=versions, docs=["D1", "D2"])
            self.assertFalse(ranked["hit@1"])
            self.assertEqual((ranked["first_hit_rank"], ranked["mrr"]), (2, 0.5))
            context = context_metrics(evidence, [wrong, right], [wrong], versions=versions, docs=["D1", "D2"])
            self.assertFalse(context["context_any"])
            self.assertEqual(context["context_lost"], 1)

        with self.subTest("근거에 doc이 없으면 질문 doc_ids와 비교"):
            self.assertFalse(rank_metrics(EV, [wrong], versions=versions, docs=["D1"])["hit@1"])
            self.assertTrue(rank_metrics(EV, [right], versions=versions, docs=["D1"])["hit@1"])

        with self.subTest("문서를 모르는 청크나 문서 정보 없는 질문은 문서를 보지 않음"):
            unknown = {**wrong, "chunk_id": "doc_cccccccccccccccc:c1"}
            self.assertTrue(rank_metrics(EV, [unknown], versions=versions, docs=["D1"])["hit@1"])
            self.assertTrue(evidence_matches(EV[0], [3], wrong["text"], doc="D2"))

    def test_evidence_recall_counts_groups_without_counting_duplicate_hits(self):
        evidence = [*EV, {"page": 4, "terms": [["운영비"], ["4,566"]]}]
        first = {"pages": [3], "text": "경상운영비 4,532"}
        second = {"pages": [4], "text": "경상운영비 4,566"}
        ranked = rank_metrics(evidence, [first, first, second], ks=(1, 2, 3))
        self.assertTrue(ranked["hit@1"])
        self.assertEqual((ranked["evidence_recall@1"], ranked["evidence_recall@2"]), (0.5, 0.5))
        self.assertFalse(ranked["all@2"])
        self.assertEqual(ranked["evidence_recall@3"], 1.0)
        self.assertTrue(ranked["all@3"])


class AgentMetricTest(unittest.TestCase):
    def run_of(self, result, wall_ms=1000):
        return {"status": "completed", "result": result, "wall_ms": wall_ms, "repeat": 0}

    def test_t01_correct_and_citation(self):
        question = {"qid": "q", "task": "T-01", "doc_ids": ["D1"], "gold": {"key_facts": [["4,532"]]}, "evidence": EV}
        result = {"thread_status": "complete", "route": "T-01", "verified_claims": [{"claim_text": "4,532백만원"}],
                  "answer": {"blocks": [paragraph("2024년 경상운영비는 4,532백만원이다.")],
                             "citations": [{"document_id": "d_x", "page": 3}, {"document_id": "d_x", "page": 9}]}}
        row = score_agent(question, self.run_of(result), {"d_x": "D1"})
        self.assertEqual(row["outcome"], "correct")
        self.assertEqual((row["citation_precision"], row["citation_recall"]), (0.5, 1.0))
        self.assertFalse(row["task_success"])  # 엉뚱한 쪽 인용이 있으면 성공으로 치지 않는다

    def test_abstention_is_scored_by_answerability(self):
        held = {"thread_status": "insufficient", "route": "T-01", "verified_claims": [], "answer": {"blocks": []}}
        no = {"qid": "n", "task": "T-01", "answerable": "no", "gold": {}}
        yes = {"qid": "y", "task": "T-01", "answerable": "yes", "gold": {"key_facts": ["x"]}}
        self.assertEqual(score_agent(no, self.run_of(held), {})["outcome"], "correct_abstain")
        self.assertEqual(score_agent(yes, self.run_of(held), {})["outcome"], "over_abstain")

    def test_multi_task_order_from_headings(self):
        result = {"thread_status": "complete", "route": "T-01", "answer": {"blocks": [
            paragraph("[문서 질의]"), paragraph("4,532"), paragraph("[정량 비교]"), paragraph("34 증가")]}}
        self.assertEqual(executed_tasks(result), ["T-01", "T-03"])
        question = {"qid": "m", "task": "multi", "gold": {"tasks": ["T-01", "T-03"]}}
        self.assertTrue(score_agent(question, self.run_of(result), {})["completed_in_order"])

    def test_t02_condition_matching(self):
        question = {"qid": "c", "task": "T-02", "gold": {"conditions": [
            {"text": "주관기관 중소기업", "terms": [["주관기관"]], "verdict": "met"},
            {"text": "참여기관 수", "terms": [["참여기관"]], "verdict": "undetermined"}]}}
        result = {"thread_status": "complete", "route": "T-02", "answer": {"blocks": [{"type": "checklist", "summary": "",
                  "items": [{"label": "참여기관 3개 이하", "verdict": "met"}, {"label": "주관기관 중소기업", "verdict": "met"}]}]}}
        row = score_agent(question, self.run_of(result), {})
        self.assertEqual(row["verdict_pairs"], [("met", "met"), ("undetermined", "met")])
        self.assertEqual(row["outcome"], "wrong")

    def test_failed_run(self):
        self.assertEqual(score_agent({"qid": "f", "task": "T-01"}, {"status": "timeout"}, {})["outcome"], "failed")

    def test_t03_requires_value_in_each_attached_citation(self):
        question = {
            "qid": "comparison", "task": "T-03", "doc_ids": ["D1"],
            "gold": {"numbers": ["4,532", "4,566", "34"]},
            "evidence": [{"page": 3, "terms": [["경상운영비"], ["4,532"], ["4,566"]]}],
        }
        older = {"text": "2024년 경상운영비는 4,532백만원이다.", "cite": [1]}
        newer = {"text": "2025년 경상운영비는 4,566백만원이다.", "cite": [2]}
        calculation = {"text": "두 연도의 차이는 34백만원이다.", "cite": []}
        citations = [
            {"n": 1, "document_id": "d1", "page": 3, "quote": "2024년 경상운영비 4,532백만원"},
            {"n": 2, "document_id": "d1", "page": 3, "quote": "2025년 경상운영비 4,566백만원"},
        ]
        result = {"thread_status": "complete", "route": "T-03", "answer": {
            "blocks": [{"type": "comparison", "sentence": [older, newer, calculation]}],
            "citations": citations,
        }}
        row = score_agent(question, self.run_of(result), {"d1": "D1"})
        self.assertTrue(row["gold_number_presence"])
        self.assertTrue(row["value_citation_ok"])
        self.assertTrue(row["task_success"])
        self.assertEqual(row["quote_recall"], 0.0)
        self.assertEqual(row["citation_coverage"], 1.0)

        with self.subTest("두 금액에 똑같은 인용을 붙이면 실패"):
            newer["cite"] = [1]
            row = score_agent(question, self.run_of(result), {"d1": "D1"})
            self.assertTrue(row["gold_number_presence"])
            self.assertEqual(row["citation_precision"], 1.0)
            self.assertFalse(row["value_citation_ok"])
            self.assertFalse(row["task_success"])

        with self.subTest("정확한 금액이어도 다른 PDF의 인용이면 실패"):
            newer["cite"] = [2]
            citations[1]["document_id"] = "d2"
            row = score_agent(question, self.run_of(result), {"d1": "D1", "d2": "D2"})
            self.assertFalse(row["value_citation_ok"])
            self.assertFalse(row["task_success"])

    def test_citation_coverage_uses_original_numeric_segments_only(self):
        fact = {"text": "2024년 예산 100백만원", "cite": [1]}
        missing = {"text": "2025년 예산 125백만원", "cite": []}
        result = {"answer": {"blocks": [{"type": "comparison", "sentence": [
            fact, missing, {"text": "차이는 25백만원", "cite": []},
            {"text": "증감률은 25%", "cite": []}, {"text": "같은 기준이다.", "cite": []},
        ]}]}}
        self.assertEqual(citation_coverage(result), 0.5)
        self.assertIsNone(citation_coverage({"answer": {"blocks": [paragraph("숫자 없음")]}}))


class NumberBoundaryTest(unittest.TestCase):
    """평탄화된 표 줄은 숫자가 공백 하나로만 나뉜다. 공백을 지우고 찾으면 `2,607 2,638`이 한 숫자로 붙는다."""
    Q = {"doc_ids": ["D1"], "gold": {"numbers": ["2,607", "2,638", "31"]},
         "evidence": [{"page": 109, "terms": [["출연금"], ["2,607"], ["2,638"]]}]}

    def result(self, quote_2024, quote_2025):
        sentence = [{"text": "2024년 2,607백만원", "cite": [1]}, {"text": "2025년 2,638백만원", "cite": [2]},
                    {"text": "차이는 31백만원", "cite": []}]
        return {"answer": {"blocks": [{"type": "comparison", "sentence": sentence}],
                           "citations": [{"n": 1, "document_id": "d1", "page": 109, "quote": quote_2024},
                                         {"n": 2, "document_id": "d1", "page": 109, "quote": quote_2025}]}}

    def test_adjacent_table_values_keep_their_boundaries(self):
        row = "조달재원 출연금 2,607 2,638 31"
        self.assertTrue(value_citations_ok(self.Q, self.result(row, row), {"d1": "D1"}))
        self.assertTrue(_numbers_present(self.Q["gold"], "출연금 2,607 2,638 31"))
        self.assertTrue(_numbers_present({"numbers": ["2,638"]}, "A 2,607 2,638"))
        # 공백을 남겨도 경계 검사는 그대로: 더 긴 숫자의 일부는 맞힌 것이 아니다.
        self.assertFalse(_numbers_present(self.Q["gold"], "출연금 2,607 12,638 31"))


class VerificationMetricTest(unittest.TestCase):
    def test_controlled_claim(self):
        pair = {"pid": "p", "label": "contradicted", "variant": "number"}
        result = {"route": "T-04", "answer": {"blocks": [{"type": "claim_verdicts", "items": [{"verdict": "supported"}]}]}}
        row = score_controlled_claim(pair, {"result": result})
        self.assertTrue(row["published_unsupported"])
        routed_wrong = score_controlled_claim(pair, {"result": {"route": "T-01", "answer": {"blocks": []}}})
        self.assertEqual(routed_wrong["predicted"], "routing_error")


class TableMetricTest(unittest.TestCase):
    def test_cell_header_unit(self):
        gold = {"cid": "c", "doc": "D1", "page": 109, "row": ["경상운영비"], "col": ["24"], "value": "4,532", "unit": "백만원"}
        dump = {"cells": [{"page": 109, "value": "4532", "row": ["예산", "경상운영비"], "col": ["’24년"], "unit": "억원"}],
                "page_text": {"109": "경상운영비 4,532 4,566"}}
        row = score_table_cell(gold, dump)
        self.assertTrue(row["cell_strict"] and row["value_in_text"] and row["colocated"])
        self.assertEqual(row["unit_state"], "wrong")
        plain = score_table_cell(gold, {"cells": [], "page_text": {"109": "경상운영비\n4,532"}})
        self.assertEqual((plain["value_in_cells"], plain["colocated"]), (False, False))


class StatsTest(unittest.TestCase):
    def test_mcnemar_and_percentile(self):
        self.assertAlmostEqual(mcnemar_exact(0, 6), 0.03125)
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(percentile([1, 2, 3, 4], 0.5), 2.5)

    def test_macro_f1_skips_absent_classes(self):
        value, per = macro_f1([("supported", "supported"), ("contradicted", "supported")],
                              ("supported", "contradicted", "insufficient"))
        self.assertIsNone(per["insufficient"])
        self.assertAlmostEqual(value, (2 / 3 + 0) / 2)

    def test_bootstrap_is_deterministic(self):
        clusters = {i: [i % 2 == 0] for i in range(20)}
        first = bootstrap_ci(clusters, lambda rows: sum(rows) / len(rows))
        self.assertEqual(first, bootstrap_ci(clusters, lambda rows: sum(rows) / len(rows)))
        self.assertLess(first[0], 0.5)
        self.assertGreater(first[1], 0.5)

    def test_wilson_interval_uses_binomial_counts(self):
        lower, upper = wilson_ci(14, 38)
        self.assertAlmostEqual(lower, 0.234, places=3)
        self.assertAlmostEqual(upper, 0.527, places=3)
        self.assertEqual(wilson_ci(0, 0), (None, None))


class LabelValidationTest(unittest.TestCase):
    def test_examples_are_valid(self):
        from harness.common import read_jsonl
        rows = read_jsonl(Path(__file__).resolve().parents[1] / "labels" / "questions.example.jsonl")
        self.assertEqual(validate_questions(rows), [])
        self.assertTrue(validate_questions([{"qid": "a", "task": "T-09", "question": "x"}]))


if __name__ == "__main__":
    unittest.main()
