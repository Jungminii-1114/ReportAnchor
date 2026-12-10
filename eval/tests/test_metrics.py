"""채점 함수 단위 테스트. 엔진 없이 저장된 결과 형식만으로 돈다."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.common import evidence_matches, groups_satisfied, norm, validate_questions  # noqa: E402
from harness.metrics import (context_metrics, executed_tasks, rank_metrics, score_agent,  # noqa: E402
                             score_controlled_claim, score_table_cell)
from harness.stats import bootstrap_ci, macro_f1, mcnemar_exact, percentile  # noqa: E402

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
        self.assertEqual((metrics["recall@1"], metrics["recall@3"], metrics["mrr"]), (False, True, 0.5))
        lost = context_metrics(EV, candidates, [{"pages": [1], "text": "무관"}])
        self.assertEqual((lost["context_all"], lost["context_lost"]), (False, 1))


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


class LabelValidationTest(unittest.TestCase):
    def test_examples_are_valid(self):
        from harness.common import read_jsonl
        rows = read_jsonl(Path(__file__).resolve().parents[1] / "labels" / "questions.example.jsonl")
        self.assertEqual(validate_questions(rows), [])
        self.assertTrue(validate_questions([{"qid": "a", "task": "T-09", "question": "x"}]))


if __name__ == "__main__":
    unittest.main()
