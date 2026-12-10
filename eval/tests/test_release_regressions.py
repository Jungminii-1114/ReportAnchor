import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.metrics import score_agent
from rag.contracts import EvidenceItem
from rag.nodes._claim_guards import withhold_reason
from rag.web.query_router import claim_request, criteria_request


class ReleaseRegressions(unittest.TestCase):
    def test_explicit_condition_review_and_quoted_claim(self):
        self.assertTrue(criteria_request("증가율이 5% 이하이고 비용이 늘지 않았는지 검토해 줘"))
        self.assertFalse(criteria_request("전체 요약하고 증감률을 비교해 줘"))
        self.assertEqual(claim_request('다음 주장이 맞는지 확인해 줘: "계획은 6월이다."'), "계획은 6월이다.")

    def test_missing_rate_and_conflicting_currency_do_not_pass_grounding(self):
        item = EvidenceItem("c", "d", "v", 1, "총예산 증가율은 6.1%다.\n예산(백만원)\n2,638\n",
                            [{"pdf_page": 1}], False)
        self.assertIn("비율", withhold_reason("총예산 증가율은 5% 이하이다.", [item]))
        self.assertIn("단위", withhold_reason("출연금은 2,638억원이다.", [item]))
        self.assertIsNone(withhold_reason("출연금은 2,638백만원이다.", [item]))

    def test_opposite_direction_requires_a_consistent_row_and_subject(self):
        item = EvidenceItem("c", "d", "v", 1, "기타수입\n60\n39\n△21 ∘ 감액\n",
                            [{"pdf_page": 1}], False)
        self.assertIn("증감 방향", withhold_reason("기타수입은 전년보다 21백만원 늘었다.", [item]))
        self.assertIsNone(withhold_reason("기타수입은 전년보다 21백만원 줄었다.", [item]))
        self.assertIsNone(withhold_reason("다른 예산은 전년보다 21백만원 늘었다.", [item]))

    def test_source_quote_and_route_are_required_for_success(self):
        question = {"qid": "p", "task": "T-01", "doc_ids": ["D1"], "gold": {"numbers": ["5"]},
                    "evidence": [{"page": 2, "terms": [["금액"], ["5"]]}]}
        result = {"route": "T-01", "thread_status": "complete", "summary_text": "금액은 5원이에요.",
                  "answer": {"citations": [{"document_id": "id", "page": 2, "quote": "무관한 문장"}]}}
        run = {"status": "completed", "result": result}
        self.assertFalse(score_agent(question, run, {"id": "D1"})["task_success"])
        result["answer"]["citations"][0]["quote"] = "금액 5원"
        self.assertTrue(score_agent(question, run, {"id": "D1"})["task_success"])
        result["summary_text"] = "금액은 15원이에요."
        self.assertFalse(score_agent(question, run, {"id": "D1"})["task_success"])
        result["thread_status"] = "error"
        self.assertEqual(score_agent(question, run, {"id": "D1"})["outcome"], "failed")
