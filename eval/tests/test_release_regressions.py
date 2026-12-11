import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.metrics import score_agent
from rag.contracts import ContextSpan, DraftClaim, EvidenceItem, Verdict
from rag.nodes._claim_guards import withhold_reason
from rag.nodes._source_amounts import verify_source_amount
from rag.web import query_router
from rag.web.query_router import claim_request

# The first four tests cover the rules still under review in PR #75, so they wait for that code.
needs_pr75 = unittest.skipUnless(hasattr(query_router, "criteria_request"), "requires the rules in PR #75")


class ReleaseRegressions(unittest.TestCase):
    @needs_pr75
    def test_explicit_condition_review_and_quoted_claim(self):
        self.assertTrue(query_router.criteria_request("증가율이 5% 이하이고 비용이 늘지 않았는지 검토해 줘"))
        self.assertFalse(query_router.criteria_request("전체 요약하고 증감률을 비교해 줘"))
        self.assertEqual(claim_request('다음 주장이 맞는지 확인해 줘: "계획은 6월이다."'), "계획은 6월이다.")

    @needs_pr75
    def test_missing_rate_and_conflicting_currency_do_not_pass_grounding(self):
        item = EvidenceItem("c", "d", "v", 1, "총예산 증가율은 6.1%다.\n예산(백만원)\n2,638\n",
                            [{"pdf_page": 1}], False)
        self.assertIn("비율", withhold_reason("총예산 증가율은 5% 이하이다.", [item]))
        self.assertIn("단위", withhold_reason("출연금은 2,638억원이다.", [item]))
        self.assertIsNone(withhold_reason("출연금은 2,638백만원이다.", [item]))

    @needs_pr75
    def test_opposite_direction_requires_a_consistent_row_and_subject(self):
        item = EvidenceItem("c", "d", "v", 1, "기타수입\n60\n39\n△21 ∘ 감액\n",
                            [{"pdf_page": 1}], False)
        self.assertIn("증감 방향", withhold_reason("기타수입은 전년보다 21백만원 늘었다.", [item]))
        self.assertIsNone(withhold_reason("기타수입은 전년보다 21백만원 줄었다.", [item]))
        self.assertIsNone(withhold_reason("다른 예산은 전년보다 21백만원 늘었다.", [item]))

    @needs_pr75
    def test_directional_proof_accepts_natural_prior_year_comparison(self):
        text = "운영비 (2024년) 1,914백만원 → (2025년) 1,765백만원, △149백만원 감"
        locator = {"pdf_page": 4}
        item = EvidenceItem("c", "d", "v", 1, text, [], False,
                            [ContextSpan("b", 0, len(text), 0, locator, len(text))])
        blocks = {"b": {"doc_id": "d", "version_sha256": "v", "pdf_page": 4,
                        "source_locator": locator, "text": text}}
        for word in ("전년보다", "전년도 대비", "작년보다"):
            with self.subTest(word=word):
                claim = DraftClaim("x", f"2025년 운영비는 {word} 149백만원 늘었다.", ["c"])
                contradicted = verify_source_amount(claim, [item], blocks)
                self.assertEqual(contradicted.verdict, Verdict.CONTRADICTED)
                self.assertEqual(contradicted.source_refs["c"][0]["source_locator"], locator)
                reverse = DraftClaim("x", f"2025년 운영비는 {word} 149백만원 줄었다.", ["c"])
                self.assertEqual(verify_source_amount(reverse, [item], blocks).verdict, Verdict.SUPPORTED)
        wrong_year = DraftClaim("x", "2024년 운영비는 전년보다 149백만원 늘었다.", ["c"])
        self.assertIsNone(verify_source_amount(wrong_year, [item], blocks))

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
