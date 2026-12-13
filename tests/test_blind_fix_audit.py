"""금붕어 감사(블라인드 결함 수정분)에서 나온 문제의 회귀 테스트. 오프라인 단위 테스트만 쓴다."""
import unittest
from types import SimpleNamespace

from rag.web.document_scope import ScopeDocument, resolve_document_scope
from rag.web.query_router import claim_request, yes_no_question
from rag.workflows.summary_writer import _context_mismatch


def excerpt(text):
    return {"r": SimpleNamespace(kind="text", pdf_page=1, text=text, ref="r")}


class SummaryContextTests(unittest.TestCase):
    def check(self, source, generated):
        return _context_mismatch(generated, ["r"], excerpt(source))

    def test_swapped_year_values_are_rejected(self):
        source = "이용률은 2023년 10%, 2024년 20%였다."
        self.assertEqual(self.check(source, "이용률은 2023년 20%, 2024년 10%였다."), "year_mismatch")
        self.assertIsNone(self.check(source, source))

    def test_metric_after_the_number_is_checked(self):
        self.assertEqual(self.check("17%는 이용률이다.", "17%는 해지율이다."), "metric_mismatch")
        self.assertIsNone(self.check("17%는 이용률이다.", "17%는 이용률이다."))

    def test_year_only_comparison_keeps_its_metric(self):
        source = "흡연율은 2024년과 유사했다."
        self.assertEqual(self.check(source, "음주율은 2024년과 유사했다."), "metric_mismatch")
        self.assertIsNone(self.check(source, source))

    def test_ordinary_sentences_still_pass(self):
        self.assertIsNone(self.check("2025년 현재음주율은 남학생 9.8%이다.", "2025년 조사 결과가 발표되었다."))
        self.assertIsNone(self.check("사업 예산은 1,200백만원이다.", "사업 예산은 1,200백만원이다."))


def document(key, title):
    return ScopeDocument(key, f"{key}_report.pdf", content_title=title)


class ContentScopeTests(unittest.TestCase):
    selected = [document("H1", "국민생활실태조사 성인 결과"), document("H2", "청소년건강행태조사 2025년 주요결과")]

    def test_questions_about_several_documents_are_not_narrowed(self):
        for question in ("두 문서 모두에서 청소년을 언급하나요?", "각 문서의 청소년 관련 내용을 비교해줘"):
            self.assertEqual(resolve_document_scope(question, self.selected).executed, ["H1", "H2"], question)

    def test_single_topic_question_is_narrowed(self):
        result = resolve_document_scope("청소년 건강조사 문서가 무슨 내용인지 알려줘", self.selected)
        self.assertEqual((result.executed, result.matched_by), (["H2"], "content"))


class YesNoQuestionTests(unittest.TestCase):
    def test_identifiers_and_years_are_not_quantities(self):
        self.assertTrue(yes_no_question("H1 문서에서 무조건 C등급이 맞아?"))
        self.assertTrue(yes_no_question("2025년 기준으로 신고 대상이 맞아?"))
        self.assertTrue(yes_no_question("대상인 게 맞죠?"))

    def test_quantity_confirmations_stay_claims(self):
        self.assertFalse(yes_no_question("2025년 예산이 1,200백만원이 맞아?"))
        self.assertEqual(claim_request("2025년 예산이 1,200백만원이 맞아?"), "2025년 예산이 1,200백만원이다.")


if __name__ == "__main__":
    unittest.main()


# ---- 3개 페르소나 수정분 감사 회귀 ----
from rag.workflows.claim_verification import Verdict  # noqa: E402
import test_t04_claim_verification_v2 as t04  # noqa: E402
from test_t04_claim_verification_v2 import anchored_chunk, block, build_chunk_lookup, document_task  # noqa: E402

SINGLE = "single_occurrence_uncorroborated"


class SingleOccurrenceAuditTests(unittest.TestCase):
    """원문 기재 표시는 주장 문장이 발췌에 그대로 있고 그 위치를 인용할 수 있을 때만 붙는다."""
    workflow = t04.ClaimVerificationTests.workflow

    def run_claim(self, text, claim, mutate=None):
        def respond(payload):
            return {"claims": [dict(claim_text=claim, origin_refs=[row["ref"] for row in payload["passages"]],
                                    kind="fact")]}
        workflow = self.workflow(block("b", 1, text), respond=respond)
        if mutate:
            mutate(workflow)
        parent, = workflow.run(document_task()).findings
        return parent, parent.atoms[0]

    def test_changed_figure_is_not_marked_as_written_in_the_source(self):
        parent, atom = self.run_claim("매출은 10억원이다.", "매출은 90억원이다.")
        self.assertEqual(atom.verdict, Verdict.INSUFFICIENT)
        self.assertNotIn(SINGLE, atom.reason_codes + parent.reason_codes)
        self.assertIsNone(atom.evidence_note)
        self.assertEqual(atom.origin_sources, [])

    def test_origin_cites_only_the_claim_sentence_in_a_shared_block(self):
        text = "매출은 10억원이다. 신청은 온라인으로 받는다."
        parent, atom = self.run_claim(text, "매출은 10억원이다.")
        self.assertEqual(atom.evidence_note, SINGLE)
        ref, = [ref for source in atom.origin_sources for ref in source.source_refs]
        self.assertEqual(text[ref["start_offset"]:ref["end_offset"]], "매출은 10억원이다.")

    def test_origin_that_cannot_be_cited_is_not_marked(self):
        text = "지역센터는 온라인 신청을 받는다."

        def partial(workflow):
            chunk = anchored_chunk(workflow.blocks["b"])
            chunk["source_spans"][0].update(start_char=0, end_char=5)
            workflow.chunks = build_chunk_lookup([chunk])
            workflow.retriever.chunks = [chunk]
        parent, atom = self.run_claim(text, text, partial)
        self.assertNotIn(SINGLE, atom.reason_codes)
        self.assertEqual(atom.origin_sources, [])


class SourcePrefixAuditTests(unittest.TestCase):
    def test_conditions_in_the_prefix_are_kept(self):
        cases = {
            "2024년 서울 조사에서 표본이 100명이라는 게 사실이야?": "2024년 서울 조사에서 표본이 100명이다.",
            "2024년 조사에서는 표본이 100명이라는 게 사실이야?": "2024년 조사에서는 표본이 100명이다.",
            "관광 보고서에서 평균 체재기간이 12.5일이라는 게 사실이야?": "평균 체재기간이 12.5일이다.",
            "H4 문서에서 체재기간이 6.3일인 게 맞나요?": "체재기간이 6.3일이다.",
        }
        for question, statement in cases.items():
            self.assertEqual(claim_request(question), statement, question)
