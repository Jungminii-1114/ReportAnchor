import unittest

from rag.contracts import DocumentRef
from rag.workflows.document_summary import SummaryDocument, split_summary_and_amounts, summarize_document


def block(key, page, text, *, review=False, doc_id="example"):
    return dict(block_id=key, doc_id=doc_id, version_sha256="v1", pdf_page=page, text=text,
                source_locator=dict(type="pdf_page_bbox", pdf_page=page, bbox=[1, 2, 3, 4]),
                review_required=review)


class DocumentSummaryTests(unittest.TestCase):
    def test_visits_physical_pages_and_preserves_scope_and_citations(self):
        blocks = {
            "intro": block("intro", 1, "Ⅰ\n2025년 사업계획"),
            "plan": block("plan", 1, "  연구사업 지원과 통합 데이터 플랫폼 구축을 추진한다.  "),
            "unreviewed": block("unreviewed", 2, "아직 검토하지 않은 37,000백만원.", review=True),
            "budget": block("budget", 4, "총예산은 2024년 100백만원에서 2025년 125백만원으로 증가한다."),
            "other": block("other", 5, "다른 PDF 원문", doc_id="outside"),
        }
        doc = SummaryDocument(DocumentRef("example", "v1"), "업무계획", 5)
        summary = summarize_document(doc, blocks)
        self.assertEqual(summary.examined_pages, [1, 2, 4])
        self.assertEqual(summary.unavailable_pages, [3, 5])
        self.assertEqual([page.pdf_page for page in summary.pages], [1, 2, 3, 4, 5])
        self.assertEqual(summary.pages[1].status, "text_extraction")
        self.assertEqual(summary.pages[1].pending_spans, 0)
        self.assertEqual(summary.pages[2].status, "no_extracted_text")
        quotes = {p.ref:p for page in summary.pages for p in page.passages}
        self.assertTrue(any("125백만원" in quotes[ref].text for ref in summary.themes[1]["passage_refs"]))
        for p in quotes.values():
            ref = p.source_ref
            self.assertEqual(p.text, blocks[ref["block_id"]]["text"][ref["start_offset"]:ref["end_offset"]])
            self.assertEqual(p.pdf_page, ref["source_locator"]["pdf_page"])

    def test_extracted_span_is_summarized_without_approval(self):
        text = "사업 지원 확대를 추진한다.\n검토하지 않은 후속 수치다."
        approved = "사업 지원 확대를 추진한다."
        raw = block("reviewed", 1, text, review=True)
        chunk = dict(chunk_id="extract", doc_id="example", version_sha256="v1", review_required=True,
                     source_spans=[dict(block_id="reviewed", start_char=0, end_char=len(approved), pdf_page=1)])
        doc = SummaryDocument(DocumentRef("example", "v1"), "문서", 1)
        original = summarize_document(doc, {"reviewed": raw}, [chunk])
        self.assertEqual(original.status, "complete")
        passage, = original.pages[0].passages
        self.assertEqual(passage.text, approved)
        self.assertFalse(passage.source_ref["human_reviewed"])
        checked = summarize_document(doc, {"reviewed": raw}, [chunk], {"extract": {"fingerprint": "test"}})
        passage, = checked.pages[0].passages
        self.assertEqual(passage.text, approved)
        self.assertTrue(passage.source_ref["human_reviewed"])
        self.assertEqual(checked.pages[0].status, "text_extraction")

    def test_reports_unknown_page_count_and_splits_known_compound_request(self):
        raw = block("b", 2, "사업 계획을 추진한다.")
        result = summarize_document(SummaryDocument(DocumentRef("example", "v1"), "문서", None), {"b": raw})
        self.assertEqual(result.status, "coverage_unknown")
        self.assertIsNone(result.page_count)
        question = "사업 계획과 예산을 구분해 요약하고, 경상운영비 표의 2024·2025 금액을 따로 적어줘."
        self.assertEqual(split_summary_and_amounts(question),
                         ("사업 계획과 예산을 구분해 요약", "2024년 경상운영비 총액과 2025년 경상운영비 총액을 각각 알려줘."))
