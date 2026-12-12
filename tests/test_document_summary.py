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
        self.assertEqual(summary.themes, [])
        self.assertTrue(any("125백만원" in quotes[ref].text
                            for section in summary.sections for ref in section["passage_refs"]))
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


class SummarySelectionTests(unittest.TestCase):
    def summarize(self, blocks, pages):
        return summarize_document(SummaryDocument(DocumentRef("example", "v1"), "문서", pages), blocks)

    def test_table_of_contents_becomes_a_verbatim_outline_section(self):
        blocks = {f"t{i}": block(f"t{i}", 2, text) for i, text in enumerate(
            ["순 서", "Ⅰ. 정책 추진 방향··········· 1", "1. 국민안전······ 4", "2. 지방시대 ········ 7"])}
        blocks["body"] = block("body", 3, "Ⅰ. 정책 추진 방향")
        blocks["plan"] = block("plan", 3, "ㅇ 재난 대응 체계를 구축하고 현장 지원을 확대한다.")
        summary = self.summarize(blocks, 3)
        outline = summary.sections[0]
        self.assertEqual(outline["title"], "문서 목차")
        quotes = {p.ref: p for page in summary.pages for p in page.passages}
        texts = [quotes[ref].text for ref in outline["passage_refs"]]
        self.assertEqual(texts, ["Ⅰ. 정책 추진 방향", "1. 국민안전", "2. 지방시대"])
        for ref in outline["passage_refs"]:
            source = quotes[ref].source_ref
            self.assertEqual(blocks[source["block_id"]]["text"][source["start_offset"]:source["end_offset"]],
                             quotes[ref].text)
        # Outline entries are not reused as chapter excerpts or plan themes.
        for section in summary.sections[1:] + summary.themes:
            self.assertFalse(set(section["passage_refs"]) & set(outline["passage_refs"]))

    def test_fewer_than_three_dot_leader_lines_are_not_an_outline(self):
        blocks = {"a": block("a", 1, "1. 개요······ 1"), "b": block("b", 1, "2. 계획······ 3"),
                  "c": block("c", 1, "사업 지원 확대를 추진한다.")}
        self.assertNotIn("문서 목차", [s["title"] for s in self.summarize(blocks, 1).sections])

    def test_footnotes_page_numbers_and_cover_patterns_are_not_excerpts(self):
        blocks = {
            "cover": block("cover", 1, " ".join(["2025"] * 12) + " 주요업무"),
            "note": block("note", 2, "* 공무직 중 반일제 환경미화 6인×0.5인으로 산정"),
            "source": block("source", 2, "※ 기관운영계획서(’22.6) 참고"),
            "number": block("number", 2, "- 1 -"),
            "plan": block("plan", 2, "ㅇ 국가 연구개발 지원 체계를 구축하고 성과 확산을 추진한다."),
        }
        summary = self.summarize(blocks, 2)
        chosen = {p.source_ref["block_id"] for page in summary.pages for p in page.passages}
        self.assertEqual(chosen, {"plan"})

    def test_chapter_heading_is_not_repeated_as_its_excerpt(self):
        # Running headers often repeat the chapter title as a second block on the same page.
        blocks = {"head": block("head", 1, "Ⅱ. 2025년 주요 추진과제"),
                  "repeat": block("repeat", 1, "Ⅱ. 2025년 주요 추진과제"),
                  "plan": block("plan", 1, "ㅇ 재난안전 관리체계를 고도화하고 현장 대응을 지원한다.")}
        section, = self.summarize(blocks, 1).sections
        self.assertEqual(section["title"], "Ⅱ. 2025년 주요 추진과제")
        quotes = {p.ref: p.text for page in self.summarize(blocks, 1).pages for p in page.passages}
        self.assertNotIn("Ⅱ. 2025년 주요 추진과제", [quotes[r] for r in section["passage_refs"]])

    def test_long_chapter_is_sampled_from_more_windows(self):
        blocks = {"head": block("head", 1, "Ⅳ. 사업계획")}
        for page in range(1, 31):
            blocks[f"p{page}"] = block(f"p{page}", page, f"ㅇ 제{page}과제 연구 지원 체계를 구축하고 성과를 확산한다.")
        section, = self.summarize(blocks, 30).sections
        pages = sorted({int(ref.split(":")[0][1:]) for ref in section["passage_refs"]})
        self.assertEqual(len(pages), 5)
        self.assertLess(pages[0], 7)
        self.assertGreater(pages[-1], 24)
