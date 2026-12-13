"""Offline T-05 regressions using synthetic passages and PDF bookmarks."""
import unittest
from dataclasses import replace

from rag.workflows.document_summary import _boundaries
from rag.workflows.summary_writer import (
    GroundedSummaryWriter, LOCAL_SUMMARY_BUDGET, OutputFormat, SummarySentence, WrittenSummary, relayout,
)
from test_t05_summary_workflow import KEY, Client, Verifier, block, summarize


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.blocks = {
            "a": block(1, "2024년 이용률은 17%다."),
            "b": block(2, "결과를 공개한다."),
            "c": block(3, "결과를   공개한다."),
        }
        self.summary = summarize(self.blocks, 3)
        self.refs = [page.passages[0].ref for page in self.summary.pages]

    def write(self, sentences, verify_calls=4):
        client = Client()
        client.reduce_result = [
            {"text": text, "parent_claim_ids": [f"c1_{page:04d}"]} for text, page in sentences
        ]
        budget = replace(LOCAL_SUMMARY_BUDGET, verify_calls=verify_calls)
        writer = GroundedSummaryWriter(client, verifier=Verifier(), budget=budget)
        return writer.write(self.summary, self.blocks, request_ref="r", cache_key=KEY)

    def test_only_emitted_sentences_cover_refs_and_failures_still_count(self):
        written = self.write([
            ("이용 현황을 다룬다.", 1),
            ("이용  현황을\n다룬다.", 2),
            ("이용률은 17%다.", 1),
            ("결과를 알린다.", 2),
            ("다른 결과를 알린다.", 3),
        ], verify_calls=3)
        self.assertEqual([s.text for s in written.sentences], ["이용 현황을 다룬다.", "결과를 공개한다."])
        self.assertEqual(written.cited_refs(), self.refs[:2])
        self.assertEqual(written.sentences[1].parent_claim_ids, ["c1_0002"])
        self.assertEqual(written.failed_checks, {"c2_0003"})
        self.assertEqual(written.reasons, ["year_mismatch", "budget_exhausted"])
        self.assertEqual(written.mode, "mixed")

    def test_all_fallback_keeps_the_first_copy_and_distinct_passages(self):
        written = self.write([("첫째", 1), ("둘째", 2), ("셋째", 3)], verify_calls=0)
        self.assertEqual(written.mode, "extractive")
        self.assertEqual(written.cited_refs(), self.refs[:2])
        self.assertEqual([s.text for s in written.sentences], [self.blocks[key]["text"] for key in ("a", "b")])

    def test_verification_failure_can_leave_only_generated_sentences(self):
        written = self.write([("문서의 목적이다.", 1), ("같은 근거의 결과다.", 1), ("추가 설명이다.", 1)],
                             verify_calls=2)
        self.assertEqual(written.mode, "generated")
        self.assertEqual(len(written.sentences), 2)
        self.assertEqual(written.cited_refs(), self.refs[:1])
        self.assertEqual(written.reasons, ["budget_exhausted"])


class RelayoutTests(unittest.TestCase):
    def setUp(self):
        self.excerpt = SummarySentence("원문", "excerpt", ["a"], [], section="서론")
        self.lead = SummarySentence("연구 목적", "c2", ["b", "c"], [], section="목적")
        self.detail = SummarySentence("추가 정보", "c2", ["b"], [], section="목적")
        self.result = SummarySentence("결과", "c2", ["d"], [], section="결과")
        self.written = WrittenSummary("doc", "v1", "mixed", [], {}, [], 0, 0, [], OutputFormat(),
                                      overview=[self.excerpt, self.lead, self.detail, self.result])

    def test_short_prefers_generated_in_order_and_fills_with_excerpts(self):
        short = OutputFormat(length="short")
        self.assertEqual(relayout(self.written, short).sentences, [self.lead, self.detail])
        self.written.overview = [self.excerpt, self.lead]
        brief = relayout(self.written, short)
        self.assertEqual(brief.sentences, [self.lead, self.excerpt])
        self.assertEqual(relayout(brief, OutputFormat()).sentences, [self.excerpt, self.lead])

    def test_explicit_limit_preserves_section_coverage_and_keeps_lead_first(self):
        pair = relayout(self.written, OutputFormat(max_sentences=2))
        self.assertEqual(pair.sentences, [self.lead, self.result])
        full = relayout(self.written, OutputFormat(max_sentences=4))
        self.assertEqual(full.sentences, [self.lead, self.excerpt, self.detail, self.result])

    def test_extractive_details_drop_repeated_text_and_evidence_echoes(self):
        # Goldfish P1-6: with every claim falling back to excerpts, a row already shown under its table
        # title is not printed again; an excerpt with new evidence stays.
        labeled = SummarySentence("Table\nRow", "excerpt", ["title", "row"], [])
        row = SummarySentence("Row", "excerpt", ["row"], [])
        other = SummarySentence("Other", "excerpt", ["row", "next"], [])
        self.written.overview = [labeled]
        self.written.details = [row, replace(labeled, text="Table Row"), other]
        detailed = relayout(self.written, OutputFormat(length="detailed"))
        self.assertEqual(detailed.sentences, [labeled, other])
        self.assertEqual(detailed.mode, "extractive")

    def test_detailed_removes_cross_repeats_and_preserves_distinct_details(self):
        self.written.overview = [self.lead]
        distinct = replace(self.detail, origin="c1")
        partial = replace(self.excerpt, evidence_refs=["c", "d"])
        unlinked = SummarySentence("별도 발췌", "excerpt", [], [])
        self.written.details = [
            replace(self.lead, text="연구\n 목적", origin="c1"),
            replace(self.excerpt, text="이미 인용한 원문", evidence_refs=["b"]),
            distinct, partial, unlinked,
        ]
        detailed = relayout(self.written, OutputFormat(length="detailed"))
        self.assertEqual(detailed.sentences, [self.lead, distinct, partial, unlinked])
        self.assertEqual(detailed.cited_refs(), ["b", "c", "d"])
        self.assertEqual(relayout(detailed, OutputFormat()).sentences, [self.lead])


class OutlineTests(unittest.TestCase):
    outline = [(1, "First topic", 1), (1, "Methods", 2), (1, "Results", 3)]

    def boundaries(self, outline, *pages):
        entries = {page: [({"text": text}, 0, len(text), False)]
                   for page, text in enumerate(pages, 1) if text is not None}
        return _boundaries(outline, len(pages), [], entries)

    def test_empty_single_and_same_page_bookmarks(self):
        self.assertEqual(self.boundaries([], "Body"), ("page_range", {1: "1-1쪽"}))
        self.assertEqual(self.boundaries(self.outline[:1], "Body"), ("outline", {1: "First topic"}))
        same_page = [(1, "Document", 1), (2, "Opening", 1), (2, "Later", 1)]
        self.assertEqual(self.boundaries(same_page, "Later"), ("outline", {1: "Opening"}))

    def test_front_matter_offset_uses_first_heading_and_normalizes_text(self):
        outline = [self.outline[0], (1, "Second heading", 1), *self.outline[1:]]
        result = self.boundaries(outline, "i", "ii", "FIRST\n TOPIC and more", "M ethods", "results")
        self.assertEqual(result, ("outline", {3: "First topic", 4: "Methods", 5: "Results"}))

    def test_negative_offset_and_image_only_pages(self):
        shifted = [(level, title, page + 1) for level, title, page in self.outline]
        result = self.boundaries(shifted, "First topic", None, "Results", "Body")
        self.assertEqual(result, ("outline", {1: "First topic", 2: "Methods", 3: "Results"}))
        for pages in ((None, None, None), ("Body", None, None), (None, "Methods", None)):
            with self.subTest(pages=pages):
                self.assertEqual(self.boundaries(self.outline, *pages),
                                 ("outline", {1: "First topic", 2: "Methods", 3: "Results"}))

    def test_out_of_range_and_ambiguous_shifts_fall_back(self):
        for pages in (("Body", "First topic", "Methods"), ("Methods", "Results", "Body"),
                      ("Body", "First topic", "Methods", "Results", "First topic", "Methods", "Results")):
            with self.subTest(pages=pages):
                self.assertEqual(self.boundaries(self.outline, *pages)[0], "page_range")

    def test_misaligned_bookmarks_defer_to_printed_toc_then_layout(self):
        blocks = {"list": block(1, "Preface......1\nEvidence......2\nAppendix......3"),
                  "heading": block(2, "Evidence"), "numbered": block(3, "1. Examples")}
        summary = summarize(blocks, 3, outline=self.outline)
        self.assertEqual((summary.structure_source, summary.pages[1].section), ("toc", "Evidence"))
        blocks["list"] = block(1, "Preface")
        summary = summarize(blocks, 3, outline=self.outline)
        self.assertEqual((summary.structure_source, summary.pages[2].section), ("layout", "1. Examples"))


class OutlineEvidenceAuditTests(unittest.TestCase):
    """Goldfish P1-7: bookmark pages are checked against heading-like text, not incidental mentions."""

    def test_incidental_mentions_do_not_validate_a_shifted_outline(self):
        mention = ("This report covers First topic, then explains Methods in detail and closes with Results "
                   "for every reader.")
        pages = {1: [mention], 2: ["First topic", "The Methods chapter follows " + "x" * 80],
                 3: ["Methods"], 4: ["Results"]}
        entries = {page: [({"text": text}, 0, len(text), False) for text in texts] for page, texts in pages.items()}
        outline = [(1, "First topic", 1), (1, "Methods", 2), (1, "Results", 3)]
        self.assertEqual(_boundaries(outline, 4, [], entries),
                         ("outline", {2: "First topic", 3: "Methods", 4: "Results"}))

    def test_weak_bookmarks_defer_to_matched_printed_toc(self):
        blocks = {"list": block(1, "Preface......1\nIntro......2\nData......3"), "intro": block(2, "Intro"),
                  "data": block(3, "Data")}
        self.assertEqual(summarize(blocks, 3).structure_source, "toc")
        summary = summarize(blocks, 3, outline=[(1, "Alpha", 2), (1, "Beta", 3)])
        self.assertEqual((summary.structure_source, summary.pages[1].section, summary.pages[2].section),
                         ("toc", "Intro", "Data"))
