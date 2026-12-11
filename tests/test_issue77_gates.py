import json
import unittest
from unittest.mock import Mock

from rag.contracts import TABLE_FIGURE_LAYER, DocumentRef, Verdict
from rag.nodes.get_source_context import build_chunk_lookup
from rag.retrieval.bm25 import (
    BM25Retriever, answer_chunks, covered_by_native_text, is_native_text_chunk, native_text_pages,
)
from rag.workflows.claim_verification import ClaimReviewTask, ClaimVerificationWorkflow
from rag.workflows.document_summary import SummaryDocument, summarize_document


DOCUMENT = DocumentRef("doc", "v1")


def block(block_id, page, text, **metadata):
    return dict(block_id=block_id, doc_id=DOCUMENT.document_id, version_sha256=DOCUMENT.document_version,
                pdf_page=page, text=text, source_locator=dict(type="pdf_page_bbox", pdf_page=page,
                    bbox=[1, 2, 3, 4], units="pt", coordinate_space="pymupdf_unrotated_page"), **metadata)


def anchored_chunk(source, **metadata):
    page, text = source["pdf_page"], source["text"]
    return dict(chunk_id=source["block_id"], doc_id=DOCUMENT.document_id, version_sha256=DOCUMENT.document_version,
                pdf_pages=[page], text=text, search_text=text, source_spans=[dict(block_id=source["block_id"],
                    pdf_page=page, start_char=0, end_char=len(text), source_locator=source["source_locator"])], **metadata)


class Issue77GateTests(unittest.TestCase):
    def test_claim_verification_sends_ocr_evidence_to_n03(self):
        statement = "지역센터는 온라인 신청을 받는다."
        scan = block("scan", 1, statement, extraction_method="ocr", review_required=True)
        chunks = [anchored_chunk(scan, text_origin="ocr", review_required=True)]
        client = Mock(provider="local", model="test-model", base_url="http://localhost:11434", timeout=1)
        client.chat.return_value = json.dumps(dict(claim_id="claim_0001", verdict="supported", reason=statement))
        workflow = ClaimVerificationWorkflow(BM25Retriever(answer_chunks(chunks)), build_chunk_lookup(chunks),
                                             {"scan": scan}, client)

        result = workflow.run(ClaimReviewTask("request", [statement], [DOCUMENT]))

        client.chat.assert_called_once()
        payload = json.loads(client.chat.call_args.kwargs["messages"][-1]["content"])
        evidence, = payload["evidence"]
        self.assertEqual(evidence["chunk_id"], "scan")
        self.assertEqual(evidence["context_text"], statement)
        self.assertTrue(evidence["extraction_review_required"])
        finding, = result.findings
        self.assertEqual(finding.verdict, Verdict.SUPPORTED)
        source, = finding.sources
        self.assertEqual(source.chunk_id, "scan")
        self.assertTrue(source.review_required)

    def test_answer_chunks_keep_ocr_body_alongside_table_figure_table(self):
        scanned_body = dict(pdf_pages=[1], text_origin="ocr", review_required=True)
        scanned_table = dict(pdf_pages=[1], layer=TABLE_FIGURE_LAYER, review_required=False)
        native = dict(pdf_pages=[2])
        duplicate_ocr = dict(pdf_pages=[2], text_origin="ocr", review_required=True)
        figure = dict(pdf_pages=[3], search_only=True, layer=TABLE_FIGURE_LAYER)
        chunks = [scanned_body, scanned_table, native, duplicate_ocr, figure]

        self.assertEqual(native_text_pages(chunks), {2})
        self.assertEqual(answer_chunks(chunks), [scanned_body, scanned_table, native])

    def test_native_coverage_uses_ocr_origin_and_keeps_table_figure_chunks(self):
        native = dict(pdf_pages=[2])
        search_only = dict(pdf_pages=[1], search_only=True)
        ocr = dict(pdf_pages=[2], text_origin="ocr", review_required=False)
        table = dict(pdf_pages=[2], layer=TABLE_FIGURE_LAYER, review_required=True)
        page_less_ocr = dict(text_origin="ocr")

        self.assertFalse(is_native_text_chunk(search_only))
        self.assertFalse(is_native_text_chunk(ocr))
        self.assertFalse(covered_by_native_text(table, {2}, True))
        self.assertEqual(answer_chunks([native, search_only, ocr, table]), [native, table])
        self.assertEqual(answer_chunks([page_less_ocr]), [page_less_ocr])
        page_less_native = {}
        self.assertEqual(answer_chunks([page_less_native, page_less_ocr]), [page_less_native])

    def test_summary_reads_ocr_and_keeps_tables_eligible_on_scanned_pages(self):
        scan = block("scan", 1, "디지털 자료 구축을 추진한다.", extraction_method="ocr")
        table = block("table", 1, "| 운영비 | 4,566 |", kind="table", layer=TABLE_FIGURE_LAYER,
                      extraction_method="table_figure:pdf_text")
        figure = block("figure", 2, "그림에서 매출이 증가한다.", kind="figure", search_only=True,
                       layer=TABLE_FIGURE_LAYER, extraction_method="table_figure:image_model")
        summary = summarize_document(SummaryDocument(DOCUMENT, "계획", 2),
                                     {item["block_id"]: item for item in (scan, table, figure)})

        self.assertEqual(summary.examined_pages, [1])
        self.assertEqual(summary.unavailable_pages, [2])
        self.assertEqual([page.pending_spans for page in summary.pages], [0, 0])
        self.assertEqual(summary.pages[0].status, "text_extraction")
        self.assertEqual([passage.text for passage in summary.pages[0].passages], [scan["text"], table["text"]])

    def test_summary_skips_blocks_whose_chunk_alone_is_search_only(self):
        figure = block("figure", 1, "매출은 2025년에 전년보다 두 배로 늘어난 것으로 나타났다.", extraction_method="vlm_figure")
        chunk = anchored_chunk(figure, search_only=True)
        summary = summarize_document(SummaryDocument(DOCUMENT, "계획", 1), {"figure": figure}, iter([chunk]))
        self.assertEqual(summary.pages[0].passages, [])
        self.assertEqual(summary.unavailable_pages, [1])

    def test_summary_excludes_serialized_nw_table_windows_regardless_of_approval(self):
        table = block("nw", 1, '{"cells": ["운영비", "4,566"]}', kind="table", extraction_method="vlm_table",
                      review_required=True)
        chunk = anchored_chunk(table, source_span_layout="contiguous_original_window",
                               table_context={"table_id": "nw"}, review_required=True)
        document = SummaryDocument(DOCUMENT, "계획", 1)

        for approvals in (None, {"nw": {"fingerprint": "fixture"}}):
            with self.subTest(approvals=approvals):
                summary = summarize_document(document, {"nw": table}, [chunk], approvals)
                self.assertEqual(summary.unavailable_pages, [1])
                self.assertEqual(summary.pages[0].passages, [])
                self.assertEqual(summary.pages[0].pending_spans, 0)
