import unittest
from types import SimpleNamespace

from prototype.backend.reportanchor.public_view import project_t05
from prototype.backend.reportanchor.rag_adapter import page_text
from rag.contracts import TABLE_FIGURE_LAYER, DocumentRef
from rag.nodes.get_source_context import group_blocks_by_page
from rag.web.workspace import Workspace
from rag.workflows.document_summary import SummaryDocument, summarize_document


DOC = DocumentRef("example", "v1")


def block(key, page, text, **metadata):
    return dict(block_id=key, doc_id=DOC.document_id, version_sha256=DOC.document_version,
                pdf_page=page, text=text,
                source_locator=dict(type="pdf_page_bbox", pdf_page=page, bbox=[12, 30, 300, 90]),
                **metadata)


def table(page, *, path="image_model", number=1):
    metadata = dict(layer=TABLE_FIGURE_LAYER, extraction_method=f"table_figure:{path}", review_required=False)
    key = f"p{page:04d}_t{number:02d}"
    return [
        block(key, page, "| 2024 | 4,532 |\n| 2025 | 4,566 |", kind="table", **metadata),
        block(f"{key}_title", page, "운영비 예산", kind="table_title", **metadata),
        block(f"{key}_unit", page, "(단위: 백만원)", kind="table_unit", **metadata),
    ]


def demo_with_blocks(*blocks, page_count=1):
    lookup = {item["block_id"]: item for item in blocks}
    return SimpleNamespace(doc_id=DOC.document_id, version=DOC.document_version, blocks=lookup,
                           page_blocks=group_blocks_by_page(lookup), chunks=[], pdf=None,
                           page_count_override=page_count)


class TableFigureSummaryTests(unittest.TestCase):
    def test_scanned_table_page_has_linked_excerpts_and_counts_as_examined(self):
        blocks = table(2)
        demo = demo_with_blocks(*blocks, page_count=2)
        docs = {DOC.document_id: dict(title="사업계획", document_version=DOC.document_version)}
        workspace = SimpleNamespace(records=docs)
        summary, sources = Workspace._summary_payload(workspace, [(DOC.document_id, demo)], {}, plan_budget=True)
        result, = summary["documents"]
        self.assertEqual(result["examined_pages"], [2])
        self.assertEqual(result["unavailable_pages"], [1])
        self.assertEqual(result["pages"][1]["examined_spans"], 3)
        self.assertEqual(result["pages"][1]["status"], "table_extraction")

        answer = project_t05(dict(summary_result=summary, sources=sources), docs)["answer"]
        citations = {citation.n: citation for citation in answer.citations}
        originals = {item["text"]: item for item in blocks}
        for section in answer.blocks[0].sections:
            self.assertEqual({passage.text for passage in section.passages}, set(originals))
            for passage in section.passages:
                citation_number, = passage.cite
                citation = citations[citation_number]
                self.assertEqual(citation.page, 2)
                self.assertTrue(citation.block_only)
                self.assertEqual(citation.highlight_block_ids, [originals[passage.text]["block_id"]])
        self.assertEqual([section.heading for section in answer.blocks[0].sections], ["표지 및 문서 개요", "예산"])
        for source in sources:
            ref, = source["source_spans"]
            original = demo.blocks[ref["block_id"]]
            self.assertEqual(ref["source_locator"], original["source_locator"])
            self.assertEqual(source["text"], original["text"][ref["start_offset"]:ref["end_offset"]])
        self.assertEqual(page_text(demo, 2), "\n\n".join(item["text"] for item in blocks))

    def test_path_a_table_uses_native_text_when_available(self):
        blocks = table(1, path="pdf_text")
        native = block("native", 1, "운영비 예산\n(단위: 백만원)\n2024 4,532\n2025 4,566")
        demo = demo_with_blocks(*blocks, native)
        document = SummaryDocument(DOC, "사업계획", 1)
        self.assertEqual(summarize_document(document, demo.blocks),
                         summarize_document(document, {native["block_id"]: native}))
        self.assertEqual(page_text(demo, 1), native["text"])

    def test_path_a_table_can_fill_page_without_native_readable_text(self):
        blocks = table(1, path="pdf_text")
        blank = block("blank", 1, "  ")
        demo = demo_with_blocks(*blocks, blank)
        summary = summarize_document(SummaryDocument(DOC, "사업계획", 1), demo.blocks)
        self.assertEqual(summary.status, "complete")
        self.assertEqual({p.text for p in summary.pages[0].passages}, {item["text"] for item in blocks})
        self.assertIn(blocks[0]["text"], page_text(demo, 1))

    def test_image_tables_are_included_alongside_native_text(self):
        native = block("native", 1, "사업 목표와 추진 계획을 설명한다.")
        blocks = table(1) + table(1, number=2)
        demo = demo_with_blocks(native, *blocks)
        summary = summarize_document(SummaryDocument(DOC, "사업계획", 1), demo.blocks)
        self.assertEqual(summary.pages[0].status, "native")
        self.assertEqual({p.source_ref["block_id"] for p in summary.pages[0].passages}, set(demo.blocks))
        self.assertEqual(page_text(demo, 1), "\n\n".join(item["text"] for item in demo.blocks.values()))

    def test_figure_and_search_only_table_are_excluded(self):
        figure = block("figure", 1, "자동 판독으로 생성한 그림 설명", kind="figure", layer=TABLE_FIGURE_LAYER,
                       extraction_method="table_figure:image_model", search_only=True)
        table_block = dict(table(1)[0], search_only=True)
        demo = demo_with_blocks(figure, table_block)
        summary = summarize_document(SummaryDocument(DOC, "사업계획", 1), demo.blocks)
        self.assertEqual(summary.unavailable_pages, [1])
        self.assertEqual(summary.pages[0].status, "no_extracted_text")
        self.assertEqual(summary.pages[0].passages, [])
        self.assertEqual(page_text(demo, 1), "")

    def test_readable_legacy_vlm_tables_are_summarized_without_approval(self):
        native = block("native", 1, "사업 목표와 추진 계획을 설명한다.")
        text = "운영비 예산 4,566백만원"
        reviewed = block("reviewed", 2, text, kind="table", extraction_method="vlm_table", review_required=True)
        demo = demo_with_blocks(native, reviewed, page_count=2)
        doc = SummaryDocument(DOC, "사업계획", 2)
        chunk = dict(chunk_id="approval", doc_id=DOC.document_id, version_sha256=DOC.document_version,
                     review_required=True,
                     source_spans=[dict(block_id="reviewed", pdf_page=2, start_char=0, end_char=len(text))])
        summary = summarize_document(doc, demo.blocks, [chunk])
        self.assertEqual(summary.examined_pages, [1, 2])
        self.assertEqual(summary.pages[1].status, "text_extraction")
        excerpt, = summary.pages[1].passages
        self.assertEqual((excerpt.text, excerpt.kind), (text, "table"))
        self.assertFalse(excerpt.source_ref["human_reviewed"])
        approved = summarize_document(doc, demo.blocks, [chunk], {"approval": {"fingerprint": "fixture"}})
        self.assertEqual(approved.examined_pages, [1, 2])
        self.assertEqual(approved.pages[1].status, "text_extraction")
        excerpt, = approved.pages[1].passages
        self.assertEqual((excerpt.text, excerpt.kind), (text, "table"))
        self.assertTrue(excerpt.source_ref["human_reviewed"])
        self.assertEqual(page_text(demo, 2), text)
