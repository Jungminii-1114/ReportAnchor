import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rag.contracts import (
    TABLE_FIGURE_LAYER, ComparisonAnchor, ComparisonPeriod, ComparisonResult, ComparisonSpec, ComparisonTarget,
    ComparisonValue, CriteriaReviewResult, CriterionVerdict, DocumentRef, EvidenceSource, ReportedComparisonChange,
    RetrievalCandidate, ReviewedCondition, ReviewedCriterion, Verdict,
)
from rag.evidence_visual import is_image_read, visual_flags
from rag.web.workspace import Workspace
from rag.workflows.claim_verification import ClaimReviewFinding, ClaimReviewResult
from scripts.run_rag_demo import Demo
from test_table_figure_evidence import DOC, METRIC, TABLE_ID, VERSION, block, chunk, figure, table


class VisualFlagsTests(unittest.TestCase):
    def test_extraction_provenance(self):
        cases = (
            (dict(extraction_method="native_text", review_required=True), False, False),
            (dict(extraction_method="pymupdf", source_record_ref={"block_id": "test"}), False, False),
            (dict(extraction_method="ocr"), True, True),
            (dict(text_origin="ocr"), True, True),
            (dict(extraction_method="selection_and_supplement"), True, True),
            (dict(extraction_method="docling_native_or_easyocr"), True, True),
            (dict(kind="table", extraction_method="docling"), True, True),
            (dict(kind="table", extraction_method="table_figure:pdf_text"), True, False),
            (dict(kind="table", extraction_method="table_figure:pdf_text+structure_fix"), True, False),
            (dict(kind="table", extraction_method="table_figure:image_model", review_required=False), True, True),
            (dict(kind="table_unit", extraction_method="table_figure:pdf_text"), True, False),
            (dict(kind="table_title", extraction_method="table_figure:pdf_text"), True, False),
            (dict(kind="figure", search_only=True, extraction_method="table_figure:image_model"), True, True),
            (dict(kind="figure", search_only=True, extraction_method="table_figure:register_only"), True, False),
        )
        row = dict(source_block_ids=["block"])
        for source, region, image in cases:
            with self.subTest(source=source):
                self.assertEqual(is_image_read(source), image)
                self.assertEqual(visual_flags(row, {"block": source}),
                                 dict(visual_region=region, image_reading=image))

    def test_chunk_metadata_and_explicit_block_ids(self):
        blocks = {"ocr": dict(extraction_method="ocr"), "native": dict(extraction_method="native_text")}
        row = dict(source_block_ids=["ocr", "native"])
        self.assertEqual(visual_flags(row, blocks, ["native"]), dict(visual_region=False, image_reading=False))
        native_table = dict(layer=TABLE_FIGURE_LAYER, table_context={"source_path": "pdf_text"})
        self.assertEqual(visual_flags(native_table, {}), dict(visual_region=True, image_reading=False))
        image_table = dict(native_table, table_context={"source_path": "image_model"})
        self.assertEqual(visual_flags(image_table, {}), dict(visual_region=True, image_reading=True))
        image_figure, _ = figure()
        self.assertEqual(visual_flags(image_figure, {}), dict(visual_region=True, image_reading=True))

    def test_search_only_source_gets_badge_from_provenance(self):
        original = block("figure", "Figure text", kind="figure", search_only=True)
        row = chunk("figure-chunk", original)
        demo = SimpleNamespace(doc_id=DOC, version=VERSION, lookup={row["chunk_id"]: row}, page_blocks={})
        candidate = RetrievalCandidate(row["chunk_id"], DOC, VERSION, 1, {})
        for method, image_reading in (("table_figure:register_only", False), ("table_figure:image_model", True)):
            with self.subTest(method=method):
                demo.blocks = {"figure": dict(original, extraction_method=method)}
                source = Demo.source_for_candidate(demo, candidate, None, [])
                self.assertTrue(source["search_only"])
                self.assertTrue(source["visual_region"])
                self.assertEqual(source["image_reading"], image_reading)


class WorkspaceEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.workspace = Workspace(Path(temporary), Demo, draft_node=SimpleNamespace(provider="local", client=object()))
        self.addCleanup(self.workspace.close)
        self.doc_key = "doc-2025"
        self.workspace.records[self.doc_key] = dict(title="2025년 사업계획", kind="upload", active=True)
        self.row, self.blocks = table()
        self.demo = SimpleNamespace(doc_id=DOC, version=VERSION, lookup={self.row["chunk_id"]: self.row},
                                    blocks=self.blocks, chunks=[self.row], pdf=None, page_count_override=2)
        self.workspace.demos[self.doc_key] = self.demo

    def source_ref(self):
        return dict(block_id=TABLE_ID, start_offset=0, end_offset=len(self.blocks[TABLE_ID]["text"]),
                    source_locator=self.blocks[TABLE_ID]["source_locator"])

    def assert_visual_source(self, source, image_reading):
        self.assertEqual((source["visual_region"], source["image_reading"]), (True, image_reading))

    def run_worker(self, kind, worker):
        key = self.workspace._new_job(kind)
        worker(key, METRIC, 3, [self.doc_key], "request")
        job = self.workspace.job(key)
        self.assertEqual(job["status"], "completed", job.get("error"))
        return job["result"]["sources"]

    def test_summary_uses_each_passages_own_block(self):
        native = block("native", "Original report body.", page=2, extraction_method="native_text")
        self.blocks[native["block_id"]] = native
        sources = self.run_worker("summary", self.workspace._summary_worker)
        by_block = {source["source_spans"][0]["block_id"]: source for source in sources}
        self.assertEqual(set(by_block), set(self.blocks))
        self.assert_visual_source(by_block[TABLE_ID], False)
        self.assertFalse(by_block["native"]["visual_region"])
        self.assertFalse(by_block["native"]["image_reading"])

    def test_claim_verification_includes_image_table_flags(self):
        self.row["table_context"]["source_path"] = "image_model"
        self.blocks[TABLE_ID]["extraction_method"] = "table_figure:image_model"
        evidence = EvidenceSource(self.row["chunk_id"], DOC, VERSION, [self.source_ref()], False)
        finding = ClaimReviewFinding("claim", METRIC, Verdict.SUPPORTED, "", [evidence])
        result = ClaimReviewResult("request", "success", [finding])
        with patch("rag.web.workspace.ClaimVerificationWorkflow") as workflow:
            workflow.return_value.run.return_value = result
            source, = self.run_worker("claim_verification", self.workspace._claim_worker)
        self.assert_visual_source(source, True)

    def test_criteria_review_includes_native_table_flags(self):
        evidence = EvidenceSource(self.row["chunk_id"], DOC, VERSION, [self.source_ref()], False)
        verdict = CriterionVerdict.MET
        condition = ReviewedCondition("condition", "claim", verdict, verdict, "", METRIC, [], [], [evidence], None)
        finding = ReviewedCriterion("criterion", 0, METRIC, "all", verdict, [condition])
        result = CriteriaReviewResult("request", "success", None, [finding], [], False, [])
        with patch("rag.web.workspace.CriteriaReviewWorkflow") as workflow:
            workflow.return_value.run_with_state.return_value = {"result": result, "records": []}
            source, = self.run_worker("criteria_review", self.workspace._criteria_worker)
        self.assert_visual_source(source, False)

    def test_comparison_includes_flags_for_value_and_reported_change(self):
        span, = self.row["source_spans"]
        anchor = ComparisonAnchor(self.row["chunk_id"], self.row["text"], 0, len(self.row["text"]), TABLE_ID,
                                  span["start_char"], span["end_char"], span["source_locator"])
        target = ComparisonTarget("target", ComparisonPeriod("2025", 2025), DOC, VERSION)
        spec = ComparisonSpec("request", METRIC, METRIC, [target], ["difference"], None, None)
        value = ComparisonValue("target", "4,566", "4566", "백만원", None, None, None, [], {"value": anchor})
        reported = block("reported", "34 million more", kind="text", extraction_method="ocr")
        self.blocks["reported"] = reported
        change = ReportedComparisonChange("difference", reported["text"], "34", True,
                                          dict(block_id="reported", source_locator=reported["source_locator"]))
        result = ComparisonResult("request", "success", None, spec, verified_values=[value], reported_changes=[change])
        with patch("rag.web.workspace.ComparativeAnalysisWorkflow") as workflow:
            workflow.return_value.graph.stream.return_value = [{"assemble": {"result": result}}]
            value_source, change_source = self.run_worker("comparison", self.workspace._comparison_worker)
        self.assert_visual_source(value_source, False)
        self.assert_visual_source(change_source, True)

    def test_table_does_not_displace_ocr_on_a_scanned_page(self):
        ocr_block = block("ocr", "Scanned report body.", extraction_method="ocr", review_required=True)
        self.blocks["ocr"] = ocr_block
        ocr_chunk = chunk("ocr-chunk", ocr_block, text_origin="ocr", review_required=True)
        self.demo.chunks.append(ocr_chunk)
        self.demo.lookup[ocr_chunk["chunk_id"]] = ocr_chunk
        _, primary, _, _, _ = self.workspace._inputs([self.doc_key], "primary")
        _, review, _, _, _ = self.workspace._inputs([self.doc_key], "review")
        self.assertEqual(primary.chunks, [self.row, ocr_chunk])
        self.assertEqual(review.chunks, [])

    def test_one_named_document_takes_precedence_over_year_pairing(self):
        other_key = "doc-2024"
        self.workspace.records[other_key] = dict(title="2024년 사업계획", kind="upload", active=True)
        self.workspace.demos[other_key] = SimpleNamespace(doc_id="other", version="other-version")
        ids = [other_key, self.doc_key]
        named_query = "2025년 사업계획에서 2024년과 2025년 경상운영비의 차이는?"
        unnamed_query = "2024년과 2025년 경상운영비의 차이는?"
        with patch.object(self.workspace, "compare", return_value={"kind": "comparison", "id": "job"}) as compare:
            self.workspace._new_browser_comparison(named_query, 3, ids, "request", 1)
            compare.assert_called_once_with("해당 문서에서 2024년과 2025년 경상운영비의 차이는?", 3, [self.doc_key], "request",
                                            conversation=dict(original_query=named_query, turn=1))
            compare.reset_mock()
            self.workspace._new_browser_comparison(unnamed_query, 3, ids, "request", 1)
            compare.assert_called_once_with(unnamed_query, 3, ids, "request", period_documents=(
                (2024, DocumentRef("other", "other-version")), (2025, DocumentRef(DOC, VERSION))))

    def test_named_upload_without_extension_takes_precedence_over_year_pairing(self):
        other_key = "doc-2024"
        self.workspace.records[self.doc_key]["title"] = "2025년 사업계획.pdf"
        self.workspace.records[other_key] = dict(title="2024년 사업계획.pdf", kind="upload", active=True)
        self.workspace.demos[other_key] = SimpleNamespace(doc_id="other", version="other-version")
        query = "2025년 사업계획에서 2024년과 2025년 경상운영비의 차이는?"
        with patch.object(self.workspace, "compare", return_value={"kind": "comparison", "id": "job"}) as compare:
            self.workspace._new_browser_comparison(query, 3, [other_key, self.doc_key], "request", 1)
        compare.assert_called_once_with("해당 문서에서 2024년과 2025년 경상운영비의 차이는?", 3, [self.doc_key], "request",
                                        conversation=dict(original_query=query, turn=1))
