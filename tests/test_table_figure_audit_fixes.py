"""Offline regression tests for parsing-v2 table-figure audit findings."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rag.contracts import (
    ComparisonPeriod, ComparisonSpec, ComparisonTarget, ContextExpansionConfig, DocumentRef,
    RetrievalCandidate, RetrievalCandidates,
)
from rag.ingest.table_figure import engine
from rag.ingest.table_figure.vlm_client import MockVlmClient, OllamaCloudVlmClient
from rag.nodes._claim_guards import withhold_reason
from rag.nodes.check_comparability import _candidate_windows
from rag.nodes.draft_answer import DraftAnswerNode
from rag.nodes.get_source_context import get_source_context, load_block_lookup
from rag.retrieval.bm25 import load_chunks
from table_figure_fixtures import docling_page, make_table_pdf
from test_table_figure_engine import repair_answer
import test_table_figure_evidence as fixtures


class TableFigureAuditTests(unittest.TestCase):
    def test_accepted_structure_repair_renders_anchored_facts_without_approval(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pdf = make_table_pdf(root / "repair.pdf", scan_page=False)
        output = root / "repair"
        client = MockVlmClient({"repair_structure": repair_answer})
        docling = Mock(return_value=({1: docling_page(broken=True)}, {}))
        report = engine.ingest_table_figure(pdf, output, docling_runner=docling, vlm_client=client)
        blocks = load_block_lookup(output / report["blocks"])
        tables = [chunk for chunk in load_chunks(output / report["chunks"]) if "table_context" in chunk]
        self.assertEqual([request.task for request in client.requests], ["repair_structure"])
        self.assertTrue(tables)
        scope = [DocumentRef(report["doc_id"], report["version"])]
        for chunk in tables:
            with self.subTest(chunk_id=chunk["chunk_id"]):
                context = chunk["table_context"]
                self.assertEqual((context["source_path"], context["review_status"]), ("pdf_text+structure_fix", "ok"))
                self.assertTrue(context["cells"])
                self.assertIs(chunk["review_required"], False)
                block = blocks[chunk["table_id"]]
                self.assertIs(block["review_required"], False)
                self.assertEqual(context["review_reasons"], block["review_reasons"])
                ref = chunk["chunk_id"]
                candidate = RetrievalCandidate(ref, report["doc_id"], report["version"], 1, {})
                selection = RetrievalCandidates("audit", [candidate], {}, "test")
                item, = get_source_context(selection, {ref: chunk}, blocks, document_scope=scope).data.evidence_items
                self.assertFalse(item.review_required)
                self.assertIsNone(item.human_review)
                self.assertEqual(len(item.table_context["exact_cell_positions"]), len(context["cells"]))
                span, = chunk["source_spans"]
                source_ref, = item.source_refs
                self.assertEqual(source_ref["source_locator"], span["source_locator"])
                self.assertTrue(source_ref["source_locator"]["bbox"])

    def test_table_amount_must_match_the_same_cells_year_and_row(self):
        with patch.object(fixtures, "METRIC", "운영비"):
            chunk, blocks = fixtures.table(headers=("2024년", "2025년"))
        item, = fixtures.context([chunk], blocks).data.evidence_items
        self.assertTrue(item.table_context["exact_cell_positions"])
        wrong_year = "2025년 운영비는 4,532백만원이에요."
        self.assertIn("표 칸 하나", withhold_reason(wrong_year, [item]))
        self.assertIn("표 칸 하나", withhold_reason("2025년 인건비는 4,566백만원이에요.", [item]))
        self.assertIsNone(withhold_reason("2025년 운영비는 4,566백만원이에요.", [item]))

        legacy = replace(item, table_context=None, source_refs=[
            {key: value for key, value in ref.items() if key != "layer"} for ref in item.source_refs
        ])
        self.assertIsNone(withhold_reason(wrong_year, [legacy]))

    def test_budget_fallback_cannot_use_value_cell_text_as_a_year(self):
        chunk, blocks = fixtures.table(headers=("2024년", "2026년"), values=("2025년", "4,566"))
        budget = ContextExpansionConfig(0, 0, len(chunk["text"]))
        item, = fixtures.context([chunk], blocks, config=budget).data.evidence_items
        self.assertEqual(item.context_text, chunk["text"])
        self.assertIn("2025년", item.context_text)
        self.assertEqual([ref.get("layer") for ref in item.source_refs], ["table_figure"])
        self.assertNotIn("exact_cell_positions", item.table_context)
        self.assertIn("주장의 연도", withhold_reason(f"2025년 {fixtures.METRIC}는 4,566백만원이에요.", [item]))

    def test_anchored_comparison_takes_the_century_from_headers(self):
        chunk, blocks = fixtures.table(headers=("’24년", "’25년"), values=("1930", "4,566"))
        item, = fixtures.context([chunk], blocks).data.evidence_items
        self.assertTrue(item.table_context["exact_cell_positions"])
        for years, expected in (((2024, 2025), ("1930", "4,566")), ((1924, 1925), (None, None))):
            with self.subTest(years=years):
                targets = [ComparisonTarget(str(year), ComparisonPeriod(f"{year}년", year), item.document_id,
                                            item.document_version) for year in years]
                spec = ComparisonSpec("audit", "연도별 운영비를 비교해 주세요.", fixtures.METRIC, targets, [], None, None)
                values = [tuple(candidate.extraction.anchors["value"].text
                                for candidate in _candidate_windows(item, target, spec)) for target in targets]
                self.assertEqual(values, [(value,) if value is not None else () for value in expected])

    def test_legacy_contiguous_table_keeps_page_context_until_approved(self):
        chunk, blocks = fixtures.table()
        chunk.pop("layer")
        for block in blocks.values():
            block.pop("layer")
        neighbor = fixtures.block("native-neighbor", "같은 페이지의 원문 문단입니다.", index=1)
        blocks[neighbor["block_id"]] = neighbor
        item, = fixtures.context([chunk], blocks).data.evidence_items
        self.assertFalse(item.review_required)
        self.assertIn(neighbor["text"], item.context_text)
        self.assertIn(chunk["text"], item.context_text)
        self.assertNotIn("exact_cell_positions", item.table_context)

        reviewed = dict(chunk, review_required=True)
        approved, = fixtures.context([reviewed], blocks, human_approvals={chunk["chunk_id"]: fixtures.APPROVAL}).data.evidence_items
        self.assertEqual(approved.human_review, fixtures.APPROVAL)
        self.assertTrue(approved.table_context["exact_cell_positions"])
        self.assertNotIn(neighbor["text"], approved.context_text)

    def test_draft_excludes_search_only_items_from_prompts_and_allowed_citations(self):
        figure, block = fixtures.figure()
        figure_bundle = fixtures.context([figure], {block["block_id"]: block}).data
        client = Mock()
        client.chat.side_effect = AssertionError("figure-only evidence must never reach the model")
        node = DraftAnswerNode("mock", "http://localhost:11434", client=client)
        question = "운영비는 얼마인가요?"
        no_evidence = node.run(figure_bundle.request_ref, question, figure_bundle)
        self.assertEqual((no_evidence.status, no_evidence.outcome), ("success", "insufficient_evidence"))
        client.chat.assert_not_called()

        table, blocks = fixtures.table()
        mixed = fixtures.context([table, figure], {**blocks, block["block_id"]: block}).data
        for cited, expected in ((table["chunk_id"], "success"), (figure["chunk_id"], "error")):
            with self.subTest(cited=cited):
                client.chat.side_effect = None
                client.chat.return_value = json.dumps(
                    {"claims": [{"claim_text": "운영비는 4,566백만원이다.", "evidence_refs": [cited]}], "unanswered_items": []})
                result = node.run(mixed.request_ref, question, mixed)
                self.assertEqual(result.status, expected)
                prompt = json.loads(client.chat.call_args.kwargs["messages"][-1]["content"])
                self.assertEqual([item["chunk_id"] for item in prompt["evidence"]], [table["chunk_id"]])
                if expected == "error":
                    self.assertEqual(result.diagnostics["parse_and_validate_draft"].error_code, "INVALID_DRAFT_RESPONSE")

    def test_deadline_keeps_native_fallback_when_batches_stall_or_time_has_already_expired(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pdf = make_table_pdf(root / "timeout.pdf", scan_page=False)
        client = MockVlmClient()
        docling_result = ({1: docling_page()}, {})
        finished, released = Event(), Event()
        clock = SimpleNamespace(monotonic=lambda: 100.0)
        original_process = engine.process_pdf

        def slow_batch(*args, **kwargs):
            try:
                released.wait(timeout=3)
                return original_process(*args, **kwargs)
            finally:
                finished.set()

        with self.subTest(deadline="while processing"):
            abandoned = Event()
            try:
                with patch.object(engine, "time", clock), patch.object(engine, "ABANDONED_WORK", abandoned):
                    with patch.object(engine, "process_pdf", side_effect=slow_batch) as process:
                        result = engine.ingest_table_figure(pdf, root / "active", deadline=100.1, vlm_client=client,
                                                            docling_runner=Mock(return_value=docling_result))
                process.assert_called_once()
                self.assertTrue(abandoned.is_set())
                self.assertFalse(finished.is_set())
                self.assertEqual((result["extractor"], result["extraction_notice"]), ("pymupdf", engine.TIMEOUT_NOTICE))
                self.assertTrue(load_chunks(root / "active" / result["chunks"]))
            finally:
                released.set()
                self.assertTrue(finished.wait(timeout=3))

        with self.subTest(deadline="already expired"):
            docling = Mock(return_value=docling_result)
            with patch.object(engine, "process_pdf") as process:
                result = engine.ingest_table_figure(pdf, root / "expired", deadline=time.monotonic() - 1,
                                                    docling_runner=docling, vlm_client=client)
            self.assertEqual((result["extractor"], result["extraction_notice"]), ("pymupdf", engine.TIMEOUT_NOTICE))
            process.assert_not_called()
            self.assertEqual(docling.call_count, 0, "An expired deadline must skip Docling conversion")

    def test_cloud_client_requires_all_three_environment_flags(self):
        config = {"REPORTANCHOR_ALLOW_CLOUD": "true", "REPORTANCHOR_TABLE_FIGURE_VLM": "cloud", "OLLAMA_API_KEY": "x"}
        environment = {}

        def getenv(name, default=None):
            self.assertNotEqual(name, "OLLAMA_API_KEY")
            return environment.get(name, default)

        with patch.object(engine, "os", SimpleNamespace(environ=environment, getenv=getenv)):
            for missing in config:
                with self.subTest(missing=missing), patch.dict(environment, {key: config[key] for key in config if key != missing}):
                    self.assertIsNone(engine.make_vlm_client_from_env())
            with patch.dict(environment, config):
                client = engine.make_vlm_client_from_env()
                self.assertIsInstance(client, OllamaCloudVlmClient)
                self.assertTrue(client.allow_live)
                self.assertEqual(client.api_key_env, "OLLAMA_API_KEY")


class TableFigureAuditRoundTwoTests(unittest.TestCase):
    def item(self, **kwargs):
        with patch.object(fixtures, "METRIC", "운영비"):
            chunk, blocks = fixtures.table(**kwargs)
        item, = fixtures.context([chunk], blocks).data.evidence_items
        self.assertTrue(item.table_context["exact_cell_positions"])
        return item

    def test_amount_binding_uses_whole_decimal_values_and_word_bounded_rows(self):
        item = self.item(headers=("2024년", "2025년"))
        self.assertIsNotNone(withhold_reason("2024년 운영비는 4,532.5백만원이에요.", [item]))
        self.assertIsNotNone(withhold_reason("2025년 경상운영비는 4,566백만원이에요.", [item]))
        self.assertIsNotNone(withhold_reason("2024년 대비 2025년 운영비는 4,532백만원이에요.", [item]))

    def test_each_table_amount_must_match_every_year_in_its_segment(self):
        item = self.item(headers=("2024년", "2025년"))
        self.assertIsNone(withhold_reason("2025년 운영비는 4,566백만원이에요.", [item]))
        self.assertIsNone(withhold_reason(
            "2024년 운영비는 4,532백만원, 2025년 운영비는 4,566백만원이에요.", [item]))
        # 연도와 금액을 같은 순서로 나열한 '각각' 문장은 칸마다 연결된다(PR #55 UX 정리).
        self.assertIsNone(withhold_reason("운영비는 2024년과 2025년에 각각 4,532백만원과 4,566백만원이에요.", [item]))
        for claim in ("운영비는 2024년과 2025년에 각각 4,566백만원과 4,532백만원이에요.",
                      "2024년 대비 2025년 운영비는 4,532백만원이고 4,566백만원은 한도였어요.",
                      "2024년 운영비는 4,532백만원이고 2025년 인건비는 4,566백만원이에요.",
                      "2025년 운영비는 -4,566백만원이에요.",
                      "운영비는 4,566백만원이에요."):
            with self.subTest(claim=claim):
                self.assertIsNotNone(withhold_reason(claim, [item]))

    def test_signed_and_decimal_cells_match_exactly(self):
        item = self.item(headers=("2024년", "2025년"), values=("△4,532.5", "4,566"))
        self.assertIsNone(withhold_reason("2024년 운영비는 -4,532.5백만원이에요.", [item]))
        self.assertIsNotNone(withhold_reason("2024년 운영비는 4,532.5백만원이에요.", [item]))

    def test_short_year_century_comes_from_the_whole_table(self):
        item = self.item(headers=("1924", "’25년"))
        self.assertIsNone(withhold_reason("’25년 운영비는 4,566백만원이에요.", [item]))
        self.assertIsNotNone(withhold_reason("1925년 운영비는 4,566백만원이에요.", [item]))

    def test_amount_from_a_table_window_without_cell_positions_is_withheld(self):
        chunk, blocks = fixtures.table(headers=("2024년", "2025년"))
        budget = ContextExpansionConfig(0, 0, len(chunk["text"]))
        item, = fixtures.context([chunk], blocks, config=budget).data.evidence_items
        self.assertNotIn("exact_cell_positions", item.table_context)
        self.assertIn("칸 위치", withhold_reason("인건비는 4,566백만원이에요.", [item]))

    def test_truncated_decimal_from_an_unpositioned_window_is_withheld(self):
        chunk, blocks = fixtures.table(headers=("2024년", "2025년"), values=("4,532", "4,566.5"))
        budget = ContextExpansionConfig(0, 0, len(chunk["text"]))
        item, = fixtures.context([chunk], blocks, config=budget).data.evidence_items
        self.assertIn("칸 위치", withhold_reason("운영비는 4,566백만원이에요.", [item]))

    def test_blank_key_keeps_cloud_off(self):
        environment = {"REPORTANCHOR_ALLOW_CLOUD": "1", "REPORTANCHOR_TABLE_FIGURE_VLM": "cloud",
                       "OLLAMA_API_KEY": "  "}
        with patch.dict(engine.os.environ, environment):
            self.assertIsNone(engine.make_vlm_client_from_env())

    def test_cli_reports_engine_import_failure_with_exit_code_2(self):
        import contextlib, io, sys
        from scripts import ingest_uploaded_pdf as cli
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pdf = make_table_pdf(root / "in.pdf", scan_page=False)
        argv = ["ingest", "--pdf", str(pdf), "--out", str(root / "out"), "--extractor", "table-figure"]
        output = io.StringIO()
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"rag.ingest.table_figure.engine": None}):
            with contextlib.redirect_stdout(output):
                code = cli.main()
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(output.getvalue())["status"], "error")

    def test_stalled_docling_conversion_returns_native_fallback_by_the_deadline(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pdf = make_table_pdf(root / "docling.pdf", scan_page=False)
        released, abandoned = Event(), Event()

        def stalled(*args, **kwargs):
            released.wait(timeout=3)
            return {1: docling_page()}, {}

        try:
            with patch.object(engine, "ABANDONED_WORK", abandoned):
                result = engine.ingest_table_figure(pdf, root / "out", deadline=time.monotonic() + 0.2,
                                                    docling_runner=stalled, vlm_client=MockVlmClient())
            self.assertTrue(abandoned.is_set())
            self.assertEqual((result["extractor"], result["extraction_notice"]), ("pymupdf", engine.TIMEOUT_NOTICE))
        finally:
            released.set()


class TableFigureAuditRoundFourTests(unittest.TestCase):
    def item(self, **kwargs):
        with patch.object(fixtures, "METRIC", "운영비"):
            chunk, blocks = fixtures.table(**kwargs)
        item, = fixtures.context([chunk], blocks).data.evidence_items
        self.assertTrue(item.table_context["exact_cell_positions"])
        return item

    def test_each_table_amount_must_match_its_cell(self):
        item = self.item(headers=("2024년", "2025년"))
        self.assertIsNone(withhold_reason("2025년 운영비는 4,566백만 원이에요.", [item]))
        self.assertIsNone(withhold_reason("운영비는 2025년 4,566과 2024년 4,532백만원이에요.", [item]))
        for claim in ("2024년 운영비는 4,566백만 원이에요.",
                      "2025년 운영비는 4,566억원이에요.",
                      "2024~2025년 운영비는 4,566백만원이에요.",
                      "2025년 운영비지원금은 4,566백만원이에요.",
                      "2025년 운영비는 미정이고 인건비는 4,566백만원이에요.",
                      "2025년 운영비는 △4,566백만원이에요."):
            with self.subTest(claim=claim):
                self.assertIsNotNone(withhold_reason(claim, [item]))

    def test_cell_with_its_own_unit_is_still_bound_to_its_year(self):
        item = self.item(headers=("2024년", "2025년"), values=("4,532백만원", "4,566백만원"))
        self.assertIsNone(withhold_reason("2024년 운영비는 4,532백만원이에요.", [item]))
        self.assertIsNotNone(withhold_reason("2025년 운영비는 4,532백만원이에요.", [item]))

    def test_cell_without_a_year_header_cannot_borrow_a_year(self):
        item = self.item(headers=("2024년", "증감"), values=("4,532", "34"))
        self.assertIsNotNone(withhold_reason("2024년 운영비는 34백만원이에요.", [item]))

    def test_legacy_items_keep_the_original_year_scan(self):
        item = self.item(headers=("2024년", "2026년"), values=("2025년", "4,566"))
        legacy = replace(item, source_refs=[{k: v for k, v in ref.items() if k != "layer"} for ref in item.source_refs])
        self.assertIsNone(withhold_reason("2025년 운영비는 4,566백만원이에요.", [legacy]))
