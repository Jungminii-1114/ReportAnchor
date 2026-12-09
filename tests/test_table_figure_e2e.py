"""Run generated table-figure-v1 data through Workspace, N-02, and T-01."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import pymupdf

from rag.contracts import (
    DocumentRef, DraftClaim, RetrievalCandidate, RetrievalCandidates, ReviewDraft, RoutedTask, Verdict,
)
from rag.ingest.table_figure.engine import DOCLING_NOTICE, ingest_table_figure
from rag.ingest.table_figure.vlm_client import MockVlmClient
from rag.nodes.draft_answer import DraftAnswerNode
from rag.nodes.get_source_context import get_source_context
from rag.nodes.verify_grounding import VerifyGroundingNode
from rag.web.workspace import Workspace
from rag.workflows.document_qa import DocumentQAWorkflow
from scripts.run_rag_demo import Demo
from table_figure_fixtures import X, Y, cell_box, docling_page


TABLE_BBOX = [X[0], Y[0], X[-1], Y[-1]]
TABLE_TEXTS = (("구분", "2024년", "2025년"), ("예산", "1,200", "1,350"), ("결산", "1,180", "△20"))
CHART_BBOX = [72, 490, 312, 625]
FIGURE_QUERY = "관측 횟수"
QUESTION = "2025년 예산은 얼마인가요?"
ANSWER = "2025년 예산은 1,350백만원이다."
UNIT_LABEL = "(단위: 백만원)"
RENDERED_FACT = "2025년 / 예산: 1,350"


class TableFigureEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pdf = self.root / "annual-budget.pdf"
        with pymupdf.open() as graphic:
            canvas = graphic.new_page(width=240, height=135)
            canvas.draw_line((20, 110), (220, 110))
            canvas.draw_line((20, 110), (20, 15))
            for x, y in ((50, 70), (100, 55), (150, 30)):
                canvas.draw_rect([x, y, x + 20, 110], fill=(0.1, 0.4, 0.7))
            png = canvas.get_pixmap().tobytes("png")
        with pymupdf.open() as document:
            page = document.new_page(width=595, height=842)
            page.insert_text((72, 170), "<표 1> 연도별 예산", fontname="korea", fontsize=11)
            page.insert_text((300, 190), UNIT_LABEL, fontname="korea", fontsize=9)
            for row, values in enumerate(TABLE_TEXTS):
                for column, value in enumerate(values):
                    box = cell_box(row, column)
                    page.draw_rect(box)
                    page.insert_text((box[0] + 8, box[1] + 19), value, fontname="korea", fontsize=10)
            page.insert_text((72, 400), "본문 문단입니다.", fontname="korea", fontsize=10)
            page.insert_image(CHART_BBOX, stream=png)
            document.save(self.pdf)

    def ingest_demo(self, output_name, *, broken=False):
        picture = {"bbox": CHART_BBOX, "label": "bar_chart", "caption_text": "분기별 조사 현황"}
        page = docling_page(broken=broken, picture=picture)
        for cell in page["tables"][0]["cells"]:
            cell["text"] = TABLE_TEXTS[cell["row"]][cell["col"]]
        docling = Mock(return_value=({1: page}, {}))
        responders = {
            "figure_observations": lambda _request: {"kind": "bar_chart", "title": "관측 현황"},
            "figure_description": lambda _request: {"description": "해오라기 관측 횟수의 변화가 나타난다."},
        }
        if broken:
            responders["repair_structure"] = lambda _request: {"cells": []}
        client = MockVlmClient(responders)
        output = self.root / output_name
        data = ingest_table_figure(self.pdf, output, docling_runner=docling, vlm_client=client)
        self.assertEqual(data["extractor"], "table-figure-v1")
        self.assertEqual((data["table_count"], data["figure_count"]), (1, 1))
        self.assertCountEqual([request.task for request in client.requests], responders)
        return Demo(output / data["chunks"], output / data["blocks"], self.pdf, pdf_python=Path(sys.executable))

    def source_context(self, demo, chunk):
        refs = [DocumentRef(demo.doc_id, demo.version)]
        candidate = RetrievalCandidate(chunk["chunk_id"], demo.doc_id, demo.version, 1, {})
        candidates = RetrievalCandidates("table-figure-e2e", [candidate], {}, "bm25-baseline-v1")
        result = get_source_context(candidates, demo.lookup, demo.blocks, document_scope=refs)
        self.assertEqual(result.status, "success", result.diagnostics)
        return result.data

    def test_clean_table_retrieval_anchoring_and_t01_with_search_only_figure(self):
        demo = self.ingest_demo("combined")
        table, = [chunk for chunk in demo.chunks if "table_context" in chunk]
        figure, = [chunk for chunk in demo.chunks if "figure_context" in chunk]
        table_id = table["source_block_ids"][0]
        block = demo.blocks[table_id]
        workspace = Workspace(self.root / "library", Demo, seed=demo)
        self.addCleanup(workspace.close)
        ids = [workspace.seed_key]

        _, primary, chunks, blocks, scope = workspace._inputs(ids, "primary")
        self.assertIn(table["chunk_id"], {hit["chunk_id"] for hit in primary.search(QUESTION)})
        self.assertNotIn(figure["chunk_id"], {chunk["chunk_id"] for chunk in primary.chunks})
        self.assertEqual(primary.search(FIGURE_QUERY), [])
        explicit = workspace.search(FIGURE_QUERY, 3, ids)
        source, = explicit["sources"]
        self.assertEqual(source["chunk_id"], figure["chunk_id"])
        self.assertTrue(source["search_only"])
        self.assertEqual(source["evidence_refs"], [])

        item, = self.source_context(demo, table).evidence_items
        self.assertFalse(item.review_required)
        self.assertIsNone(item.human_review)
        self.assertIn("예산 | 2025년: 1,350", table["search_text"])
        self.assertEqual(item.context_text.splitlines()[0], UNIT_LABEL)
        self.assertIn(RENDERED_FACT, item.context_text)
        positions = item.table_context["exact_cell_positions"]
        facts = table["table_context"]["cells"]
        self.assertEqual(len(positions), len(facts))
        for fact, position in zip(facts, positions, strict=True):
            cell = fact["source_cell"]["source_span"]
            self.assertEqual(cell["block_id"], table_id)
            start, end = position["value"]
            anchored, = [span for span in item.context_spans if (span.context_start, span.context_end) == (start, end)]
            self.assertEqual((anchored.block_id, anchored.source_start), (table_id, cell["start_char"]))
            self.assertEqual(item.context_text[start:end], block["text"][cell["start_char"]:cell["end_char"]])
            self.assertEqual(item.context_text[start:end], fact["value"])
            self.assertEqual(item.context_text[slice(*position["unit"])], UNIT_LABEL)
        for mapping in item.context_spans:
            text = item.context_text[mapping.context_start:mapping.context_end]
            self.assertEqual(text, blocks[mapping.block_id]["text"][mapping.source_start:mapping.source_start + len(text)])
        anchor, = item.source_refs
        self.assertEqual(anchor["block_id"], table_id)
        self.assertEqual(block["text"][anchor["start_offset"]:anchor["end_offset"]], table["text"])
        locator = block["source_locator"]
        self.assertEqual(anchor["source_locator"], locator)
        self.assertEqual(locator["coordinate_space"], "pymupdf_unrotated_page")
        for actual, expected in zip(locator["bbox"], TABLE_BBOX, strict=True):
            self.assertAlmostEqual(actual, expected, delta=0.5)

        generator = DraftAnswerNode("mock", "http://localhost:11434")
        workflow = DocumentQAWorkflow(primary, chunks, blocks, generator)
        task = RoutedTask("clean-table-qa", QUESTION, scope, "bm25-baseline-v1", "fixed-context-v1")

        def respond(*, messages, **_):
            payload = json.loads(messages[-1]["content"])
            table_evidence, = [value for value in payload["evidence"] if value["chunk_id"] == table["chunk_id"]]
            self.assertIn(RENDERED_FACT, table_evidence["context_text"])
            self.assertNotIn(figure["chunk_id"], {value["chunk_id"] for value in payload["evidence"]})
            if "claim" in payload:
                return json.dumps(dict(claim_id=payload["claim"]["claim_id"], verdict="supported", reason="모의 확인"))
            return json.dumps(dict(claims=[dict(claim_text=ANSWER, evidence_refs=[table["chunk_id"]])], unanswered_items=[]))

        with patch.object(generator.client, "chat", side_effect=respond) as model:
            qa = workflow.run(task)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(len(qa.verified_claims), 1, qa)
        verified, = qa.verified_claims
        self.assertEqual((verified.verdict, verified.claim_text), (Verdict.SUPPORTED, ANSWER))
        citation, = verified.sources
        self.assertEqual(citation.chunk_id, table["chunk_id"])
        ref, = citation.source_refs
        self.assertEqual((ref["block_id"], ref["source_locator"]), (table_id, locator))
        self.assertIn("1,350", block["text"][ref["start_offset"]:ref["end_offset"]])

        figure_bundle = self.source_context(demo, figure)
        claim = DraftClaim("figure-claim", "해오라기 관측 횟수가 10회이다.", [figure["chunk_id"]])
        verifier = VerifyGroundingNode(generator.client, source_blocks=blocks)
        with patch.object(generator.client, "chat") as model:
            result = verifier.run(figure_bundle.request_ref, ReviewDraft(figure_bundle.request_ref, [claim], []), figure_bundle)
        model.assert_not_called()
        withheld, = result.data.checks
        self.assertEqual(withheld.verdict, Verdict.INSUFFICIENT)
        self.assertIn("검색 전용", withheld.reason)
        self.assertEqual(withheld.source_refs, {})

    def test_rejected_repair_keeps_cells_queryable_without_workspace_approval(self):
        clean = self.ingest_demo("clean")
        rejected = self.ingest_demo("rejected", broken=True)
        original, = [chunk for chunk in clean.chunks if "table_context" in chunk]
        table, = [chunk for chunk in rejected.chunks if "table_context" in chunk]
        self.assertEqual(table["text"], original["text"])
        self.assertEqual(table["table_context"]["cells"], original["table_context"]["cells"])
        self.assertIs(table["review_required"], False)

        workspace = Workspace(self.root / "review-library", Demo, seed=rejected)
        self.addCleanup(workspace.close)
        key = workspace.seed_key
        self.assertEqual(workspace.review_queue(key)["entries"], [])
        approvals = {}
        _, primary, _, _, _ = workspace._inputs([key], "primary", approval_snapshot=approvals)
        self.assertEqual(approvals, {})
        self.assertIn(table["chunk_id"], {hit["chunk_id"] for hit in primary.search(QUESTION)})

        item, = self.source_context(rejected, table).evidence_items
        self.assertFalse(item.review_required)
        self.assertIsNone(item.human_review)
        self.assertEqual(item.table_context["source_path"], "pdf_text")
        self.assertEqual(item.table_context["review_status"], "repair_rejected")
        self.assertIn("structure_fix_rejected", item.table_context["review_reasons"])
        self.assertIn(RENDERED_FACT, item.context_text)
        self.assertEqual(len(item.table_context["exact_cell_positions"]), len(table["table_context"]["cells"]))
        span, = table["source_spans"]
        source_ref, = item.source_refs
        self.assertEqual(source_ref["source_locator"], span["source_locator"])
        self.assertEqual(source_ref["source_locator"]["bbox"], TABLE_BBOX)

    def test_workspace_upload_runs_the_real_worker_and_registers_native_fallback(self):
        integration_env = Path(__file__).resolve().parents[2] / "ReportAnchor-integration" / ".venv"
        pdf_python = next((path for path in (integration_env / "Scripts/python.exe", integration_env / "bin/python")
                           if path.is_file()), None)
        if pdf_python is None:
            self.skipTest("ReportAnchor-integration PDF interpreter is unavailable")
        docling_installed = subprocess.check_output(
            [str(pdf_python), "-c", "import importlib.util; print(importlib.util.find_spec('docling') is not None)"],
            timeout=20,
        ).strip() == b"True"
        if docling_installed:
            self.skipTest("The fallback fixture requires an interpreter without Docling")

        workspace = Workspace(self.root / "upload-library", Demo, pdf_python=pdf_python,
                              extractor="table-figure", ingest_timeout=15)
        self.addCleanup(workspace.close)
        with patch.dict(os.environ, {"REPORTANCHOR_ALLOW_CLOUD": "0", "REPORTANCHOR_TABLE_FIGURE_VLM": "off"}):
            job = workspace.upload(self.pdf.name, self.pdf.read_bytes())
            deadline = time.monotonic() + 20
            while job["status"] not in {"completed", "error"} and time.monotonic() < deadline:
                time.sleep(0.03)
                job = workspace.job(job["id"])
        self.assertEqual(job["status"], "completed", job.get("error"))
        record = job["result"]
        self.assertEqual(record["extractor"], "pymupdf")
        self.assertEqual(record["extraction_notice"], DOCLING_NOTICE)
        self.assertEqual(record["table_count"], 0)
        self.assertEqual(record["figure_count"], 0)
        native = workspace.demo(record["id"])
        self.assertTrue(native.chunks)
        self.assertTrue(all("layer" not in chunk for chunk in native.chunks))
