"""Offline integration tests for the upload engine and its CLI entry point."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pymupdf

from rag.contracts import DocumentRef, RetrievalCandidate, RetrievalCandidates
from rag.ingest.table_figure import engine
from rag.ingest.table_figure.extract_docling import DoclingUnavailable
from rag.ingest.table_figure.vlm_client import MockVlmClient, VlmResponseError
from rag.nodes.get_source_context import (
    anchored_table_cells, anchored_table_unit, build_chunk_lookup, get_source_context, load_block_lookup,
    reconstruct_chunk_text,
)
from rag.retrieval.bm25 import load_chunks
from scripts import ingest_uploaded_pdf
from table_figure_fixtures import X, Y, docling_page, fixture_pages, make_table_pdf
from test_table_figure_engine import repair_answer


IMAGE_TABLE = (
    "<table><thead><tr><th>Amount</th><th>2025</th></tr></thead>"
    "<tbody><tr><th scope='row'>Revenue</th><td>90</td></tr></tbody></table>"
)


class TableFigureIngestTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pdf = make_table_pdf(self.root / "original.pdf")
        self.output = self.root / "output"

    def extract(self, pages, **kwargs):
        runner = Mock(return_value=(pages, {"settings": {}}))
        result = engine.ingest_table_figure(self.pdf, self.output, docling_runner=runner, **kwargs)
        return result, load_chunks(self.output / result["chunks"]), load_block_lookup(self.output / result["blocks"])

    def test_offline_path_a_keeps_native_rows_and_exact_table_cell_and_unit_anchors(self):
        final_pdf = self.root / "library" / "renamed.pdf"
        result, chunks, blocks = self.extract(fixture_pages(), final_pdf=final_pdf)
        native_out = self.root / "native"
        native = ingest_uploaded_pdf.ingest(self.pdf, native_out, final_pdf)
        self.assertEqual([chunk for chunk in chunks if "layer" not in chunk], load_chunks(native_out / native["chunks"]))
        self.assertEqual({key: block for key, block in blocks.items() if "layer" not in block},
                         load_block_lookup(native_out / native["blocks"]))
        self.assertEqual(result["extractor"], "table-figure-v1")
        self.assertEqual(result["vlm"], "off")
        self.assertEqual(result["table_count"], 1)
        self.assertEqual(result["figure_count"], 0)
        self.assertEqual(result["no_native_text_pages"], [2])
        self.assertIn("1개", result["extraction_notice"])
        table, = [chunk for chunk in chunks if "table_context" in chunk]
        self.assertFalse(table["review_required"])
        self.assertEqual(table["text"], reconstruct_chunk_text(table, blocks))
        self.assertEqual(table["table_context"]["source_path"], "pdf_text")
        self.assertEqual([fact["value"].text for fact in anchored_table_cells(table, blocks)],
                         ["1,200", "1,350", "1,180", "△20"])
        self.assertIn("백만원", anchored_table_unit(table, blocks).text)
        self.assertFalse(any(chunk.get("pdf_pages") == [2] for chunk in chunks))

        native_extracted, = (self.output / "extracted").iterdir()
        manifest = json.loads((native_extracted / "manifest.json").read_text(encoding="utf-8"))
        extraction_summary = json.loads((native_extracted / "summary.json").read_text(encoding="utf-8"))
        chunking_report = json.loads((self.output / "rag" / "chunking_report.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["local_file"], str(final_pdf))
        self.assertEqual(extraction_summary["output_dir"], str(final_pdf.parent / native_extracted.relative_to(self.output)))
        self.assertEqual(chunking_report["input_dir"], extraction_summary["output_dir"])
        self.assertEqual(chunking_report["output_dir"], str(final_pdf.parent / "rag"))

    def test_rotated_pdf_stores_unrotated_table_bbox(self):
        self.pdf = self.root / "rotated.pdf"
        with pymupdf.open() as document:
            page = document.new_page(width=300, height=500)
            page.insert_text((60, 400), "Budget")
            page.insert_text((140, 400), "1200")
            page.set_rotation(90)
            document.save(self.pdf)
        cells = [dict(row=0, col=col, row_span=1, col_span=1, bbox=bbox)
                 for col, bbox in enumerate(([65, 40, 135, 115], [65, 115, 135, 190]))]
        regions = {1: {"size": [500, 300], "tables": [{"bbox": [65, 40, 135, 190], "cells": cells}]}}
        _, chunks, blocks = self.extract(regions)
        table, = [chunk for chunk in chunks if "table_context" in chunk]
        locator = table["source_spans"][0]["source_locator"]
        self.assertEqual(locator["bbox"], [40, 365, 190, 435])
        self.assertEqual(locator["coordinate_space"], "pymupdf_unrotated_page")
        self.assertEqual(reconstruct_chunk_text(table, blocks), "| Budget | 1200 |")

    def test_repair_rejection_keeps_path_a_cells_available_without_approval(self):
        regions = fixture_pages(broken=True)
        _, baseline, _ = self.extract(regions)
        client = MockVlmClient({"repair_structure": lambda _request: {"cells": []}})
        _, chunks, blocks = self.extract(regions, vlm_client=client)
        table, = [chunk for chunk in chunks if "table_context" in chunk]
        reference, = [chunk for chunk in baseline if "table_context" in chunk]
        self.assertIn("repair_structure", [request.task for request in client.requests])
        self.assertIs(table["review_required"], False)
        self.assertEqual(table["table_context"]["source_path"], "pdf_text")
        self.assertEqual(table["table_context"]["review_status"], "repair_rejected")
        self.assertIn("structure_fix_rejected", table["table_context"]["review_reasons"])
        self.assertEqual(table["text"], reference["text"])
        self.assertEqual(table["table_context"]["cells"], reference["table_context"]["cells"])
        self.assertEqual(table["source_spans"], reference["source_spans"])
        self.assertTrue(anchored_table_cells(table, blocks))

    def test_image_table_and_figure_are_kept_out_of_native_chunks(self):
        with pymupdf.open(self.pdf) as document:
            document[0].insert_text((80, 565), "43")
            document.saveIncr()
        regions = fixture_pages(picture={"bbox": [72, 490, 300, 625], "label": "bar_chart", "caption_text": "Chart caption"})
        client = MockVlmClient({
            "image_table": lambda _request: {"html": IMAGE_TABLE, "title": "Image title", "unit": "Model unit"},
            "figure_observations": lambda _request: {"kind": "bar_chart", "title": "Printed heading",
                                                     "data_labels": [{"value": "43"}, {"value": "999"}],
                                                     "estimated_values": [{"value": "777"}]},
            "figure_description": lambda _request: {"description": "Ｆigure description"},
        })
        result, chunks, blocks = self.extract(regions, vlm_client=client)
        self.assertEqual((result["table_count"], result["figure_count"], result["review_chunks"]), (2, 1, 1))
        self.assertEqual(result["vlm"], "cloud")
        image_table, = [chunk for chunk in chunks if (chunk.get("table_context") or {}).get("source_path") == "image_model"]
        self.assertIs(image_table["review_required"], False)
        self.assertEqual(image_table["table_context"]["review_status"], "needs_source_check")
        self.assertIn("image_extraction", image_table["table_context"]["review_reasons"])
        fact, = image_table["table_context"]["cells"]
        self.assertEqual(fact["value"], "90")
        self.assertIsNone(fact["source_cell"]["bbox_pdf_pt"])
        anchored, = anchored_table_cells(image_table, blocks)
        self.assertEqual(anchored["value"].text, "90")
        self.assertEqual(anchored["value"].source_locator["bbox"], [0, 0, 595, 842])
        self.assertNotIn("unit_source", image_table["table_context"])
        self.assertIn("Image title", image_table["search_text"])

        figure, = [chunk for chunk in chunks if "figure_context" in chunk]
        self.assertTrue(figure["search_only"] and figure["review_required"])
        self.assertTrue(blocks[figure["source_block_ids"][0]]["search_only"])
        self.assertEqual(figure["text"], "[그림 메타데이터]")
        self.assertEqual(reconstruct_chunk_text(figure, blocks), figure["text"])
        self.assertEqual(figure["search_text"], "Chart caption Printed heading 43 Figure description")
        self.assertEqual(figure["figure_context"]["description"], {"text": "Ｆigure description", "use": "search_only"})
        self.assertNotIn("table_context", figure)
        for chunk in chunks:
            self.assertNotIn("Figure description", chunk["text"])
            self.assertNotIn("Ｆigure description", chunk["text"])

    def test_failed_image_read_preserves_native_and_reports_incomplete_region(self):
        def fail(_request):
            raise VlmResponseError("model response failed")

        client = MockVlmClient({"image_table": fail})
        result, chunks, _ = self.extract(fixture_pages(), vlm_client=client)
        self.assertEqual(result["extractor"], "table-figure-v1")
        self.assertIn("1개", result["extraction_notice"])
        self.assertEqual(result["table_count"], 1)
        self.assertFalse(any(chunk.get("pdf_pages") == [2] for chunk in chunks))

    def test_image_only_pdf_requires_searchable_output_and_retains_path_b(self):
        scan_pdf = self.root / "scan.pdf"
        with pymupdf.open(self.pdf) as source, pymupdf.open() as scan:
            scan.insert_pdf(source, from_page=1, to_page=1)
            scan.save(scan_pdf)
        self.pdf = scan_pdf
        regions = {1: fixture_pages()[2]}
        with self.assertRaises(ValueError) as native_error:
            ingest_uploaded_pdf.ingest(self.pdf, self.root / "native")
        with self.assertRaises(ValueError) as empty_error:
            self.extract(regions)
        self.assertEqual(str(empty_error.exception), str(native_error.exception))
        # The CLI now runs local OCR for table-figure like `auto`; expect the error `auto` gives in this environment.
        try:
            ingest_uploaded_pdf.ingest(self.pdf, self.root / "native_ocr", ocr_language="kor+eng")
        except ValueError as error:
            ocr_error = str(error)
        else:
            ocr_error = None  # OCR is installed and read text, so the upload is no longer empty.
        argv = ["ingest_uploaded_pdf.py", "--pdf", str(self.pdf), "--out", str(self.output), "--extractor", "table-figure"]
        for runner in (Mock(return_value=(regions, {})), Mock(side_effect=DoclingUnavailable())):
            with self.subTest(docling_failed=runner.side_effect is not None):
                if ocr_error is None:
                    continue
                output = StringIO()
                with patch("sys.argv", argv), redirect_stdout(output), patch.object(engine, "run_docling", runner):
                    with patch.object(engine, "make_vlm_client_from_env", return_value=None):
                        self.assertEqual(ingest_uploaded_pdf.main(), 2)
                self.assertEqual(json.loads(output.getvalue()), {"status": "error", "error": ocr_error})

        client = MockVlmClient({"image_table": lambda _request: {"html": IMAGE_TABLE}})
        result, chunks, blocks = self.extract(regions, vlm_client=client)
        self.assertEqual(result["no_native_text_pages"], [1])
        self.assertEqual((result["table_count"], result["chunk_count"], result["review_chunks"]), (1, 1, 0))
        table, = chunks
        self.assertIs(table["review_required"], False)
        self.assertEqual(table["table_context"]["source_path"], "image_model")
        self.assertIn("image_extraction", table["table_context"]["review_reasons"])
        fact, = anchored_table_cells(table, blocks)
        self.assertEqual(fact["value"].text, "90")

    def test_all_table_paths_render_anchored_facts_without_approval(self):
        with pymupdf.open(self.pdf) as document:
            document.fullcopy_page(0)
            document.saveIncr()
        regions = fixture_pages(picture={"bbox": [72, 490, 300, 625], "label": "bar_chart"})
        regions[3] = docling_page(broken=True)
        client = MockVlmClient({
            "repair_structure": repair_answer,
            "image_table": lambda _request: {"html": IMAGE_TABLE},
            "figure_observations": lambda _request: {"kind": "bar_chart", "title": "Chart"},
            "figure_description": lambda _request: {"description": "Figure description"},
        })
        result, chunks, blocks = self.extract(regions, vlm_client=client)
        tables = [chunk for chunk in chunks if "table_context" in chunk]
        figure, = [chunk for chunk in chunks if "figure_context" in chunk]
        self.assertIs(figure["search_only"], True)
        self.assertIs(figure["review_required"], True)

        table_bbox = [X[0], Y[0], X[-1], Y[-1]]
        expected = {
            "pdf_text": ("ok", ["row_header_inferred"], table_bbox, "2025 / 예산: 1,350"),
            "pdf_text+structure_fix": ("ok", [], table_bbox, "2025 / 예산: 1,350"),
            "image_model": ("needs_source_check", ["image_extraction"], [0, 0, 595, 842], "2025 / Revenue: 90"),
        }
        self.assertCountEqual([chunk["table_context"]["source_path"] for chunk in tables], list(expected))
        doc_id, version = result["doc_id"], result["version"]
        candidates = [RetrievalCandidate(chunk["chunk_id"], doc_id, version, rank, {})
                      for rank, chunk in enumerate(tables, start=1)]
        retrieval = RetrievalCandidates("all-table-paths", candidates, {}, "test")
        source_context = get_source_context(retrieval, build_chunk_lookup(chunks), blocks,
                                            document_scope=[DocumentRef(doc_id, version)])
        self.assertEqual(source_context.status, "success", source_context.diagnostics)
        evidence = {item.chunk_id: item for item in source_context.data.evidence_items}

        for chunk in tables:
            context = chunk["table_context"]
            source_path = context["source_path"]
            status, reasons, bbox, rendered_fact = expected[source_path]
            with self.subTest(source_path=source_path):
                self.assertIs(chunk["review_required"], False)
                self.assertEqual(context["review_status"], status)
                self.assertEqual(context["review_reasons"], reasons)
                span, = chunk["source_spans"]
                block = blocks[span["block_id"]]
                self.assertIs(block["review_required"], False)
                self.assertEqual(block["review_reasons"], reasons)
                self.assertEqual(span["source_locator"]["bbox"], bbox)

                item = evidence[chunk["chunk_id"]]
                self.assertIs(item.review_required, False)
                self.assertIsNone(item.human_review)
                self.assertIn(rendered_fact, item.context_text)
                positions = item.table_context["exact_cell_positions"]
                self.assertEqual(item.table_context, {**context, "exact_cell_positions": positions})
                for position, fact in zip(positions, context["cells"], strict=True):
                    start, end = position["value"]
                    self.assertEqual(item.context_text[start:end], fact["value"])
                    value_span, = [mapping for mapping in item.context_spans
                                   if (mapping.context_start, mapping.context_end) == (start, end)]
                    cell_span = fact["source_cell"]["source_span"]
                    self.assertEqual((value_span.block_id, value_span.source_start),
                                     (cell_span["block_id"], cell_span["start_char"]))
                    self.assertEqual(value_span.source_locator, span["source_locator"])
                source_ref, = item.source_refs
                self.assertEqual(source_ref["source_locator"], span["source_locator"])

    def test_docling_unavailable_and_conversion_failure_fall_back(self):
        native_out = self.root / "native"
        native = ingest_uploaded_pdf.ingest(self.pdf, native_out)
        for error in (DoclingUnavailable(), RuntimeError("conversion failed")):
            with self.subTest(error=type(error).__name__):
                client = MockVlmClient()
                result = engine.ingest_table_figure(self.pdf, self.output, vlm_client=client,
                                                    docling_runner=Mock(side_effect=error))
                self.assertEqual({key: result[key] for key in native}, native)
                self.assertEqual(result["extractor"], "pymupdf")
                self.assertEqual(result["vlm"], "off")
                self.assertIn("Docling", result["extraction_notice"])
                self.assertEqual((self.output / result["chunks"]).read_bytes(), (native_out / native["chunks"]).read_bytes())
                self.assertEqual(client.requests, [])

    def test_invalid_derived_bbox_falls_back_before_dataset_publication(self):
        regions = fixture_pages()
        # Cropping can succeed because of padding even though the original region has zero area.
        regions[1]["tables"][0]["bbox"] = [72, 200, 72, 290]
        client = MockVlmClient({"image_table": lambda _request: {"html": IMAGE_TABLE}})
        result, chunks, _ = self.extract(regions, vlm_client=client)
        self.assertEqual(result["extractor"], "pymupdf")
        self.assertEqual(result["extraction_notice"], engine.INVALID_OUTPUT_NOTICE)
        self.assertTrue(chunks)
        self.assertFalse((self.output / engine.DATASET_DIR).exists())

    def test_cli_dispatches_and_prints_the_upload_envelope(self):
        out = StringIO()
        argv = ["ingest_uploaded_pdf.py", "--pdf", str(self.pdf), "--out", str(self.output), "--extractor", "table-figure"]
        with patch("sys.argv", argv), redirect_stdout(out), patch.object(engine, "make_vlm_client_from_env", return_value=None):
            with patch.object(engine, "run_docling", return_value=(fixture_pages(), {})) as runner:
                self.assertEqual(ingest_uploaded_pdf.main(), 0)
        runner.assert_called_once_with(self.pdf, [1, 2], cache_dir=None)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["data"]["extractor"], "table-figure-v1")
        self.assertTrue((self.output / payload["data"]["chunks"]).is_file())

    def test_cli_redirects_library_stdout_noise_to_stderr(self):
        out, err = StringIO(), StringIO()
        argv = ["ingest_uploaded_pdf.py", "--pdf", str(self.pdf), "--out", str(self.output), "--extractor", "table-figure"]

        def noisy_docling(*_args, **_kwargs):
            print("Skipping page separator extraction on page 9: 12882 separator candidates exceed the limit of 5000.")
            return fixture_pages(), {}

        with patch("sys.argv", argv), redirect_stdout(out), redirect_stderr(err), \
                patch.object(engine, "make_vlm_client_from_env", return_value=None), \
                patch.object(engine, "run_docling", side_effect=noisy_docling):
            self.assertEqual(ingest_uploaded_pdf.main(), 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["status"], "success")
        self.assertIn("Skipping page separator extraction", err.getvalue())

    def test_invalid_pdf_is_rejected_before_docling(self):
        self.pdf.write_text("not a PDF", encoding="utf-8")
        runner = Mock()
        with self.assertRaises(pymupdf.FileDataError):
            engine.ingest_table_figure(self.pdf, self.output, docling_runner=runner)
        runner.assert_not_called()


class TableFigureVlmEnvironmentTests(unittest.TestCase):
    def test_no_key_lookup_before_both_opt_ins(self):
        for value, provider in (("0", "cloud"), ("true", "off"), ("1", "")):
            with self.subTest(value=value, provider=provider):
                def getenv(name, default=None):
                    if name == "OLLAMA_API_KEY":
                        self.fail("Ollama credential checked before cloud opt-in")
                    return {"REPORTANCHOR_ALLOW_CLOUD": value, "REPORTANCHOR_TABLE_FIGURE_VLM": provider}.get(name, default)

                with patch.object(engine.os, "getenv", side_effect=getenv):
                    self.assertIsNone(engine.make_vlm_client_from_env())

    def test_missing_key_disables_cloud_and_present_key_passes_only_env_name(self):
        env = {"REPORTANCHOR_ALLOW_CLOUD": "true", "REPORTANCHOR_TABLE_FIGURE_VLM": "cloud"}
        with patch.dict(engine.os.environ, env, clear=True):
            self.assertIsNone(engine.make_vlm_client_from_env())
            with patch.dict(engine.os.environ, {"OLLAMA_API_KEY": "present"}):
                client = engine.make_vlm_client_from_env()
                self.assertEqual(client.model, "deepseek-v4.1-flash")
                self.assertTrue(client.allow_live)
                self.assertIs(client.think, False)
                self.assertEqual(client.api_key_env, "OLLAMA_API_KEY")
                self.assertIsNone(client.cache.root)
                with tempfile.TemporaryDirectory() as cache_dir:
                    config = {"REPORTANCHOR_TABLE_FIGURE_CACHE": cache_dir, "REPORTANCHOR_TABLE_FIGURE_MODEL": "custom"}
                    with patch.dict(engine.os.environ, config):
                        client = engine.make_vlm_client_from_env()
                        self.assertEqual(client.model, "custom")
                        self.assertEqual(client.cache.root, Path(cache_dir))
