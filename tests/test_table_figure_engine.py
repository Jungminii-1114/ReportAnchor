import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from rag.ingest.table_figure.common import Word, page_words
from rag.ingest.table_figure.path_a import build_table
from rag.ingest.table_figure.pipeline import process_pdf, render_crop
from rag.ingest.table_figure.repair_structure import validate_response
from rag.ingest.table_figure.route import region_stats, route_page
from rag.ingest.table_figure.schema_validator import validate
from rag.ingest.table_figure.table_build import empty_document, header_path
from rag.ingest.table_figure.vlm_client import (
    DryRunSkipped,
    LiveCallBlocked,
    MockVlmClient,
    VlmResponseError,
)
from table_figure_fixtures import TEXTS, docling_page, fixture_pages, make_table_pdf


def repair_answer(request):
    words = json.loads(request.prompt.rsplit("\n", 1)[1])
    ids_by_text = {word["text"]: word["id"] for word in words}
    return {
        "num_rows": 3,
        "num_cols": 3,
        "cells": [
            {
                "row": row,
                "col": col,
                "words": [ids_by_text[text]],
                "header": row == 0 or col == 0,
            }
            for row, texts in enumerate(TEXTS)
            for col, text in enumerate(texts)
        ],
    }


class TableFigurePipelineTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.pdf = make_table_pdf(Path(folder) / "tables.pdf")

    def test_clean_path_a_without_vlm_uses_pdf_words_and_links(self):
        doc, info = process_pdf(self.pdf, [2, 1, 1], docling_pages=fixture_pages(), doc_id="tables")
        self.assertEqual(info["schema_errors"], [])
        self.assertEqual(doc["schema_version"], "table-figure-v1")
        self.assertEqual(doc["document"]["pages"], [1, 2])
        self.assertEqual([r["outcome"] for r in info["regions"]], ["pdf_text", "skipped_no_reader"])
        table, = doc["tables"]
        self.assertEqual(table["source_path"], "pdf_text")
        self.assertEqual(table["review"]["status"], "ok")
        self.assertEqual(table["title"]["text"], "<표 1> 연도별 예산")
        self.assertEqual(table["unit"]["text"], "(단위: 백만원)")
        self.assertTrue(all(table[field]["bbox"] and table[field]["word_ids"] for field in ("title", "unit")))

        words_by_id = {word["id"]: word for word in info["words_by_page"][1]}
        by_id = {cell["cell_id"]: cell for cell in table["cells"]}
        self.assertEqual(by_id["p0001_t01_r02_c02"]["text"], "△20")
        self.assertEqual(
            header_path(by_id["p0001_t01_r01_c02"], by_id),
            {"row": ["예산"], "col": ["2025"]},
        )
        for cell in table["cells"]:
            self.assertEqual(cell["text"], " ".join(words_by_id[word_id]["text"] for word_id in cell["word_ids"]))
            self.assertTrue(cell["bbox"])
            self.assertNotIn("column_header", cell)
            self.assertNotIn("row_header", cell)

    def test_path_a_overlap_and_missing_words_keep_reviewable_tables(self):
        with pymupdf.open(self.pdf) as pdf:
            words = page_words(pdf[0], 1)
        for options, reason in (
            ({"broken": True}, "overlapping_slot"),
            ({"drop_bbox_cell": (2, 1)}, "missing_words"),
        ):
            with self.subTest(reason=reason):
                result = build_table(docling_page(**options)["tables"][0], 1, "p0001_t01", words)
                self.assertTrue(result.needs_repair)
                self.assertIn(reason, result.diagnostics["reasons"])
                self.assertEqual(result.table["review"]["status"], "needs_review")
                doc = empty_document("tables", "0" * 64, [1])
                doc["tables"].append(result.table)
                self.assertEqual(validate(doc), [])
                if reason == "overlapping_slot":
                    self.assertTrue(result.table["provenance"]["overlapping_cells"])
                    self.assertEqual(
                        [cell["text"] for cell in result.table["cells"]],
                        [text for row in TEXTS for text in row],
                    )
                else:
                    self.assertIn("1,180", result.diagnostics["missing_text"])

    def test_display_coordinates_align_rotated_words_and_crops(self):
        path = self.pdf.with_name("rotated.pdf")
        display_box = [65, 40, 135, 190]
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=300, height=500)
            page.draw_rect((40, 365, 190, 435), color=(1, 0, 0), fill=(1, 0, 0))
            page.insert_text((60, 400), "Budget")
            page.insert_text((140, 400), "1200")
            page.set_rotation(90)
            crop = pymupdf.Pixmap(render_crop(page, display_box, dpi=72))
            self.assertEqual((crop.width, crop.height), (78, 158))
            self.assertEqual(crop.pixel(8, 8), (255, 0, 0))
            pdf.save(path)

        regions = {1: {"tables": [{
            "bbox": display_box,
            "cells": [
                {"row": 0, "col": 0, "row_span": 1, "col_span": 1, "bbox": [65, 40, 135, 115]},
                {"row": 0, "col": 1, "row_span": 1, "col_span": 1, "bbox": [65, 115, 135, 190]},
            ],
        }]}}
        doc, info = process_pdf(path, [1], docling_pages=regions, doc_id="rotated")
        self.assertEqual(info["schema_errors"], [])
        table, = doc["tables"]
        self.assertEqual(table["bbox"], display_box)
        self.assertEqual([cell["text"] for cell in table["cells"]], ["Budget", "1200"])
        self.assertEqual(
            {wid for cell in table["cells"] for wid in cell["word_ids"]},
            {word["id"] for word in info["words_by_page"][1]},
        )
        for word in info["words_by_page"][1]:
            self.assertIn(pymupdf.Rect(word["bbox"]), pymupdf.Rect(display_box))

    def test_routing_distinguishes_regions_and_scans(self):
        regions = fixture_pages(picture={"bbox": [72, 500, 400, 700], "label": "bar_chart"})
        regions[1]["pictures"].extend([
            {"bbox": [500, 20, 520, 40], "label": "logo"},
            {"bbox": [72, 200, 372, 290], "label": "table_image"},
        ])
        regions[1]["tables"].append({"bbox": [72, 720, 400, 800], "cells": []})
        doc, info = process_pdf(self.pdf, [1, 2], docling_pages=regions, doc_id="tables")
        self.assertEqual(
            [(r["region_id"], r["route"]) for r in info["regions"]],
            [
                ("p0001_t01", "pdf_text"),
                ("p0001_t02", "image_model"),
                ("p0001_f01", "figure"),
                ("p0001_f02", "register_only"),
                ("p0002_s01", "image_model"),
            ],
        )
        self.assertTrue(all(fig["source_path"] == "register_only" for fig in doc["figures"]))
        self.assertEqual(info["counts"]["scanned_pages"], 1)
        self.assertEqual(
            route_page(1, {}, [Word("w1", 1, "body", (5, 5, 15, 20), (0, 0))], [], (100, 100)),
            [],
        )

    def test_raster_union_does_not_double_count(self):
        images = [[0, 0, 100, 35], [0, 0, 100, 35], [0, 10, 100, 40]]
        self.assertEqual(region_stats([0, 0, 100, 100], [], images)["raster_cover"], 0.4)
        self.assertEqual(route_page(1, {}, [], images, (100, 100)), [])
        words = [Word("w1", 1, "12", (10, 10, 20, 20), (0, 0))]
        regions = {"tables": [{"bbox": [0, 0, 40, 30]}]}
        self.assertEqual(route_page(1, regions, words, [], (100, 100))[0].route, "pdf_text")
        self.assertEqual(
            route_page(1, regions, words, [[0, 0, 100, 100]], (100, 100))[0].route,
            "image_model",
        )

    def test_repair_rebuilds_cells_and_keeps_located_metadata(self):
        client = MockVlmClient({"repair_structure": repair_answer})
        doc, info = process_pdf(self.pdf, [1], docling_pages=fixture_pages(broken=True),
                                doc_id="tables", repair_client=client)
        self.assertEqual(info["schema_errors"], [])
        self.assertEqual(info["counts"]["repair_accepted"], 1)
        self.assertEqual(info["regions"][0]["repair"]["vlm_source"], "mock")
        table, = doc["tables"]
        self.assertEqual(table["source_path"], "pdf_text+structure_fix")
        self.assertEqual(table["review"]["status"], "ok")
        self.assertEqual(table["unit"]["text"], "(단위: 백만원)")
        self.assertEqual(table["title"]["text"], "<표 1> 연도별 예산")
        for cell in table["cells"]:
            self.assertEqual(cell["text"], TEXTS[cell["row"]][cell["col"]])
            self.assertTrue(cell["bbox"] and cell["word_ids"])
        request, = client.requests
        self.assertTrue(request.images[0].startswith(b"\x89PNG"))

    def test_repair_rejections_keep_original_cells(self):
        def rejected_answer(case):
            def respond(request):
                answer = repair_answer(request)
                cells = answer["cells"]
                if case == "duplicate":
                    cells[1]["words"].extend(cells[0]["words"])
                if case == "unknown":
                    cells[1]["words"].append("w999")
                if case == "missing":
                    cells[1]["words"].clear()
                if case == "malformed":
                    cells[1]["words"].append({"id": "w1"})
                if case == "outside":
                    answer["outside_words"] = [wid for cell in cells for wid in cell["words"]]
                    for cell in cells:
                        cell["words"].clear()
                if case == "mass_merge":
                    cells[0]["words"] = [wid for cell in cells for wid in cell["words"]]
                    answer["cells"] = cells[:1]
                return answer
            return respond

        regions = fixture_pages(broken=True)
        baseline, _ = process_pdf(self.pdf, [1], docling_pages=regions, doc_id="tables")
        for case in ("duplicate", "unknown", "missing", "malformed", "outside", "mass_merge"):
            with self.subTest(case=case):
                client = MockVlmClient({"repair_structure": rejected_answer(case)})
                doc, info = process_pdf(self.pdf, [1], docling_pages=regions,
                                        doc_id="tables", repair_client=client)
                table, = doc["tables"]
                self.assertEqual(info["schema_errors"], [])
                self.assertEqual(table["cells"], baseline["tables"][0]["cells"])
                self.assertEqual(table["source_path"], "pdf_text")
                self.assertEqual(table["review"]["status"], "repair_rejected")
                self.assertIn("structure_fix_rejected", table["review"]["reasons"])
                self.assertEqual(info["counts"]["repair_rejected"], 1)

    def test_repair_call_failures_keep_original_cells(self):
        def fail_with(error_type):
            def respond(_request):
                raise error_type("mock failure")
            return respond

        regions = fixture_pages(broken=True)
        baseline, _ = process_pdf(self.pdf, [1], docling_pages=regions, doc_id="tables")
        for error_type, outcome, reason, blocked in (
            (LiveCallBlocked, "live_blocked", "repair_blocked", 1),
            (DryRunSkipped, "dry_run", "repair_blocked", 1),
            (VlmResponseError, "repair_error:VlmResponseError", "repair_error:VlmResponseError", 0),
            (RuntimeError, "repair_error:RuntimeError", "repair_error:RuntimeError", 0),
        ):
            with self.subTest(error_type=error_type):
                client = MockVlmClient({"repair_structure": fail_with(error_type)})
                doc, info = process_pdf(self.pdf, [1], docling_pages=regions,
                                        doc_id="tables", repair_client=client)
                table, = doc["tables"]
                self.assertEqual(info["schema_errors"], [])
                self.assertEqual(table["cells"], baseline["tables"][0]["cells"])
                self.assertEqual(table["source_path"], "pdf_text")
                self.assertEqual(table["review"]["status"], "needs_review")
                self.assertIn(reason, table["review"]["reasons"])
                self.assertEqual(info["errors"][0]["error"], outcome)
                self.assertEqual(info["counts"]["vlm_blocked"], blocked)
                self.assertEqual(info["counts"]["repair_failed"], 1 - blocked)

    def test_repair_dimensions_must_be_real_bounded_integers(self):
        for rows, cols in ((True, 1), ("1", 1), (201, 1), (1, 61)):
            with self.subTest(rows=rows, cols=cols):
                self.assertTrue(validate_response({"num_rows": rows, "num_cols": cols, "cells": []}, set()))
