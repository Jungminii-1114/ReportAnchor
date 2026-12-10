import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from rag.ingest.table_figure.figures import VlmFigureAnalyzer, observations_from_response
from rag.ingest.table_figure.path_b import VlmImageTableReader, html_table_to_cells
from rag.ingest.table_figure.pipeline import process_pdf
from rag.ingest.table_figure.schema_validator import validate
from rag.ingest.table_figure.table_build import (
    empty_document,
    empty_table,
    finalize_table,
    header_path,
    link_headers,
    make_cell,
)
from rag.ingest.table_figure.vlm_client import MockVlmClient, VlmResponseError

from table_figure_fixtures import fixture_pages, make_table_pdf


class TableFigureImageTests(unittest.TestCase):
    def test_image_table_parser_preserves_spans_headers_and_first_table(self):
        cells = html_table_to_cells("""
            <table><thead>
              <tr><td rowspan="2">구분</td><th colspan="2">A &amp; <b>B</b><br/>합계</th></tr>
              <tr><td>2024</td><td>2025</td></tr>
            </thead><tbody>
              <tr><th rowspan="0">매출</th><td rowspan="bad" colspan="0">12</td><td></td></tr>
              <tr><td colspan="2">13</td></tr>
            </tbody><tfoot><tr><td>합계</td></tr></tfoot></table>
            <table><tr><td>ignore</td></tr></table>
        """)
        fields = ("row", "col", "row_span", "col_span", "text", "is_header")
        self.assertEqual([tuple(cell[field] for field in fields) for cell in cells], [
            (0, 0, 2, 1, "구분", True),
            (0, 1, 1, 2, "A & B 합계", True),
            (1, 1, 1, 1, "2024", True),
            (1, 2, 1, 1, "2025", True),
            (2, 0, 2, 1, "매출", True),
            (2, 1, 1, 1, "12", False),
            (2, 2, 1, 1, "", False),
            (3, 1, 1, 2, "13", False),
            (4, 0, 1, 1, "합계", False),
        ])
        overlapping = html_table_to_cells('<table><tr><td>A<td rowspan="2">B<tr><td colspan="2">C</table>')
        self.assertEqual([(cell["row"], cell["col"]) for cell in overlapping], [(0, 0), (0, 1), (1, 2)])

    def test_path_b_bounds_model_grid_before_validation(self):
        client = MockVlmClient({"image_table": lambda _: {
            "html": '<table><tr><td rowspan="99999999" colspan="99999999">large</td></tr></table>',
        }})
        table = VlmImageTableReader(client).read(b"image", table_id="p0001_t01", page=1, bbox=[0, 0, 100, 60])
        doc = empty_document("image", "0" * 64, [1])
        doc["tables"].append(table)
        self.assertEqual(validate(doc), [])
        self.assertEqual((table["num_rows"], table["num_cols"]), (200, 200))
        self.assertEqual(table["review"], {
            "status": "needs_review",
            "reasons": ["image_extraction", "grid_limit_exceeded"],
        })

    def test_path_b_uses_pdf_title_and_unit_independently(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        title, unit = "<표 1> 연도별 사업 예산", "(단위: 백만원)"
        box = [40, 130, 260, 230]
        for index, (pdf_title, pdf_unit) in enumerate(((title, unit), (title, None), (None, unit), (None, None))):
            with self.subTest(pdf_title=pdf_title, pdf_unit=pdf_unit):
                path = folder / f"raster{index}.pdf"
                with pymupdf.open() as pdf:
                    page = pdf.new_page(width=300, height=400)
                    if pdf_title:
                        page.insert_text((40, 85), pdf_title, fontsize=12, fontname="korea")
                    if pdf_unit:
                        page.insert_text((180, 119), pdf_unit, fontsize=9, fontname="korea")
                    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 20), False)
                    pixmap.clear_with(220)
                    page.insert_image(box, pixmap=pixmap, keep_proportion=False)
                    pdf.save(path)
                client = MockVlmClient({"image_table": lambda _: {
                    "html": "<table><tr><th>구분</th><th>2025</th></tr><tr><th>예산</th><td>1,200</td></tr></table>",
                    "title": "모델 제목", "unit": "모델 단위", "issues": ["모서리가 흐림"],
                }})
                doc, info = process_pdf(path, [1], docling_pages={1: {"tables": [{"bbox": box}]}},
                                        doc_id="raster", image_reader=VlmImageTableReader(client))
                self.assertEqual(info["schema_errors"], [])
                self.assertEqual(info["errors"], [])
                table, = doc["tables"]
                self.assertEqual(table["source_path"], "image_model")
                self.assertEqual(table["review"], {
                    "status": "needs_source_check", "reasons": ["image_extraction", "model_reported_issues"],
                })
                for cell in table["cells"]:
                    self.assertIsNone(cell["bbox"])
                    self.assertEqual(cell["word_ids"], [])
                self.assertEqual(table["cells"][-1]["text"], "1,200")
                self.assertEqual(
                    header_path(table["cells"][-1], {cell["cell_id"]: cell for cell in table["cells"]}),
                    {"row": ["예산"], "col": ["2025"]},
                )
                words = {word["id"]: word["text"] for word in info["words_by_page"][1]}
                for field, pdf_text, model_text in (("title", pdf_title, "모델 제목"), ("unit", pdf_unit, "모델 단위")):
                    if pdf_text is None:
                        self.assertEqual(table[field], {"text": model_text, "bbox": None})
                    else:
                        self.assertEqual(table[field]["text"], pdf_text)
                        self.assertLess(table[field]["bbox"][3], box[1])
                        self.assertEqual(" ".join(words[wid] for wid in table[field]["word_ids"]), pdf_text)

    def test_empty_scan_distinguishes_no_table_from_failed_model_output(self):
        path = make_table_pdf(Path(self.enterContext(TemporaryDirectory())) / "scan.pdf")
        for issues, outcome, failures in ((["표 없음"], "scanned_page_no_table", 0), ([], "error", 1)):
            with self.subTest(issues=issues):
                client = MockVlmClient({"image_table": lambda _: {"html": "<table></table>", "issues": issues}})
                doc, info = process_pdf(path, [2], docling_pages={}, doc_id="scan",
                                        image_reader=VlmImageTableReader(client))
                self.assertEqual(doc["tables"], [])
                self.assertEqual(info["schema_errors"], [])
                self.assertEqual(info["regions"][0]["outcome"], outcome)
                self.assertEqual(info["counts"]["image_table_failed"], failures)

    def test_figure_pipeline_keeps_description_and_observations_separate(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = make_table_pdf(folder / "figure.pdf", scan_page=False)
        figure_box = [72, 480, 390, 650]
        with pymupdf.open(path) as pdf:
            page = pdf[0]
            page.insert_text((110, 520), "43.3")
            for label, y in (("0", 500), ("20", 550), ("40", 600)):
                width = pymupdf.get_text_length(label, fontsize=11)
                page.insert_text((320 - width / 2, y), label)
            pdf.saveIncr()
        client = MockVlmClient({
            "figure_observations": lambda _: {
                "kind": "bar_chart",
                "data_labels": [{"value": "43.3%"}, {"value": "40"}, {"value": "51"}],
                "estimated_values": [{"value": "62"}],
            },
            "figure_description": lambda _: {"description": "막대가 43.3으로 표시된 도표"},
        })
        regions = fixture_pages(picture={"bbox": figure_box, "label": "bar_chart", "caption_text": "실적"})
        doc, info = process_pdf(path, [1], docling_pages=regions, doc_id="figure",
                                figure_analyzer=VlmFigureAnalyzer(client))
        self.assertEqual(info["schema_errors"], [])
        self.assertEqual([request.task for request in client.requests], ["figure_observations", "figure_description"])
        self.assertIn("Reference PDF words", client.requests[0].prompt)
        self.assertNotIn("Reference PDF words", client.requests[1].prompt)
        fig, = doc["figures"]
        self.assertEqual(fig["caption"], {"text": "실적", "bbox": None})
        self.assertEqual([o["origin"] for o in fig["observations"]], ["printed_label"] * 3 + ["axis_estimate"])
        self.assertEqual([o["verified_in_pdf"] for o in fig["observations"]], [True, False, False, False])
        self.assertEqual(fig["description"], {"text": "막대가 43.3으로 표시된 도표", "use": "search_only"})
        self.assertEqual(fig["review"], {
            "status": "needs_source_check", "reasons": ["image_extraction", "axis_estimates_present"],
        })

    def test_unavailable_verification_is_absent(self):
        response = {"data_labels": [{"value": "0.8"}], "estimated_values": [{"value": "1.5"}]}
        for words in (None, [{"text": "Raster chart", "bbox": [5, 5, 60, 20]}]):
            with self.subTest(words=words):
                label, estimate = observations_from_response(response, words)
                self.assertNotIn("verified_in_pdf", label)
                if words is None:
                    self.assertNotIn("verified_in_pdf", estimate)
                else:
                    self.assertIs(estimate["verified_in_pdf"], False)

    def test_figure_description_failure_preserves_observations(self):
        def fail(_request):
            raise VlmResponseError("bad description")

        client = MockVlmClient({
            "figure_observations": lambda _: {"kind": "other", "title": "실적"},
            "figure_description": fail,
        })
        fig = VlmFigureAnalyzer(client).analyze(b"image", figure_id="p0001_f01", page=1, bbox=[0, 0, 100, 100])
        self.assertEqual(fig["observations"], [{"kind": "title", "text": "실적", "origin": "printed_text"}])
        self.assertIsNone(fig["description"])
        self.assertIn("description_failed", fig["review"]["reasons"])


class TableFigureSchemaTests(unittest.TestCase):
    def test_multilevel_header_paths(self):
        table_id = "p0001_t01"
        cells = [
            make_cell(table_id, 0, 0, "구분", row_span=2, column_header=True),
            make_cell(table_id, 0, 1, "2025년", col_span=2, column_header=True),
            make_cell(table_id, 1, 1, "예산", column_header=True),
            make_cell(table_id, 1, 2, "결산", column_header=True),
            make_cell(table_id, 2, 0, "시설", row_header=True),
            make_cell(table_id, 2, 1, "24"),
            make_cell(table_id, 2, 2, "18"),
            make_cell(table_id, 3, 0, "교통"),
            make_cell(table_id, 3, 1, "35"),
        ]
        self.assertEqual(link_headers(cells), ["row_header_inferred"])
        by_id = {cell["cell_id"]: cell for cell in cells}
        self.assertEqual(header_path(cells[5], by_id), {"row": ["시설"], "col": ["2025년", "예산"]})
        self.assertEqual(header_path(cells[6], by_id), {"row": ["시설"], "col": ["2025년", "결산"]})
        self.assertEqual(header_path(cells[7], by_id), {"row": [], "col": []})
        self.assertEqual(header_path(cells[8], by_id), {"row": ["교통"], "col": ["2025년", "예산"]})

    def test_validator_rejects_invalid_table_and_figure_anchors(self):
        doc = empty_document("schema", "0" * 64, [1])
        table_id = "p0001_t01"
        table = empty_table(table_id, 1, [0, 0, 30, 30], "pdf_text")
        table["cells"] = [
            make_cell(table_id, 0, 0, "a", bbox=[0, 0, 10, 10], word_ids=["w1"]),
            make_cell(table_id, 1, 0, "b", bbox=[0, 10, 10, 20], word_ids=["w2"]),
        ]
        doc["tables"].append(finalize_table(table))
        self.assertEqual(validate(doc), [])
        for change in (
            {"row_span": 2},
            {"word_ids": ["w2"]},
            {"bbox": None},
            {"header_cell_ids": {"row": ["missing"], "col": []}},
        ):
            with self.subTest(change=change):
                invalid = deepcopy(doc)
                invalid["tables"][0]["cells"][0].update(change)
                self.assertTrue(validate(invalid))
        image = deepcopy(doc)
        image["tables"][0]["source_path"] = "image_model"
        self.assertGreaterEqual(len(validate(image)), 3)

        fig = {
            "figure_id": "p0001_f01", "page": 1, "bbox": [0, 0, 20, 20], "kind": "bar_chart", "caption": None,
            "source_path": "image_model", "description": {"text": "실적", "use": "search_only"},
            "review": {"status": "needs_source_check", "reasons": []},
            "observations": [{"kind": "data_label", "text": "10", "origin": "printed_label"}],
        }
        doc["figures"].append(fig)
        self.assertEqual(validate(doc), [])
        fig["observations"][0]["origin"] = "axis_estimate"
        self.assertTrue(validate(doc))
        fig["observations"][0]["origin"] = "printed_label"
        fig["description"]["use"] = "answer"
        self.assertTrue(validate(doc))
