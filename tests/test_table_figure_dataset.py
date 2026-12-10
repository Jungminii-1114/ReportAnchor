"""Table-figure-v1 projection tests with prepared native JSONL and synthetic cells."""
from __future__ import annotations

from copy import deepcopy
import tempfile
from pathlib import Path
import unittest

import pymupdf

from rag.ingest.table_figure.dataset import build_table_figure_dataset
from rag.ingest.table_figure.table_build import empty_document, empty_table, make_cell
from rag.nodes.get_source_context import anchored_table_cells, anchored_table_unit, load_block_lookup, reconstruct_chunk_text
from rag.retrieval.bm25 import load_chunks
from rag_data import DataValidationError
from scripts.ingest_uploaded_pdf import ingest


class TableFigureDatasetTests(unittest.TestCase):
    def setUp(self):
        scratch = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(scratch)
        pdf = self.root / "source.pdf"
        with pymupdf.open() as document:
            page = document.new_page(width=300, height=500)
            page.insert_text((25, 35), "Native text remains available.")
            page.set_rotation(90)
            self.matrix = page.derotation_matrix
            self.rotation = page.rotation_matrix
            document.save(pdf)
        native_dir = self.root / "native"
        native = ingest(pdf, native_dir)
        self.native_extracted = (native_dir / native["blocks"]).parent
        self.native_rag = (native_dir / native["chunks"]).parent
        self.output = self.root / "table_figure_dataset"
        self.doc = empty_document(native["doc_id"], native["version"], [1])
        self.table = self.make_table()
        self.doc["tables"].append(self.table)

    def display(self, bbox):
        return list(pymupdf.Rect(bbox) * self.rotation)

    def make_table(self):
        tid = "p0001_t01"
        table = empty_table(tid, 1, self.display([25, 100, 250, 250]), "pdf_text")
        row_header = make_cell(tid, 1, 0, " Budget\n\tline ", bbox=self.display([29, 160, 70, 171]),
                               row_span=2, is_header=True, word_ids=["w3"])
        column_header = make_cell(tid, 0, 1, "２０２５", bbox=self.display([90, 120, 120, 131]),
                                  is_header=True, word_ids=["w1"])
        blank_header = make_cell(tid, 0, 0, " ", is_header=True)
        value = make_cell(tid, 1, 1, "x" * 1000, bbox=self.display([90, 160, 120, 171]),
                          row_span=2, word_ids=["w2"])
        value["header_cell_ids"] = {"row": [row_header["cell_id"]],
                                    "col": [blank_header["cell_id"], column_header["cell_id"]]}
        table.update(num_rows=3, num_cols=2, cells=[value, row_header, column_header, blank_header],
                     unit={"text": "(단위: 백만원)", "bbox": self.display([170, 85, 220, 96])},
                     title={"text": "Annual budget", "bbox": self.display([25, 55, 120, 70])})
        return table

    def build(self):
        return build_table_figure_dataset(self.native_extracted, self.native_rag, self.doc, {1: self.matrix}, self.output)

    def test_whole_row_windows_and_rotated_anchors(self):
        summary = self.build()
        blocks = load_block_lookup(self.output / summary["blocks"])
        chunks = load_chunks(self.output / summary["chunks"])
        native_blocks = load_block_lookup(self.native_extracted / "blocks.jsonl")
        native_chunks = load_chunks(self.native_rag / "chunks.jsonl")
        self.assertEqual(list(blocks.values())[:len(native_blocks)], list(native_blocks.values()))
        self.assertEqual(chunks[:len(native_chunks)], native_chunks)
        self.assertEqual((summary["table_count"], summary["figure_count"], summary["review_chunks"]), (1, 0, 0))

        table_id = f"{summary['doc_id']}:p0001:tf_p0001_t01"
        table = blocks[table_id]
        expected_lines = ["|  | ２０２５ |", "| Budget line | " + "x" * 1000 + " |", "|  |"]
        self.assertEqual(table["text"], "\n".join(expected_lines))
        self.assertEqual(table["source_locator"]["bbox"], [25, 100, 250, 250])
        self.assertEqual(table["block_index"], max(block["block_index"] for block in native_blocks.values()) + 1)
        self.assertEqual(blocks[table_id + "_title"]["text"], "Annual budget")
        self.assertEqual(blocks[table_id + "_unit"]["text"], "(단위: 백만원)")
        self.assertEqual(blocks[table_id + "_unit"]["source_locator"]["bbox"], [170, 85, 220, 96])

        table_chunks = chunks[len(native_chunks):]
        self.assertEqual([chunk["text"] for chunk in table_chunks], expected_lines)
        for number, chunk in enumerate(table_chunks, 1):
            self.assertEqual(chunk["chunk_id"], f"{table_id}:tfchunk_{number:03d}")
            self.assertEqual(chunk["text"], reconstruct_chunk_text(chunk, blocks))
            self.assertEqual(anchored_table_unit(chunk, blocks).text, "(단위: 백만원)")
            self.assertEqual(chunk["table_context"]["unit"], "백만원")
        value_chunk = table_chunks[1]
        self.assertGreater(value_chunk["char_count"], 1000)
        self.assertEqual(value_chunk["search_text"].splitlines()[:2], ["Annual budget", "(단위: 백만원)"])
        self.assertIn("Budget line | 2025: ", value_chunk["search_text"])
        fact, = value_chunk["table_context"]["cells"]
        self.assertEqual(fact["source_cell"]["bbox_pdf_pt"], [90, 160, 120, 171])
        self.assertEqual(fact["source_cell"]["word_ids"], ["w2"])
        anchored, = anchored_table_cells(value_chunk, blocks)
        self.assertEqual(anchored["row_headers"][0].text, "Budget line")
        self.assertEqual(anchored["column_headers"][0].text, "２０２５")
        self.assertLess(anchored["column_headers"][0].start_char, value_chunk["source_spans"][0]["start_char"])

    def test_empty_printed_unit_has_a_block_but_no_unit_value(self):
        self.table["unit"]["text"] = "(단위: )"
        summary = self.build()
        blocks = load_block_lookup(self.output / summary["blocks"])
        chunks = load_chunks(self.output / summary["chunks"])
        unit, = [block for block in blocks.values() if block["kind"] == "table_unit"]
        self.assertEqual(unit["text"], "(단위: )")
        for chunk in chunks:
            self.assertIsNone(anchored_table_unit(chunk, blocks))

    def test_duplicate_ids_and_bad_geometry_fail_before_publication(self):
        self.doc["tables"].append(deepcopy(self.table))
        with self.assertRaisesRegex(DataValidationError, "block_id"):
            self.build()
        self.doc["tables"].pop()
        self.table["bbox"] = [10, 15, 10, 20]
        with self.assertRaises(DataValidationError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_native_coverage_is_validated_before_appending(self):
        (self.native_rag / "chunks.jsonl").write_text("", encoding="utf-8")
        with self.assertRaises(DataValidationError):
            self.build()
        self.assertFalse(self.output.exists())
