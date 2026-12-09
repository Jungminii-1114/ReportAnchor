"""Exercise table-figure uploads and search without starting Docling or a model."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from rag.contracts import RetrievalRequest
from rag.nodes.retrieve_evidence import retrieve_evidence
from rag.retrieval.bm25 import answer_chunks
from rag.web.workspace import Workspace
from scripts.run_rag_demo import Demo


DOC_ID = "doc_workspace_figure"
TABLE_BLOCK = f"{DOC_ID}:p0001:tf_p0001_t01"
TABLE_CHUNK = f"{TABLE_BLOCK}:tfchunk_001"
FIGURE_BLOCK = f"{DOC_ID}:p0001:tf_p0001_f01"
FIGURE_CHUNK = f"{FIGURE_BLOCK}:tffigure"
TABLE_BBOX = [40, 90, 260, 150]


def write_dataset(output, version):
    dataset = output / "table_figure_dataset"
    dataset.mkdir()
    blocks, chunks = [], []

    def add(block_id, chunk_id, kind, text, search_text, bbox, **metadata):
        identity = dict(doc_id=DOC_ID, version_sha256=version, verification_status="unverified")
        locator = dict(type="pdf_page_bbox", pdf_page=1, bbox=bbox, units="pt",
                       coordinate_space="pymupdf_unrotated_page")
        span = dict(block_id=block_id, pdf_page=1, start_char=0, end_char=len(text), source_locator=locator)
        blocks.append(dict(identity, block_id=block_id, block_index=len(blocks) + 1, kind=kind, pdf_page=1,
                           text=text, source_locator=locator, **metadata))
        chunks.append(dict(identity, schema_version="rag-chunk/1", chunk_id=chunk_id, document_title="Report",
                           title_verified_by_human=False, source_url=None, pdf_pages=[1], source_block_ids=[block_id],
                           source_spans=[span], text=text, char_count=len(text), search_text=search_text, **metadata))
        return chunks[-1]

    add(f"{DOC_ID}:p0001:b0001", "native", "text", "Original report body.", "Original report body.",
        [30, 32, 154, 55], extraction_method="native_text")
    table_text = "| Item | Budget |\n| Aurora | 4532 |"
    table = add(TABLE_BLOCK, TABLE_CHUNK, "table", table_text, "Aurora | Budget: 4532", TABLE_BBOX,
                layer="table_figure", review_required=False)

    def cell_ref(text, cell_id):
        start = table_text.index(text)
        return dict(source_span=dict(table["source_spans"][0], start_char=start, end_char=start + len(text)),
                    cell_id=cell_id, bbox_pdf_pt=None, word_ids=[])

    table.update(extractor="table-figure-v1", chunker_version="table-figure-v1/1",
                 source_span_layout="contiguous_original_window", table_id=TABLE_BLOCK,
                 table_context=dict(table_id=TABLE_BLOCK, pdf_page=1, source_path="pdf_text", review_status="ok",
                                    review_reasons=[], verification_status="unverified", cells=[
                     dict(cell_id="r2c2", value="4532", row_header_path=["Aurora"], column_header_path=["Budget"],
                          source_cell=cell_ref("4532", "r2c2"), row_header_sources=[cell_ref("Aurora", "r2c1")],
                          column_header_sources=[cell_ref("Budget", "r1c2")])
                 ]))
    blocks[-1].update(extraction_method="table_figure:pdf_text", review_reasons=[])

    figure = add(FIGURE_BLOCK, FIGURE_CHUNK, "figure", "[그림 메타데이터]", "Zircon chart peak 99881",
                 [45, 180, 270, 270], layer="table_figure", review_required=True, search_only=True)
    figure.update(extractor="table-figure-v1", chunker_version="table-figure-v1/1",
                  source_span_layout="contiguous_original_window", figure_context=dict(
                      figure_id="p0001_f01", kind="chart", caption=None, observations=[],
                      description=dict(text="Zircon chart peak 99881", use="search_only"),
                      review=dict(status="review_required", reasons=[])))
    blocks[-1]["extraction_method"] = "table_figure:image_model"

    for name, rows in (("blocks", blocks), ("chunks", chunks)):
        (dataset / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    return dict(chunks="table_figure_dataset/chunks.jsonl", blocks="table_figure_dataset/blocks.jsonl",
                doc_id=DOC_ID, version=version, page_count=1, no_native_text_pages=[],
                block_count=len(blocks), chunk_count=len(chunks), review_chunks=1,
                extractor="table-figure-v1", table_count=1, figure_count=1, vlm="cloud")


class TableFigureWorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Workspace(Path(temporary.name), Demo, pdf_python=sys.executable, extractor="table-figure",
                                   vlm_args=["--run-ocr"], vlm_fallback=True, ingest_timeout=900)
        self.addCleanup(self.workspace.close)
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=320, height=320)
            page.insert_text((30, 45), "Original report body.")
            page.draw_rect(TABLE_BBOX)
            self.pdf = pdf.tobytes()
        digest = hashlib.sha256(self.pdf).hexdigest()
        self.command = None
        run = subprocess.run

        def ingest(command, **kwargs):
            if not command[1].endswith("ingest_uploaded_pdf.py"):
                return run(command, **kwargs)
            self.command = (command, kwargs)
            output = Path(command[command.index("--out") + 1])
            data = write_dataset(output, digest)
            return subprocess.CompletedProcess(command, 0, json.dumps(dict(status="success", data=data)).encode())

        key = self.workspace._new_job("upload")
        with patch("rag.web.workspace.subprocess.run", side_effect=ingest):
            self.workspace._upload_worker(key, "report.pdf", self.pdf, digest)
        job = self.workspace.job(key)
        self.assertEqual(job["status"], "completed", job.get("error"))
        self.record = job["result"]
        self.doc_key = self.record["id"]

    def test_upload_worker_selects_table_figure_and_persists_report(self):
        command, kwargs = self.command
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(command[command.index("--extractor") + 1], "table-figure")
        self.assertEqual(command[command.index("--vlm-timeout") + 1], "900")
        self.assertEqual(kwargs["timeout"], 960)
        self.assertNotIn("env", kwargs)
        self.assertNotIn("--vlm-fallback", command)
        self.assertFalse(any(arg.startswith("--vlm-arg") for arg in command))
        expected = dict(extractor="table-figure-v1", table_count=1, figure_count=1, vlm="cloud")
        catalog = json.loads((self.workspace.directory / "catalog.json").read_text(encoding="utf-8"))
        for row in (self.record, catalog[0]):
            self.assertEqual({field: row[field] for field in expected}, expected)

    def test_primary_finds_clean_table_and_only_explicit_search_finds_figure(self):
        ids = [self.doc_key]
        _, primary, _, _, scope = self.workspace._inputs(ids, "primary")
        hits = retrieve_evidence(RetrievalRequest("table", "Aurora", scope, "table-figure-test"), primary)
        self.assertEqual([hit.chunk_id for hit in hits.data.candidates], [TABLE_CHUNK])
        _, review, _, _, _ = self.workspace._inputs(ids, "review")
        self.assertNotIn(FIGURE_CHUNK, {chunk["chunk_id"] for chunk in review.chunks})
        explicit = self.workspace.search("Zircon", 3, ids)
        figure, = explicit["sources"]
        self.assertEqual(figure["chunk_id"], FIGURE_CHUNK)
        self.assertTrue(figure["search_only"] and figure["review_required"])
        self.assertEqual(figure["verification_status"], "unverified")
        self.assertIn("검색 전용", figure["text"])
        self.assertIn("Zircon chart peak 99881", figure["context_text"])
        self.assertEqual(figure["evidence_refs"], [])
        self.assertEqual(explicit["source_context"]["data"]["evidence_items"], [])
        self.assertEqual(self.workspace.sessions[explicit["request_ref"]]["context"].data.evidence_items, [])
        self.assertEqual(self.workspace.search("Zircon", 3, ids, include_search_only=False)["sources"], [])
        demo = self.workspace.demo(self.doc_key)
        self.assertEqual(answer_chunks([demo.lookup[FIGURE_CHUNK]]), [])
        search = demo.search("Zircon", 3)
        self.assertEqual([source["chunk_id"] for source in search["sources"]], [FIGURE_CHUNK])
        self.assertEqual(search["source_context"]["data"]["evidence_items"], [])

    def test_figure_anchor_blocks_approval_even_if_chunk_marker_is_missing(self):
        demo = self.workspace.demo(self.doc_key)
        figure = demo.lookup[FIGURE_CHUNK]
        del figure["search_only"]
        fingerprint = self.workspace._review_fingerprint(demo, figure)
        self.workspace.records[self.doc_key]["human_approvals"] = {FIGURE_CHUNK: dict(fingerprint=fingerprint)}
        self.assertEqual(self.workspace._review_approvals(self.doc_key, demo), {})
        self.assertEqual(self.workspace.review_queue(self.doc_key, status="all")["entries"], [])
        with self.assertRaisesRegex(ValueError, "검색 전용"):
            self.workspace.decide_review(self.doc_key, FIGURE_CHUNK, fingerprint, True)
        self.assertTrue(self.workspace.search("Zircon", 3, [self.doc_key])["sources"][0]["search_only"])

    def test_preview_renders_the_table_block_locator(self):
        source, = self.workspace.search("Aurora", 3, [self.doc_key])["sources"]
        self.assertEqual(source["source_spans"][0]["source_locator"]["bbox"], TABLE_BBOX)
        highlighted = self.workspace.preview(self.doc_key, 1, TABLE_CHUNK)
        plain = self.workspace.preview(self.doc_key, 1, TABLE_CHUNK, highlight=False)
        self.assertTrue(highlighted.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertNotEqual(plain, highlighted)

    def test_upload_worker_parses_last_json_line_after_native_stdout_noise(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ws = Workspace(Path(tmp_dir), Demo, pdf_python=sys.executable, extractor="table-figure", ingest_timeout=900)
            try:
                digest = hashlib.sha256(self.pdf).hexdigest()
                run = subprocess.run

                def noisy_ingest(command, **kwargs):
                    if not str(command[1]).endswith("ingest_uploaded_pdf.py"):
                        return run(command, **kwargs)
                    output = Path(command[command.index("--out") + 1])
                    data = write_dataset(output, digest)
                    noisy = (
                        "Skipping page separator extraction on page 9: dense vector geometry.\n"
                        + json.dumps(dict(status="success", data=data))
                        + "\n"
                    ).encode("utf-8")
                    return subprocess.CompletedProcess(command, 0, noisy)

                key = ws._new_job("upload")
                with patch("rag.web.workspace.subprocess.run", side_effect=noisy_ingest):
                    ws._upload_worker(key, "noisy.pdf", self.pdf, digest)
                job = ws.job(key)
                self.assertEqual(job["status"], "completed", job.get("error"))
                self.assertEqual(job["result"]["extractor"], "table-figure-v1")
            finally:
                ws.close()
