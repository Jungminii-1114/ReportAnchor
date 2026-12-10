"""Exercise local body OCR in table-figure uploads without Tesseract or models."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pymupdf

from rag.ingest.table_figure import engine
from rag.web.workspace import Workspace
from scripts import ingest_uploaded_pdf
from scripts.run_rag_demo import Demo


SCAN_TEXT = "Scanned applications close on Friday."


class TableFigureScanOcrTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pdf = self.root / "report.pdf"
        self.tessdata = self.root / "configured tessdata"
        self.tessdata.mkdir()
        (self.tessdata / "eng.traineddata").touch()
        self.recognized_text = SCAN_TEXT
        self.get_tessdata = self.enterContext(patch.object(pymupdf, "get_tessdata", return_value=str(self.tessdata)))
        self.read_ocr = self.enterContext(patch.object(pymupdf.Page, "get_textpage_ocr", autospec=True,
                                                      side_effect=self.read_scan))
        self.enterContext(patch.object(engine, "run_docling", return_value=({}, {})))
        self.enterContext(patch.object(engine, "make_vlm_client_from_env", return_value=None))

    def make_scan_pdf(self, *, add_native_page=False, scan_pages=1, add_trailing_native_page=False):
        with pymupdf.open() as original, pymupdf.open() as pdf:
            page = original.new_page()
            page.insert_text((72, 100), SCAN_TEXT)
            image = page.get_pixmap().tobytes("png")
            if add_native_page:
                pdf.new_page().insert_text((72, 100), "Native report introduction.")
            for _ in range(scan_pages):
                scan = pdf.new_page()
                scan.insert_image(scan.rect, stream=image)
                self.assertFalse(scan.get_text().strip())
            if add_trailing_native_page:
                pdf.new_page().insert_text((72, 100), "Native report conclusion.")
            pdf.save(self.pdf)

    def read_scan(self, page, *, flags, **kwargs):
        if self.recognized_text:
            page.insert_text((72, 100), self.recognized_text, render_mode=3)
        return page.get_textpage(flags=flags)

    def test_mixed_pdf_extracts_scanned_body_with_local_ocr(self):
        self.make_scan_pdf(add_native_page=True)
        output = self.root / "result"
        report = engine.ingest_table_figure(self.pdf, output, ocr_language="eng", ocr_tessdata=str(self.tessdata))

        self.assertEqual(report["extractor"], "table-figure-v1")
        self.assertEqual(report["ocr_pages"], [2])
        self.assertEqual(report["no_native_text_pages"], [2])
        self.read_ocr.assert_called_once()
        native, scanned = [json.loads(line) for line in (output / report["blocks"]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(native["extraction_method"], "native_text")
        self.assertEqual((scanned["kind"], scanned["extraction_method"], scanned["pdf_page"]), ("text", "ocr", 2))
        self.assertIn(SCAN_TEXT, scanned["text"])

    def test_all_scan_without_tables_uploads_and_is_searchable(self):
        self.make_scan_pdf()
        workspace = Workspace(self.root / "workspace", Demo, pdf_python=sys.executable, extractor="table-figure",
                              ocr_language="eng", ocr_tessdata=str(self.tessdata))
        self.addCleanup(workspace.close)
        run_subprocess = subprocess.run

        def run_ingest_cli(command, **kwargs):
            if Path(command[1]).name != "ingest_uploaded_pdf.py":
                return run_subprocess(command, **kwargs)
            stdout = StringIO()
            # Run the CLI in-process so it uses the mocked OCR and Docling.
            with patch.object(sys, "argv", command[1:]), redirect_stdout(stdout):
                code = ingest_uploaded_pdf.main()
            return subprocess.CompletedProcess(command, code, stdout.getvalue().encode("utf-8"))

        content = self.pdf.read_bytes()
        key = workspace._new_job("upload")
        with patch("rag.web.workspace.subprocess.run", side_effect=run_ingest_cli) as run:
            workspace._upload_worker(key, self.pdf.name, content, hashlib.sha256(content).hexdigest())

        command, = [call.args[0] for call in run.call_args_list if Path(call.args[0][1]).name == "ingest_uploaded_pdf.py"]
        self.assertEqual(command[command.index("--ocr-language") + 1], "eng")
        self.assertEqual(command[command.index("--ocr-tessdata") + 1], str(self.tessdata))
        self.get_tessdata.assert_called_once_with(str(self.tessdata))
        self.assertEqual(self.read_ocr.call_args.kwargs["language"], "eng")
        self.assertEqual(self.read_ocr.call_args.kwargs["tessdata"], str(self.tessdata))
        job = workspace.job(key)
        self.assertEqual(job["status"], "completed", job.get("error"))
        document = job["result"]
        self.assertEqual(document["table_count"], 0)
        self.assertEqual(document["ocr_pages"], [1])
        source, = workspace.search("applications Friday", 3, [document["id"]])["sources"]
        self.assertIn(SCAN_TEXT, source["text"])

    def test_all_scan_without_readable_ocr_fails_with_existing_error(self):
        self.make_scan_pdf()
        self.recognized_text = ""
        settings = dict(ocr_language="eng", ocr_tessdata=str(self.tessdata))
        with self.assertRaisesRegex(ValueError, "로컬 OCR로 읽을 수 있는 텍스트를 찾지 못했습니다"):
            engine.ingest_table_figure(self.pdf, self.root / "no-text", **settings)

        self.read_ocr.side_effect = RuntimeError("OCR unavailable")
        with self.assertRaisesRegex(ValueError, "로컬 OCR을 실행하지 못했습니다. Tesseract 언어 데이터"):
            engine.ingest_table_figure(self.pdf, self.root / "unavailable", **settings)

    def test_ocr_deadline_keeps_completed_ocr_and_later_native_text(self):
        self.make_scan_pdf(scan_pages=2, add_trailing_native_page=True)
        output = self.root / "result"
        deadline = 101.0
        now = 100.0
        clock = SimpleNamespace(monotonic=lambda: now)

        def finish_ocr_at_deadline(page, **kwargs):
            nonlocal now
            now = deadline
            return self.read_scan(page, **kwargs)

        self.read_ocr.side_effect = finish_ocr_at_deadline
        with patch("pdf_extract.monotonic", clock.monotonic), patch.object(engine, "time", clock):
            report = engine.ingest_table_figure(self.pdf, output, ocr_language="eng", ocr_tessdata=str(self.tessdata),
                                                deadline=deadline)

        self.read_ocr.assert_called_once()
        self.assertEqual(report["ocr_pages"], [1])
        self.assertEqual(report["ocr_unavailable_pages"], [2])
        self.assertIn(engine.TIMEOUT_NOTICE, report["extraction_notice"])
        self.assertIn("시간이 부족해 스캔한 페이지 1개의 글자를 읽지 못했습니다.", report["extraction_notice"])
        blocks_path = output / report["blocks"]
        pages = [json.loads(line) for line in blocks_path.with_name("pages.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(pages[1]["metadata"]["extraction_status"], "ocr_unavailable")
        chunks = [json.loads(line) for line in (output / report["chunks"]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual([chunk["text"].strip() for chunk in chunks], [SCAN_TEXT, "Native report conclusion."])

    def test_ocr_deadline_after_tessdata_setup_still_skips_ocr(self):
        self.make_scan_pdf(add_native_page=True)
        output = self.root / "result"
        deadline = 101.0
        now = 100.0
        clock = SimpleNamespace(monotonic=lambda: now)

        def finish_setup_at_deadline(_):
            nonlocal now
            now = deadline
            return str(self.tessdata)

        self.get_tessdata.side_effect = finish_setup_at_deadline
        with patch("pdf_extract.monotonic", clock.monotonic), patch.object(engine, "time", clock):
            report = engine.ingest_table_figure(self.pdf, output, ocr_language="eng", ocr_tessdata=str(self.tessdata),
                                                deadline=deadline)

        self.get_tessdata.assert_called_once_with(str(self.tessdata))
        self.read_ocr.assert_not_called()
        self.assertEqual(report["ocr_unavailable_pages"], [2])
        self.assertEqual(report["chunk_count"], 1)

    def test_expired_ocr_deadline_preserves_error_for_empty_scan(self):
        self.make_scan_pdf()
        clock = SimpleNamespace(monotonic=lambda: 101.0)
        with patch("pdf_extract.monotonic", clock.monotonic), patch.object(engine, "time", clock):
            with self.assertRaisesRegex(ValueError, "로컬 OCR을 실행하지 못했습니다. Tesseract 언어 데이터"):
                engine.ingest_table_figure(self.pdf, self.root / "expired", ocr_language="eng", deadline=101.0)

        self.get_tessdata.assert_not_called()
        self.read_ocr.assert_not_called()
