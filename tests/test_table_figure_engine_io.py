import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, local
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from rag.ingest.table_figure import extract_docling, vlm_client
from rag.ingest.table_figure.vlm_client import (
    CallStats,
    DiskCache,
    DryRunSkipped,
    LiveCallBlocked,
    OllamaCloudVlmClient,
    VlmRequest,
    VlmResponseError,
)


class FakeConverter:
    """Minimal Docling export with a bottom-left box, a caption and both header flags."""

    def __init__(self):
        self.calls = []

    def convert(self, path, *, page_range):
        self.calls.append((path, page_range))
        pages = {
            str(page): {"page_no": page, "size": {"width": 100, "height": 200}}
            for page in range(page_range[0], page_range[1] + 1)
        }
        raw = {"pages": pages}
        if "1" in pages:
            bbox = {"l": 10, "t": 170, "r": 40, "b": 150, "coord_origin": "BOTTOMLEFT"}
            provenance = [{"page_no": 1, "bbox": bbox}]
            caption = [{"$ref": "#/texts/0"}]
            raw["texts"] = [{"self_ref": "#/texts/0", "text": "Caption", "prov": provenance}]
            raw["tables"] = [{
                "self_ref": "#/tables/0", "captions": caption, "prov": provenance,
                "data": {
                    "num_rows": 1, "num_cols": 2, "table_cells": [{
                        "text": "2025", "start_row_offset_idx": 0, "end_row_offset_idx": 1,
                        "start_col_offset_idx": 0, "end_col_offset_idx": 2,
                        "bbox": bbox, "column_header": True, "row_header": False,
                    }],
                },
            }]
            raw["pictures"] = [{
                "self_ref": "#/pictures/0", "captions": caption, "prov": provenance,
                "annotations": [{"predicted_classes": [
                    {"class_name": "photo", "confidence": 0.1},
                    {"class_name": "bar_chart", "confidence": 0.8},
                ]}],
            }]
        return SimpleNamespace(document=SimpleNamespace(export_to_dict=lambda: raw))


class TableFigureDoclingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.pdf = self.folder / "input.pdf"
        self.pdf.write_bytes(b"fixture for the fake converter")

    def test_no_cache_needs_no_disk_hash_and_normalizes_page_regions(self):
        converter = FakeConverter()
        with patch.object(extract_docling, "_converter", return_value=converter) as factory, patch.object(
            extract_docling, "sha256_file", side_effect=AssertionError("cache disabled"),
        ):
            pages, info = extract_docling.run_docling(self.pdf, [5, 2, 1, 2])
        self.assertEqual(list(pages), [1, 2, 5])
        self.assertEqual(converter.calls, [(str(self.pdf), (1, 2)), (str(self.pdf), (5, 5))])
        factory.assert_called_once_with(extract_docling.DoclingSettings())
        self.assertFalse(info["settings"]["do_ocr"])
        self.assertTrue(info["settings"]["do_picture_classification"])
        self.assertEqual(info["settings"]["table_former_mode"], "accurate")
        self.assertEqual(info["cached_pages"], [])
        self.assertEqual(info["computed_pages"], [1, 2, 5])
        self.assertEqual(list(self.folder.iterdir()), [self.pdf])

        table, = pages[1]["tables"]
        self.assertEqual(table["bbox"], [10, 30, 40, 50])
        self.assertEqual(table["caption_text"], "Caption")
        self.assertEqual(table["cells"], [{
            "text": "2025", "row": 0, "col": 0, "row_span": 1, "col_span": 2,
            "bbox": [10, 30, 40, 50], "column_header": True, "row_header": False,
        }])
        picture, = pages[1]["pictures"]
        self.assertEqual((picture["label"], picture["confidence"], picture["caption_text"]), ("bar_chart", 0.8, "Caption"))

    def test_unavailable_docling_raises_on_conversion(self):
        with patch.object(extract_docling, "docling_available", return_value=False):
            with self.assertRaisesRegex(extract_docling.DoclingUnavailable, "Docling"):
                extract_docling.run_docling(self.pdf, [1])

    def test_page_cache_hits_and_repairs_corrupt_pages(self):
        cache = self.folder / "cache"
        converter = FakeConverter()
        with patch.object(extract_docling, "_converter", return_value=converter):
            originals, _ = extract_docling.run_docling(self.pdf, [1, 2], cache_dir=cache)
        broken, = cache.rglob("p0002.json")
        for bad_bytes in (b"{", b"\xff", b"null"):
            with self.subTest(bad_bytes=bad_bytes):
                broken.write_bytes(bad_bytes)
                before = len(converter.calls)
                with patch.object(extract_docling, "_converter", return_value=converter):
                    pages, info = extract_docling.run_docling(self.pdf, [1, 2], cache_dir=cache)
                self.assertEqual(converter.calls[before:], [(str(self.pdf), (2, 2))])
                self.assertEqual(info["cached_pages"], [1])
                self.assertEqual(info["computed_pages"], [2])
                self.assertEqual(pages, originals)
                self.assertEqual(json.loads(broken.read_text(encoding="utf-8")), originals[2])
                self.assertEqual(list(cache.rglob("*.tmp")), [])

        with patch.object(extract_docling, "_converter", side_effect=AssertionError("all cache hits")):
            pages, info = extract_docling.run_docling(self.pdf, [1, 2], cache_dir=cache)
        self.assertEqual(pages, originals)
        self.assertEqual(info["cached_pages"], [1, 2])

    def test_overlapping_docling_calls_convert_shared_pages_once(self):
        cache = self.folder / "cache"
        converter = FakeConverter()
        start = Barrier(2)

        def run(pages):
            start.wait(timeout=5)
            return extract_docling.run_docling(self.pdf, pages, cache_dir=cache)

        with patch.object(extract_docling, "_converter", return_value=converter):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(run, [1, 2])
                second = pool.submit(run, [2, 3])
                self.assertEqual(first.result(timeout=10)[0].keys(), {1, 2})
                self.assertEqual(second.result(timeout=10)[0].keys(), {2, 3})
        converted = [page for _, (first, last) in converter.calls for page in range(first, last + 1)]
        self.assertCountEqual(converted, [1, 2, 3])


class TableFigureVlmTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.request = VlmRequest(task="image_table", prompt="Read this table", images=[b"image"],
                                  required_keys=("html",))
        self.auth = Mock()
        self.fake_token = "synthetic-test-token"
        self.auth.get.return_value = self.fake_token
        self.enterContext(patch.object(vlm_client, "os", SimpleNamespace(environ=self.auth)))

    def test_misses_blocked_and_dry_run_do_not_read_key_or_send(self):
        transport = Mock()
        log = self.folder / "requests.jsonl"
        with self.assertRaises(LiveCallBlocked):
            OllamaCloudVlmClient(transport=transport).complete(self.request)
        with self.assertRaises(DryRunSkipped):
            OllamaCloudVlmClient(transport=transport, dry_run=True, allow_live=True, dry_run_log=log).complete(self.request)
        self.auth.get.assert_not_called()
        transport.assert_not_called()
        entry = json.loads(log.read_text(encoding="utf-8"))
        self.assertEqual(entry["task"], "image_table")
        self.assertNotIn(self.fake_token, json.dumps(entry))

    def test_think_false_retry_after_redaction_and_keyless_cache_hit(self):
        cache = DiskCache(self.folder / "responses")
        sleeper = Mock()

        def transport(url, body, _headers, timeout):
            self.assertEqual(url, "https://ollama.com/api/chat")
            self.assertEqual(timeout, 180.0)
            payload = json.loads(body)
            self.assertIs(payload["think"], False)
            self.assertIs(payload["stream"], False)
            self.assertEqual(payload["format"], "json")
            self.assertEqual(payload["options"], {"num_predict": 16384, "temperature": 0})
            self.assertEqual(payload["messages"][0]["images"], ["aW1hZ2U="])
            if not sleeper.called:
                raise HTTPError(url, 429, "retry", {"Retry-After": "12"}, None)
            return json.dumps({"message": {"content": json.dumps({"html": self.fake_token})}}).encode()

        stats = CallStats()
        client = OllamaCloudVlmClient(cache=cache, allow_live=True, api_key_env="TEST_CLOUD_KEY",
                                      transport=transport, sleep=sleeper, stats=stats)
        result = client.complete(self.request)
        sleeper.assert_called_once_with(12)
        self.auth.get.assert_called_once_with("TEST_CLOUD_KEY", "")
        self.assertEqual((result.source, result.data), ("live", {"html": "[redacted]"}))
        cached_file, = cache.root.rglob("*.json")
        self.assertNotIn(self.fake_token, cached_file.read_text(encoding="utf-8"))

        self.auth.reset_mock()
        no_transport = Mock()
        cache_only = OllamaCloudVlmClient(cache=cache, stats=stats, transport=no_transport)
        from_cache = cache_only.complete(self.request)
        self.assertEqual((from_cache.source, from_cache.request_key, from_cache.data),
                         ("cache", result.request_key, result.data))
        self.auth.get.assert_not_called()
        no_transport.assert_not_called()
        self.assertEqual((stats.as_dict()["live"], stats.as_dict()["cache"]), (1, 1))
        no_think_override = OllamaCloudVlmClient(cache=cache, transport=no_transport, think=None)
        with self.assertRaises(LiveCallBlocked):
            no_think_override.complete(self.request)
        self.auth.get.assert_not_called()

    def test_invalid_required_values_are_quarantined_without_credentials(self):
        cache = DiskCache(self.folder / "responses")
        invalid = json.dumps({"html": None, "message": self.fake_token})
        envelope = {"message": {"content": invalid}, "done_reason": f"failed {self.fake_token}"}
        client = OllamaCloudVlmClient(
            cache=cache, allow_live=True, transport=lambda *_: json.dumps(envelope).encode(),
        )
        with self.assertRaises(VlmResponseError) as caught:
            client.complete(self.request)
        self.assertNotIn(self.fake_token, str(caught.exception))
        invalid_records = list(cache.root.rglob("*.json"))
        self.assertEqual(len(invalid_records), 1)
        self.assertTrue(invalid_records[0].stem.endswith("_invalid"))
        self.assertNotIn(self.fake_token, invalid_records[0].read_text(encoding="utf-8"))
        with self.assertRaises(LiveCallBlocked):
            OllamaCloudVlmClient(cache=cache).complete(self.request)

    def test_disk_cache_can_be_disabled(self):
        cache = DiskCache(None)
        cache.put("key", {"data": {"html": "<table/>"}})
        self.assertIsNone(cache.get("key"))
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_concurrent_identical_cache_misses_coalesce(self):
        cache = DiskCache(self.folder / "responses")
        first_reads = Barrier(2)
        reads = local()
        get = cache.get

        def synchronized_get(key):
            value = get(key)
            if not getattr(reads, "started", False):
                reads.started = True
                first_reads.wait(timeout=5)
            return value

        transport = Mock(return_value=b'{"message":{"content":"{\\"html\\":\\"<table/>\\"}"}}')
        client = OllamaCloudVlmClient(cache=cache, allow_live=True, transport=transport)
        with patch.object(cache, "get", side_effect=synchronized_get):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(client.complete, self.request) for _ in range(2)]
                results = [future.result(timeout=10) for future in futures]
        transport.assert_called_once()
        self.auth.get.assert_called_once_with("OLLAMA_API_KEY", "")
        self.assertCountEqual([result.source for result in results], ["live", "cache"])
        self.assertEqual(results[0].request_key, results[1].request_key)
        self.assertEqual(list(cache.root.rglob("*.tmp")), [])

    def test_distinct_request_keys_can_send_concurrently(self):
        sending = Barrier(2)

        def transport(*_):
            sending.wait(timeout=5)
            return b'{"message":{"content":"{}"}}'

        client = OllamaCloudVlmClient(allow_live=True, transport=transport)
        requests = [VlmRequest(task="image_table", prompt=prompt) for prompt in ("First", "Second")]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(client.complete, request) for request in requests]
            results = [future.result(timeout=10) for future in futures]
        self.assertNotEqual(results[0].request_key, results[1].request_key)
