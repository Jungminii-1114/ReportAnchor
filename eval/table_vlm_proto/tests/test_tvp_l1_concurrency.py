"""Layer 1 concurrency, VLM cache coordination, and prompt revision checks."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Barrier, Lock, local
from types import SimpleNamespace

import pymupdf
import pytest

from eval.table_vlm_proto import extract_docling, kdtc, runner
from eval.table_vlm_proto.common import canonical_json, sha256_bytes
from eval.table_vlm_proto.figures import VlmFigureAnalyzer
from eval.table_vlm_proto.vlm_client import DiskCache, MockVlmClient, OllamaCloudVlmClient, VlmRequest


@pytest.fixture
def fake_converter(monkeypatch):
    active = Lock()
    conversions = []

    def convert(path, *, page_range):
        assert active.acquire(blocking=False), "Docling conversions overlapped"
        try:
            time.sleep(0.01)
            conversions.append((Path(path), page_range))
            first, last = page_range
            export = {
                "pages": {p: {"size": {"width": 100, "height": 100}} for p in range(first, last + 1)},
                "pictures": [{"prov": [{"page_no": p, "bbox": {"l": 8, "t": 8, "r": 92, "b": 92,
                                                                  "coord_origin": "TOPLEFT"}}]}
                             for p in range(first, last + 1)],
            }
            return SimpleNamespace(document=SimpleNamespace(export_to_dict=lambda: export))
        finally:
            active.release()

    def converter(_settings):
        assert extract_docling._DOCLING_LOCK.locked()
        return SimpleNamespace(convert=convert)

    monkeypatch.setattr(extract_docling, "docling_version", lambda: "test-version")
    monkeypatch.setattr(extract_docling, "_converter", converter)
    return conversions


def _write_pdf(path, pages):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as pdf:
        for number in range(1, pages + 1):
            page = pdf.new_page(width=100, height=100)
            page.insert_text((12, 26), f"{path.stem}-{number}")
        pdf.save(path)


def test_layer1_parallel_checkpoints_match_serial_results(tmp_path, monkeypatch, fake_converter):
    monkeypatch.setattr(runner, "chunks", partial(runner.chunks, n=1))
    # Use the same recorded timings when comparing aggregation byte for byte.
    monkeypatch.setattr(runner, "time", SimpleNamespace(time=lambda: 0.0))
    docs = [{"id": "report-a", "path": tmp_path / "report-a.pdf", "pages": [2, 1], "url": "https://example.com/a"},
            {"id": "report-b", "path": tmp_path / "report-b.pdf", "pages": [1], "url": "https://example.com/b"}]
    for doc in docs:
        _write_pdf(doc["path"], max(doc["pages"]))
    kdoc = {"dir": tmp_path / "kdoc", "pdfs": ["kd-a.pdf", "kd-b.pdf", "kd-c.pdf"], "tests": []}
    for name in kdoc["pdfs"]:
        _write_pdf(kdoc["dir"] / "pdfs" / name, 1)
    synth = {"dir": tmp_path / "synth", "items": [
        {"id": name, "path": f"{name}.pdf", "kind": kind, "gold": {"page": page, "cells": []}}
        for name, kind, page in (("table", "table_pdf", 1), ("scan", "scan_pdf", 2), ("chart", "chart_pdf", 3))
    ]}
    for item in synth["items"]:
        _write_pdf(synth["dir"] / item["path"], item["gold"]["page"])

    expected = {
        "l1_doc/report-a/p0001-0001": ("report-a", 1),
        "l1_doc/report-a/p0002-0002": ("report-a", 2),
        "l1_doc/report-b/p0001-0001": ("report-b", 1),
        "l1_kdoc/kd-a": ("kd-a", 1),
        "l1_kdoc/kd-b": ("kd-b", 1),
        "l1_kdoc/kd-c": ("kd-c", 1),
        "l1_synth/table": ("table", 1),
        "l1_synth/scan": ("scan", 2),
        "l1_synth/chart": ("chart", 3),
    }
    run_docling = extract_docling.run_docling

    def run(concurrency):
        out = tmp_path / f"run-{concurrency}"
        out.mkdir()
        monkeypatch.setattr(extract_docling, "run_docling", partial(run_docling, cache_dir=out / "docling"))
        active = peak = 0
        lock = Lock()
        overlap = Barrier(concurrency, timeout=10) if concurrency > 1 else None

        def observe(_request):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if overlap is not None:
                    overlap.wait()
                return {"kind": "bar_chart"}
            finally:
                with lock:
                    active -= 1

        client = MockVlmClient({"figure_observations": observe})
        fingerprint_log = out / "fingerprints.jsonl"
        ck = runner.Checkpoints(out / "units", fingerprint_log=fingerprint_log, log=lambda _: None)
        ctx = {"ck": ck, "log": lambda _: None, "pmap": partial(runner.pmap, concurrency=concurrency),
               "local_path": lambda doc: doc["path"], "pages_for": lambda doc: doc["pages"],
               "kdoc": kdoc, "synth": synth, "docling_settings": extract_docling.DoclingSettings(),
               "no_repair": True, "client": client, "image_reader": None,
               "figure_analyzer": VlmFigureAnalyzer(client, describe=False), "model": "mock"}
        result = runner.layer1(ctx, docs, out)

        assert peak == concurrency
        assert client.stats.as_dict()["mock"] == len(expected)
        assert ck.stats == {"computed": len(expected), "reused": 0, "errors": 0}
        assert result["unit_errors"] == []
        assert len(list(ck.root.rglob("*.json"))) == len(expected)
        assert not list(out.rglob("*.tmp"))
        fingerprints = [json.loads(line) for line in fingerprint_log.read_text(encoding="utf-8").splitlines() if line]
        assert len(fingerprints) == len(expected)
        for key, (doc_id, page) in expected.items():
            rec = json.loads(ck.path(key).read_text(encoding="utf-8"))
            assert (rec["unit"], rec["doc_id"], rec["pages"], rec["status"]) == (key, doc_id, [page], "ok")
            assert [word["text"] for word in rec["words_by_page"][str(page)]] == [f"{doc_id}-{page}"]
            assert rec["figures"][0]["page"] == page
        assert {path.name for path in (out / "docs").iterdir()} == {
            f"{doc_id}_p{page:04d}.{suffix}"
            for key, (doc_id, page) in expected.items() if key.startswith("l1_doc/")
            for suffix in ("md", "evidence.jsonl", "v1.json")
        }
        return result

    serial = run(1)
    parallel = run(3)
    assert len(fake_converter) == 2 * len(expected)
    assert json.dumps(serial).encode() == json.dumps(parallel).encode()


def test_docling_serializes_conversions_and_reuses_overlapping_pages(tmp_path, fake_converter):
    pdf = tmp_path / "fake.pdf"
    pdf.write_bytes(b"fake PDF")
    cache_dir = tmp_path / "cache"
    ready = Barrier(3)

    def extract(requested):
        ready.wait(timeout=5)
        return extract_docling.run_docling(pdf, requested, cache_dir=cache_dir)

    requests = ([1, 2], [2, 3], [3, 4])
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(extract, requests))

    for requested, (pages, info) in zip(requests, results):
        assert sorted(pages) == requested
        assert sorted(info["cached_pages"] + info["computed_pages"]) == requested
        assert all(page["size"] == [100, 100] for page in pages.values())
    converted = [p for _, (first, last) in fake_converter for p in range(first, last + 1)]
    assert sorted(converted) == [1, 2, 3, 4]
    cache_files = sorted(cache_dir.rglob("*.json"))
    assert [path.name for path in cache_files] == [f"p{p:04d}.json" for p in range(1, 5)]
    assert all(json.loads(path.read_text(encoding="utf-8"))["size"] == [100, 100] for path in cache_files)
    assert not list(cache_dir.rglob("*.tmp"))


def test_layer1_preserves_other_units_when_a_checkpoint_raises(tmp_path):
    def checkpoint(key, compute, *, inputs):
        if key == "l1_kdoc/failed":
            raise OSError("checkpoint write failed")
        return {"status": "missing_pdf"}

    ctx = {"ck": checkpoint, "log": lambda _: None,
           "kdoc": {"dir": tmp_path, "pdfs": ["failed.pdf", "missing.pdf"], "tests": []}}
    result = runner.layer1(ctx, [], tmp_path)
    assert result["kdoc"]["coverage"] == {"planned": 2, "completed": 0, "failed": 1, "missing": 1}
    assert result["unit_errors"] == [
        {"unit": "l1_kdoc/failed", "status": "error", "error": "OSError: checkpoint write failed"},
        {"unit": "l1_kdoc/missing", "status": "missing_pdf", "error": None},
    ]


@pytest.fixture
def fake_cloud_client(tmp_path, monkeypatch):
    env = "TVP_CONCURRENCY_TEST_AUTH"
    monkeypatch.setenv(env, "mock-token")
    return partial(OllamaCloudVlmClient, cache=DiskCache(tmp_path / "vlm"), allow_live=True, api_key_env=env)


def test_identical_concurrent_cache_misses_send_once(fake_cloud_client, monkeypatch):
    first_miss = Barrier(3, timeout=10)
    reads = local()
    sends = []

    def transport(*_):
        sends.append(None)
        content = json.dumps({"answer": "A"})
        return json.dumps({"message": {"content": content}, "eval_count": 2}).encode()

    client = fake_cloud_client(transport=transport)
    cache_get = client.cache.get

    def synchronized_get(key):
        record = cache_get(key)
        if not getattr(reads, "started", False):
            reads.started = True
            assert record is None
            first_miss.wait()
        return record

    monkeypatch.setattr(client.cache, "get", synchronized_get)
    request = VlmRequest("chart_qa", "same image", required_keys=("answer",))
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(client.complete, [request] * 3))

    assert len(sends) == 1
    assert sorted(result.source for result in results) == ["cache", "cache", "live"]
    assert all(result.data == {"answer": "A"} for result in results)
    assert len({result.request_key for result in results}) == 1
    stats = client.stats.as_dict()
    assert (stats["live"], stats["cache"], stats["output_tokens"]) == (1, 2, 2)


def test_distinct_cache_keys_can_send_concurrently(fake_cloud_client):
    overlap = Barrier(3, timeout=10)

    def transport(*_):
        overlap.wait()
        return b'{"message": {"content": "{}"}}'

    client = fake_cloud_client(transport=transport)
    requests = [VlmRequest("chart_qa", f"image {i}") for i in range(3)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(client.complete, requests))

    assert all(result.source == "live" for result in results)
    assert len({result.request_key for result in results}) == 3


def test_new_plan_allows_concurrency_changes_but_rejects_new_prompt(tmp_path, monkeypatch, capsys):
    def make_plan(_args, selection, settings, layers):
        return {"version": runner.PLAN_VERSION, "started": "2026-01-01", "documents": [],
                "selection": selection, "settings": settings, "layers": layers,
                "kdoc": None, "koocr": None, "kdtc": None, "synth": None, "kopub": None}

    monkeypatch.setattr(runner, "_make_run_plan", make_plan)
    args = ["--mock-vlm", "--layers", "1", "--out", str(tmp_path)]
    assert runner.main([*args, "--concurrency", "1"]) == 0
    plan_path = tmp_path / "run_plan.json"
    saved = plan_path.read_bytes()
    plan = json.loads(saved)
    assert len(plan["settings"]["prompt_digest"]) == 64
    assert "concurrency" not in plan["settings"] and "concurrency" not in plan["selection"]
    assert runner.main([*args, "--concurrency", "3"]) == 0

    monkeypatch.setattr(kdtc, "PROMPT", kdtc.PROMPT + "\nRevised instruction.")
    with pytest.raises(SystemExit) as error:
        runner.main(args)
    assert error.value.code == 2
    assert "VLM 프롬프트" in capsys.readouterr().err
    assert plan_path.read_bytes() == saved


def test_legacy_run_replays_saved_checkpoints_and_refuses_resume(tmp_path, monkeypatch, capsys):
    def unexpected(*_args, **_kwargs):
        pytest.fail("legacy report must use saved units without computing or opening inputs")

    for name in ("_make_run_plan", "make_client", "_input_hash", "process_unit"):
        monkeypatch.setattr(runner, name, unexpected)
    settings = {"mode": "mock", "model": "saved-model", "repair": True, "describe": True,
                "docling": extract_docling.DoclingSettings().as_dict()}
    plan = {"version": runner.PLAN_VERSION, "started": "2026-01-01", "selection": {"tier": "quick"},
            "settings": settings, "layers": [1], "kdoc": None, "koocr": None, "kdtc": None, "synth": None,
            "kopub": None, "documents": [{"id": "legacy", "path": str(tmp_path / "absent.pdf"), "pages": [1]}]}
    plan_path = tmp_path / "run_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    checkpoint_settings = {"settings": settings, "run_plan": sha256_bytes(canonical_json(plan).encode("utf-8"))}
    ck = runner.Checkpoints(tmp_path / "units", settings=checkpoint_settings,
                            fingerprint_log=tmp_path / "unit_fingerprints.jsonl")
    ck("l1_doc/legacy/p0001-0001", lambda: {
        "pages": [1], "tables": [], "master_tables": [], "words_by_page": {}, "figures": [],
        "counts": {}, "errors": [], "schema_errors": [], "seconds": {"docling": 0, "pipeline": 0},
    }, inputs=["saved-pdf-digest", [1], None])
    saved = plan_path.read_bytes()

    with pytest.raises(SystemExit) as error:
        runner.main(["--mock-vlm", "--out", str(tmp_path)])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "VLM 프롬프트" in message and "새 --out" in message

    assert runner.main(["--report-only", "--out", str(tmp_path)]) == 0
    metrics = json.loads((tmp_path / "metrics.json").read_bytes())
    assert metrics["layer1"]["multipage_coverage"]["completed"] == 1
    assert metrics["checkpoints"] == {"computed": 0, "reused": 1, "errors": 0}
    assert metrics["unit_errors"] == []
    assert (tmp_path / "report.md").is_file()
    assert plan_path.read_bytes() == saved
