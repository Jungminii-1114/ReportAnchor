"""Full 실행의 계획, 프런티어 상태, 분모 및 병렬 처리 회귀 테스트."""

import json
from threading import Barrier

import pytest

from eval.table_vlm_proto import corpus_manifest, extract_docling, pipeline, runner, synth
from eval.table_vlm_proto.vlm_client import VlmRequest
from _tvp_fixtures import fixture_pages
from test_tvp_runner import _record, _table


def test_corrupt_checkpoint_and_pdf_hash_failure_are_isolated(tmp_path, monkeypatch):
    """손상 단위를 격리하고 해시 오류 이후에도 다음 PDF를 처리한다."""
    ck = runner.Checkpoints(tmp_path / "units")
    path = ck.path("l1_doc/third/p0001-0001")
    path.parent.mkdir(parents=True)
    path.write_text('{"truncated":', encoding="utf-8")

    names = ["unreadable", "second", "third"]
    docs = [{"id": name} for name in names]
    for name in names:
        (tmp_path / f"{name}.pdf").write_bytes(name.encode())
    real_hash = runner.sha256_file

    def digest(pdf):
        if pdf.stem == "unreadable":
            raise PermissionError("locked PDF")
        return real_hash(pdf)

    processed = []

    def process(ctx, pdf, pages, doc_id, *_):
        processed.append(doc_id)
        return _record(_table("10"))

    monkeypatch.setattr(runner, "sha256_file", digest)
    monkeypatch.setattr(runner, "process_unit", process)
    ctx = {"ck": ck, "log": lambda _: None, "local_path": lambda d: tmp_path / f"{d['id']}.pdf",
           "pages_for": lambda _: [1]}
    result = runner.layer1(ctx, docs, tmp_path)
    assert processed == ["second", "third"]
    assert path.with_suffix(".json.corrupt").read_text(encoding="utf-8") == '{"truncated":'
    assert result["multipage_coverage"] == {"planned": 3, "completed": 2, "failed": 1, "missing": 0}
    assert result["multipage_scores"]["planb"]["cell_links"]["link_rate"] == 1.0
    assert result["multipage_scores_planned"]["planb"]["link_rate"] == pytest.approx(2 / 3)
    assert result["unit_errors"][0]["error"] == "PermissionError: locked PDF"


def test_process_unit_marks_partial_and_retry_recomputes(tmp_path, monkeypatch):
    """VLM 영역 오류를 부분 실패로 저장해 재시도할 수 있게 한다."""
    monkeypatch.setattr(extract_docling, "run_docling", lambda *_, **__: ({}, {"settings": {}, "cached_pages": []}))
    info = {"counts": {"image_table_failed": 1, "figure_failed": 1, "repair_failed": 1}, "words_by_page": {},
            "errors": [{"region_id": "p0001_t01", "task": "image_table"},
                       {"region_id": "p0002_f01", "task": "figure_observations"},
                       {"region_id": "p0002_f01", "task": "figure_observations"}],
            "regions": [{"region_id": "p0001_t01", "route": "image_model"}], "schema_errors": []}
    monkeypatch.setattr(pipeline, "process_pdf", lambda *_, **__: ({"tables": [], "figures": []}, info))
    ctx = dict(docling_settings=None, image_reader=None, figure_analyzer=None, client=None, no_repair=False, model="mock")
    result = runner.process_unit(ctx, tmp_path / "test.pdf", [1, 2], "test")
    assert result["failed_subtasks"] == 5

    ck = runner.Checkpoints(tmp_path / "units")
    assert ck("partial", lambda: result.copy())["status"] == "partial"
    assert ck("partial", lambda: pytest.fail("partial should be reused"))["status"] == "partial"
    retry = runner.Checkpoints(tmp_path / "units", retry_errors=True)
    assert retry("partial", lambda: {"failed_subtasks": 0})["status"] == "ok"


def test_full_plan_replays_without_input_indexes_and_accumulates_stats(tmp_path, monkeypatch):
    """최초 계획과 설정을 보존하고 현재 입력을 열지 않고도 보고서를 재생성한다."""
    monkeypatch.setattr(runner, "BENCH_DIR", tmp_path)
    bench_docs = [{"id": "sample", "url": None}]
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"document")
    kd_dir = tmp_path / "kdoc"
    (kd_dir / "pdfs").mkdir(parents=True)
    (kd_dir / "pdfs" / "ready.pdf").write_bytes(b"ready")
    monkeypatch.setattr(corpus_manifest, "load_manifest", lambda: {})
    monkeypatch.setattr(corpus_manifest, "documents_for_tier", lambda *_: bench_docs)
    monkeypatch.setattr(corpus_manifest, "local_path", lambda _: pdf)
    monkeypatch.setattr(corpus_manifest, "pages_for_tier", lambda *_: [1])
    monkeypatch.setattr(runner, "_load_kdoc", lambda *_: {"dir": kd_dir, "pdfs": ["ready.pdf", "absent.pdf"],
                        "tests": [{"pdf": p, "page": 1, "cell": "10"} for p in ("ready.pdf", "absent.pdf")]})
    out = tmp_path / "run"
    counts = {}

    def process(ctx, path, pages, doc_id, *_):
        assert (out / "run_plan.json").is_file()
        counts[doc_id] = counts.get(doc_id, 0) + 1
        ctx["client"].complete(VlmRequest("chart_qa", "test"))
        return _record(_table("10")) | {"failed_subtasks": int(doc_id == "sample" and counts[doc_id] == 1)}

    monkeypatch.setattr(runner, "process_unit", process)
    args = ["--tier", "full", "--mock-vlm", "--no-synth", "--layers", "1", "--out", str(out)]
    assert runner.main(args) == 0
    plan_file = out / "run_plan.json"
    saved = plan_file.read_bytes()
    plan = json.loads(saved)
    assert plan["documents"][0]["pages"] == [1] and len(plan["kdoc"]["tests"]) == 2
    assert runner.main([*args, "--retry-errors"]) == 0
    assert counts == {"sample": 2, "ready": 1}
    assert plan_file.read_bytes() == saved
    metrics = json.loads((out / "metrics.json").read_bytes())
    assert metrics["vlm_calls"]["mock"] == 1
    assert metrics["vlm_calls_total"]["mock"] == 3
    kdoc = metrics["layer1"]["kdoc"]
    assert kdoc["coverage"] == {"planned": 2, "completed": 1, "failed": 0, "missing": 1}
    assert kdoc["planb"]["rate"] == 1.0
    assert kdoc["scores_planned"]["planb"]["rate"] == 0.5
    assert kdoc["planned_tests"] == 2

    unit = out / "units" / "l1_doc" / "sample" / "p0001-0001.json"
    record = json.loads(unit.read_bytes())
    unit.write_text(json.dumps(dict(record, fingerprint="not-the-run-fingerprint")), encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("report-only must not load new inputs or compute checkpoints")

    for owner, name in ((corpus_manifest, "load_manifest"), (runner, "_input_hash"), (runner, "make_client"),
                        (runner, "_load_kdoc"), (runner, "process_unit")):
        monkeypatch.setattr(owner, name, unexpected)
    assert runner.main(["--report-only", "--out", str(out)]) == 0
    replay = json.loads((out / "metrics.json").read_bytes())
    assert replay["tier"] == "full" and replay["vlm_mode"] == "mock"
    assert replay["started"] == plan["started"]
    assert replay["vlm_calls"]["mock"] == 0 and replay["vlm_calls_total"]["mock"] == 3
    assert replay["layer1"]["kdoc"]["scores_planned"] == kdoc["scores_planned"]
    assert "fingerprint 불일치" in (out / "report.md").read_text(encoding="utf-8")
    assert replay["layer1"]["multipage_coverage"]["completed"] == 0

    plan["settings"]["model"] = "unrelated"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    assert runner.main(["--report-only", "--out", str(out)]) == 0
    replay = json.loads((out / "metrics.json").read_bytes())
    assert replay["layer1"]["kdoc"]["coverage"]["completed"] == 0
    assert replay["layer1"]["kdoc"]["scores_planned"]["planb"]["rate"] == 0.0


def test_pmap_orders_results_catches_exceptions_and_supports_sequential():
    """실제 동시 실행과 순서 보존, 순차 설정을 검사한다."""
    barrier = Barrier(3)

    def work(value):
        barrier.wait(timeout=5)
        if value == 2:
            raise ValueError("failed")
        return value * 2

    results = runner.pmap(work, [3, 2, 1], concurrency=3)
    assert [value for value, _ in results] == [3, 2, 1]
    assert [results[0][1], results[2][1]] == [6, 2]
    assert isinstance(results[1][1], ValueError)
    assert runner.pmap(lambda value: value + 1, [1, 2], concurrency=1) == [(1, 2), (2, 3)]


def test_kdtc_uses_planned_denominator_after_error(tmp_path, monkeypatch):
    """K-DTC 응답 오류도 예정 문항 분모에 남아 있어야 한다."""
    from eval.table_vlm_proto import kdtc

    def ask(*args):
        if args[1]["index"] == "bad":
            raise TimeoutError("mock timeout")
        return {"pred": "A", "correct": True, "category": "chart"}

    monkeypatch.setattr(kdtc, "ask", ask)
    ctx = {"ck": runner.Checkpoints(tmp_path / "units"), "log": lambda _: None,
           "client": None, "model": "mock",
           "kdtc": {"items": [{"index": index, "category": "chart"} for index in ("good", "bad")]}}
    result = runner.layer2(ctx, {}, tmp_path)["kdtc"]
    assert result["accuracy"] == 1.0
    assert result["accuracy_planned"] == 0.5
    assert result["coverage"] == {"planned": 2, "completed": 1, "failed": 1, "missing": 0}


def test_synth_regenerates_version_mismatch(tmp_path, monkeypatch):
    """현재 생성기 버전과 다른 매니페스트는 파일이 있어도 다시 만든다."""
    monkeypatch.setattr(runner, "BENCH_DIR", tmp_path)
    base = tmp_path / "synth"
    base.mkdir()
    (base / "old.pdf").touch()
    item = {"path": "old.pdf"}
    (base / "synth_manifest.json").write_text(json.dumps({"generator_version": -1, "items": [item]}), encoding="utf-8")
    called = []

    def regenerate(directory):
        called.append(directory)
        return {"generator_version": synth.SYNTH_GENERATOR_VERSION, "items": [item]}

    monkeypatch.setattr(synth, "build_synth_set", regenerate)
    assert runner._load_synth()["generator_version"] == synth.SYNTH_GENERATOR_VERSION
    assert called == [base]


def test_kopub_plans_questions_including_missing_and_mismatched(tmp_path):
    """계획된 KoPub 질문의 누락과 데이터 불일치를 전체 분모에 반영한다."""
    metrics = dict.fromkeys(("candidate_recall", "recall5_text", "recall5_obs", "recall5_obs_desc"), 1.0)
    source = {"query_results": [
        dict(metrics, qid=1),
        dict(metrics, qid=2, missing_candidate_images=1),
        dict(metrics, qid=3, data_mismatch=True),
    ]}
    result = runner._kopub_query_scores(source, [{"qid": n, "type": "visual"} for n in (1, 2, 3, 4)])
    assert result["coverage"] == {"planned": 4, "completed": 1, "failed": 1, "missing": 2}
    assert result["overall"]["recall5_obs"] == 1.0
    assert result["overall_planned"]["recall5_obs"] == 0.25


def test_missing_synthetic_table_remains_in_planned_grid_scores(tmp_path, monkeypatch):
    """정답 표 두 개 중 하나만 검출됐을 때 예정 전체의 점수는 절반이다."""
    pdf = tmp_path / "two.pdf"
    pdf.touch()
    table = _table("10")
    gold = {"table_bbox": table["bbox"], "cells": table["cells"]}
    item = {"kind": "table_pdf", "id": "two", "path": pdf.name,
            "gold": [dict(gold, page=1), dict(gold, page=2)]}
    monkeypatch.setattr(runner, "process_unit", lambda *_: _record(table) | {"pages": [1, 2]})
    ctx = {"ck": runner.Checkpoints(tmp_path / "units"), "log": lambda _: None,
           "synth": {"dir": tmp_path, "items": [item]}}
    score = runner.layer1(ctx, [], tmp_path)["synth"]["summary"]["table_pdf"]["planb"]
    assert score["coverage"] == {"planned": 2, "completed": 1, "failed": 0, "missing": 1}
    assert score["value_match_rate"] == 1.0
    assert score["value_match_rate_planned"] == 0.5


@pytest.mark.parametrize("reason", ["image_model_failed", "figure_model_failed"])
def test_explicit_response_failure_markers_are_errors(reason):
    """검토 상태가 성공처럼 보여도 명시적인 응답 실패 사유를 우선한다."""
    result = runner._image_result({"review": {"status": "needs_source_check", "reasons": [reason]}})
    assert result["status"] == "error" and result["error"] == reason

