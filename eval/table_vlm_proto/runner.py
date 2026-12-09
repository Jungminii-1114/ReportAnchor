"""벤치마크 실행기 (중단 후 재개 가능).

    python -m eval.table_vlm_proto.runner --tier quick --mock-vlm
    python -m eval.table_vlm_proto.runner --tier quick --live-vlm      # Ollama Cloud 호출(명시적 opt-in)
    python -m eval.table_vlm_proto.runner --tier full  --live-vlm      # 같은 명령을 다시 실행하면 이어서 진행
    python -m eval.table_vlm_proto.runner --tier quick --dry-run       # 보낼 요청만 기록

재개 방식
- 작업 단위(문서 20쪽 묶음, KDoc PDF 1개, KoOCR 이미지 1장, 차트 1개, KoPub 쪽 1개 …)마다 결과를
  `<out>/units/<계층>/<단위>.json`에 저장한다. 다시 실행하면 저장된 단위는 건너뛴다.
- 단위가 실패하면 오류를 저장하고 다음 단위로 넘어간다(`--retry-errors`로 오류 단위만 다시).
- VLM 응답은 `data/raw/bench/cache/vlm/`에 요청 해시로 저장(같은 요청은 다시 호출하지 않음),
  429/5xx·연결 오류는 지수 백오프로 재시도한다. Docling 결과도 쪽 단위로 캐시한다.
- 집계·보고서는 저장된 단위 결과만으로 다시 만든다(`--report-only`).

기본 출력: data/raw/bench/runs/<tier>_<mode>/ (report.md, metrics.json, docs/, units/, progress.log)
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import statistics
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import cache, partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from .common import BENCH_DIR, canonical_json, iou, norm_text, numbers_in, sha256_bytes, sha256_file
from .table_build import finalize_table, link_headers, make_cell, table_id_for
from .vlm_client import (CallStats, DiskCache, DryRunSkipped, LiveCallBlocked, MockVlmClient, OllamaCloudVlmClient,
                         DEFAULT_MODEL)

PAGE_CHUNK = 20
PLAN_VERSION = 1
FULL_DATASET_COUNTS = {"e94ba5be6b3c6ec4fed85b0789fc73395f6930fb": 849,
                       "1493187d0a8cfaeb86eb1a51a76b9b1dc2904878": 253}
TIER_DEFAULTS = {
    #          KDoc PDF, KoOCR 이미지, K-DTC 범주별 문항, KoPub 도메인별 질문
    "quick": {"kdoc": None, "koocr": None, "kdtc": 0, "kopub": 0},
    "standard": {"kdoc": None, "koocr": None, "kdtc": 20, "kopub": 20},
    "full": {"kdoc": None, "koocr": None, "kdtc": None, "kopub": None},
    "holdout": {"kdoc": 0, "koocr": 0, "kdtc": 0, "kopub": 0},
}


# ================================================================ 체크포인트

def _write_json(path: Path, value, *, indent=None) -> None:
    """같은 디렉터리의 고유 임시 파일을 원자적으로 교체한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=path.stem + "-",
                                suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
            json.dump(value, f, ensure_ascii=False, indent=indent, default=str)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def pmap(fn, items, *, concurrency=4):
    """입력 순서대로 항목과 결과를 반환하며 항목별 예외는 결과에 붙인다."""
    if concurrency < 1:
        raise ValueError("concurrency는 1 이상이어야 합니다.")

    def apply(item):
        try:
            return item, fn(item)
        except Exception as exc:
            return item, exc

    if concurrency == 1:
        return [apply(item) for item in items]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(apply, items))


class Checkpoints:
    """단위 결과를 JSON 파일로 저장·재사용한다."""

    def __init__(self, root: Path, *, retry_errors: bool = False, read_only: bool = False, settings=None, log=print,
                 fingerprint_log: Path | None = None):
        self.root = Path(root)
        self.retry_errors = retry_errors
        self.read_only = read_only
        self.settings = settings
        self.log = log
        self.stats = {"reused": 0, "computed": 0, "errors": 0}
        self._lock = Lock()
        self._unit_locks = {}
        self._fingerprint_log = fingerprint_log
        self._settings_digest = sha256_bytes(canonical_json(settings).encode("utf-8"))
        self._expected = {}
        if fingerprint_log and fingerprint_log.is_file():
            with fingerprint_log.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        settings_digest, key, fingerprint = json.loads(line)
                        if settings_digest == self._settings_digest:
                            self._expected[key] = fingerprint
                    except (ValueError, TypeError):
                        self.log("[체크포인트] 손상된 fingerprint 기록을 건너뜁니다.")

    def path(self, key: str) -> Path:
        safe = "/".join(re.sub(r"[^\w.\-가-힣]+", "_", part)[:120] for part in key.split("/"))
        return self.root / f"{safe}.json"

    def __call__(self, key: str, compute, *, inputs=None) -> dict:
        p = self.path(key)
        with self._lock:
            lock = self._unit_locks.setdefault(p, Lock())
        with lock:
            return self._run(key, p, compute, inputs)

    def _remember(self, key, fingerprint):
        if self._fingerprint_log is None:
            return
        with self._lock:
            if self._expected.get(key) == fingerprint:
                return
            with self._fingerprint_log.open("a", encoding="utf-8") as stream:
                # 앞 작업이 강제 종료되어 마지막 줄이 잘렸더라도 다음 줄을 복구할 수 있다.
                stream.write("\n" + json.dumps([self._settings_digest, key, fingerprint], ensure_ascii=False) + "\n")
            self._expected[key] = fingerprint

    def _run(self, key, path, compute, inputs):
        t0 = time.time()
        fingerprint = None
        try:
            if self.read_only and self._fingerprint_log is not None:
                fingerprint = self._expected.get(key)
            else:
                value = inputs() if callable(inputs) else inputs
                fingerprint = sha256_bytes(canonical_json([self.settings, value]).encode("utf-8"))
            if path.is_file():
                try:
                    rec = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(rec, dict):
                        raise ValueError("checkpoint JSON이 객체가 아님")
                except (ValueError, UnicodeError) as exc:
                    if self.read_only:
                        return {"status": "corrupt_checkpoint", "error": str(exc)}
                    path.replace(path.with_suffix(path.suffix + ".corrupt"))
                    self.log(f"[체크포인트] 손상 파일 격리: {key}")
                else:
                    if key.startswith(("l2_koocr/", "l2_synth_table/", "l2_chart/")):
                        rec = _image_result(rec)
                    matches = fingerprint is not None and rec.get("fingerprint") == fingerprint
                    if self.read_only and not matches:
                        return {"status": "fingerprint_mismatch", "error": "fingerprint 불일치"}
                    if matches and not (self.retry_errors and rec.get("status") in ("error", "partial")
                                        and not self.read_only):
                        if not self.read_only:
                            self._remember(key, fingerprint)
                        with self._lock:
                            self.stats["reused"] += 1
                        return rec
            if self.read_only:
                return {"status": "missing_checkpoint"}
            self._remember(key, fingerprint)
            rec = compute()
            rec.setdefault("status", "ok")
            if rec["status"] == "ok" and rec.get("failed_subtasks", 0) > 0:
                rec["status"] = "partial"
        except (LiveCallBlocked, DryRunSkipped) as exc:
            rec = {"status": "blocked", "error": type(exc).__name__}
        except Exception as exc:   # 한 단위 실패가 전체를 멈추지 않게
            rec = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:500],
                   "trace": traceback.format_exc()[-2000:]}
            self.log(f"[오류] {key}: {rec['error']}")
        if self.read_only:
            return rec
        if fingerprint is None:
            fingerprint = sha256_bytes(canonical_json([self.settings, key, "input_error"]).encode("utf-8"))
            self._remember(key, fingerprint)
        rec["unit"] = key
        rec["unit_seconds"] = round(time.time() - t0, 2)
        rec["fingerprint"] = fingerprint
        _write_json(path, rec)
        with self._lock:
            self.stats["computed"] += 1
            self.stats["errors"] += rec["status"] == "error"
        return rec


# ================================================================ VLM 클라이언트

def mock_responders() -> dict:
    """배관 확인용 모의 응답. 값은 의미가 없다(보고서에 '모의'로 표시)."""
    return {
        "repair_structure": lambda req: {"num_rows": 0, "num_cols": 0, "cells": []},   # 일부러 거절되게
        "image_table": lambda req: {"title": None, "unit": None, "issues": [],
                                    "html": "<table><tr><th>구분</th><th>값</th></tr><tr><td>모의</td><td>1</td></tr></table>"},
        "figure_observations": lambda req: {"kind": "other", "title": None, "axis_titles": [], "units": [], "legend": [],
                                            "categories": [], "data_labels": [], "estimated_values": [], "notes": [],
                                            "nodes": [], "edges": [], "events": []},
        "figure_description": lambda req: {"description": "모의 설명"},
        "chart_qa": lambda req: {"answer": "A"},
    }


def make_client(args, out_dir: Path, stats: CallStats):
    if args.mock_vlm:
        return MockVlmClient(mock_responders(), stats=stats), "mock"
    cache = DiskCache(Path(args.cache_dir) if args.cache_dir else BENCH_DIR / "cache" / "vlm")
    client = OllamaCloudVlmClient(model=args.model, cache=cache, allow_live=args.live_vlm, dry_run=args.dry_run,
                                  stats=stats, dry_run_log=out_dir / "dry_run_requests.jsonl", timeout=args.timeout,
                                  max_retries=args.max_retries, **_cloud_generation_options(args))
    return client, ("live" if args.live_vlm else ("dry_run" if args.dry_run else "cache_only"))


def _cloud_generation_options(args) -> dict:
    parameters = inspect.signature(OllamaCloudVlmClient).parameters
    options = {"think": {"off": False, "on": True, "default": None}[args.think], "num_predict": args.num_predict}
    return {name: value for name, value in options.items() if name in parameters}


# ================================================================ master 방식 재현

def master_emulation(docling_pages: dict) -> list[dict]:
    """master의 parser_only 표 표현 재현(adapters.master_reader.tables_from_docling_export와 같은 규칙):
    공백뿐인 셀 생략, column_header만 머리글로 보존, 셀 bbox·PDF 단어 연결 없음, 제목·단위 미보관.
    master의 VLM 재인식 경로와 실제 저장 파일은 쓰지 않는다(같은 PDF의 master 저장 결과가 없음)."""
    out = []
    for p, page in sorted(((int(k), v) for k, v in docling_pages.items())):
        for i, t in enumerate(page.get("tables", []), 1):
            tid = table_id_for(p, i)
            cells = []
            for c in t.get("cells", []):
                if not str(c.get("text", "")).strip():
                    continue
                cells.append(make_cell(tid, c["row"], c["col"], c.get("text", ""), row_span=c["row_span"],
                                       col_span=c["col_span"], bbox=None,
                                       is_header=bool(c.get("column_header"))))   # master는 column_header만 보존
            if not cells:
                continue
            table = {"table_id": tid, "page": p, "bbox": t["bbox"], "num_rows": 0, "num_cols": 0,
                     "title": None, "unit": None, "source_path": "master_parser_only",
                     "review": {"status": "ok", "reasons": []}, "cells": cells, "provenance": {"emulated": True}}
            link_headers(table["cells"])
            finalize_table(table)
            for dimension in ("num_rows", "num_cols"):
                if t.get(dimension) is not None:
                    table[dimension] = t[dimension]
            out.append(table)
    return out


# ================================================================ 공통 처리

def process_unit(ctx: dict, pdf: Path, pages: list[int], doc_id: str, source_url=None, export_dir=None) -> dict:
    """PDF 쪽 묶음 하나를 처리해 저장 가능한 결과 dict로."""
    from .extract_docling import run_docling
    from .pipeline import process_pdf

    t0 = time.time()
    dpages, dinfo = run_docling(pdf, pages, settings=ctx["docling_settings"])
    t1 = time.time()
    doc, info = process_pdf(pdf, pages, docling_pages=dpages, doc_id=doc_id, source_url=source_url,
                            image_reader=ctx["image_reader"], figure_analyzer=ctx["figure_analyzer"],
                            repair_client=ctx["client"], repair=not ctx["no_repair"],
                            extractor_info={"docling": dinfo["settings"], "model": ctx["model"]})
    if export_dir:
        from .export import write_exports
        tag = f"{doc_id}_p{pages[0]:04d}-{pages[-1]:04d}" if len(pages) > 1 else f"{doc_id}_p{pages[0]:04d}"
        d2 = dict(doc)
        d2["document"] = dict(doc["document"], doc_id=tag)
        write_exports(d2, export_dir)
    vlm_regions = {r["region_id"] for r in info["regions"]
                   if r["route"] in ("image_model", "figure") or r.get("repair")}
    vlm_error_regions = {e["region_id"] for e in info["errors"] if e.get("task") or e["region_id"] in vlm_regions}
    counts = info["counts"]
    failed_subtasks = sum(counts.get(k, 0) for k in ("image_table_failed", "figure_failed", "repair_failed"))
    return {"doc_id": doc_id, "pages": pages, "tables": doc["tables"], "figures": doc["figures"],
            "failed_subtasks": failed_subtasks + len(vlm_error_regions),
            "master_tables": master_emulation(dpages), "words_by_page": info["words_by_page"],
            "counts": info["counts"], "errors": info["errors"], "schema_errors": info["schema_errors"],
            "regions": [{k: r.get(k) for k in ("region_id", "page", "kind", "route", "reason", "outcome", "path_a", "repair")}
                        for r in info["regions"]],
            "seconds": {"docling": round(t1 - t0, 2), "pipeline": round(time.time() - t1, 2),
                        "docling_cached_pages": len(dinfo["cached_pages"])}}


def chunks(pages: list[int], n: int = PAGE_CHUNK) -> list[list[int]]:
    pages = sorted(set(pages))
    return [pages[i:i + n] for i in range(0, len(pages), n)]


def _ok(rec) -> bool:
    return rec.get("status") == "ok"


def _input_hash(path: Path) -> str | None:
    """입력 부재와 읽기 오류를 구분한다. 체크포인트 입력 함수 안에서 호출한다."""
    try:
        return sha256_file(path)
    except FileNotFoundError:
        return None


def _coverage(statuses=()) -> dict:
    counts = {"planned": 0, "completed": 0, "failed": 0, "missing": 0}
    for status in statuses:
        counts["planned"] += 1
        if status == "ok":
            counts["completed"] += 1
        elif status.startswith(("missing", "no_image")):
            counts["missing"] += 1
        else:
            counts["failed"] += 1
    return counts


def _unit_error(key, rec):
    return {"unit": key, "status": rec.get("status"), "error": rec.get("error"),
            **({"failed_subtasks": rec["failed_subtasks"]} if rec.get("failed_subtasks") else {})}


def _page_statuses(rec, pages):
    status = rec.get("status", "ok")
    if status != "partial":
        return dict.fromkeys(pages, status)
    failed = set()
    for error in rec.get("errors", []):
        match = re.match(r"p(\d+)_", error.get("region_id", ""))
        if match:
            failed.add(int(match[1]))
    failed.intersection_update(pages)
    return {p: "error" if not failed or p in failed else "ok" for p in pages}


def _pdf_checkpoint(ck, key, digest, pages, compute, *, extra=None):
    return ck(key, lambda: compute() if digest() else {"status": "missing_pdf"},
              inputs=lambda: [digest(), pages, extra])


# ================================================================ 1계층

def layer1(ctx: dict, docs: list[dict], out_dir: Path) -> dict:
    from .scorers.table_layer import gold_grid_stats, kdoc_table_tests

    ck, log = ctx["ck"], ctx["log"]
    map_items = ctx.get("pmap", partial(pmap, concurrency=1))
    res: dict = {"multipage": [], "kdoc": None, "synth": None, "unit_errors": []}
    aggregate = _table_aggregate()
    figures = []

    def checked_units(jobs):
        for (key, metadata, _), rec in map_items(lambda job: job[2](), jobs):
            if isinstance(rec, Exception):
                rec = {"status": "error", "error": f"{type(rec).__name__}: {rec}"}
            yield key, metadata, rec

    def compute_doc(pdf, part, doc_id, source_url):
        log(f"1계층 {doc_id} 쪽 {part[0]}~{part[-1]}")
        return process_unit(ctx, pdf, part, doc_id, source_url, out_dir / "docs")

    doc_jobs = []
    documents = []
    for index, doc in enumerate(docs):
        pdf = ctx["local_path"](doc)
        digest = cache(partial(_input_hash, pdf))
        all_pages = ctx["pages_for"](doc)
        doc_id, source_url = doc["id"], doc.get("url")
        summary = {"id": doc_id, "pages": len(all_pages), "tables": 0, "figures": 0, "counts": {}, "errors": 0,
                   "schema_errors": 0, "units": 0, "failed_units": []}
        documents.append((summary, {}))
        for part in chunks(all_pages):
            key = f"l1_doc/{doc_id}/p{part[0]:04d}-{part[-1]:04d}"
            compute = partial(compute_doc, pdf, part, doc_id, source_url)
            doc_jobs.append((key, (index, part), partial(_pdf_checkpoint, ck, key, digest, part, compute,
                                                         extra=source_url)))

    for key, (index, part), rec in checked_units(doc_jobs):
        summary, page_statuses = documents[index]
        summary["units"] += 1
        statuses = _page_statuses(rec, part)
        page_statuses.update(statuses)
        if not _ok(rec):
            error = _unit_error(key, rec)
            summary["failed_units"].append(error)
            res["unit_errors"].append(error)
        if rec["status"] not in ("ok", "partial"):
            continue
        _accumulate(aggregate, rec, completed_pages={p for p, status in statuses.items() if status == "ok"})
        fields = ("figure_id", "kind", "source_path", "review", "caption", "description", "observations")
        figures.extend({"doc_id": summary["id"], **{k: f[k] for k in fields if k in f}} for f in rec["figures"])
        summary["tables"] += len(rec["tables"])
        summary["figures"] += len(rec["figures"])
        summary["errors"] += len(rec["errors"])
        summary["schema_errors"] += len(rec["schema_errors"])
        for k, v in rec["counts"].items():
            summary["counts"][k] = summary["counts"].get(k, 0) + v
    document_statuses = []
    for summary, page_statuses in documents:
        summary["coverage"] = _coverage(page_statuses.values())
        document_statuses.extend(page_statuses.values())
        res["multipage"].append(summary)
    res["multipage_coverage"] = _coverage(document_statuses)
    res["multipage_scores"] = _layer_pair(aggregate)
    res["multipage_scores_planned"] = _page_weighted_scores(res["multipage_scores"], res["multipage_coverage"])

    kd = ctx.get("kdoc")
    if kd:
        kagg = _table_aggregate()
        succeeded = {"planb": _empty_kdoc(), "master_emulation": _empty_kdoc()}
        planned = {"planb": _empty_kdoc(), "master_emulation": _empty_kdoc()}
        by_pdf = {}
        for test in kd["tests"]:
            by_pdf.setdefault(test["pdf"], []).append(test)

        def checkpoint_kdoc(i, key, pdf, stem):
            if i % 25 == 1:
                log(f"1계층 KDoc {i}/{len(kd['pdfs'])}")
            return _pdf_checkpoint(ck, key, cache(partial(_input_hash, pdf)), [1],
                                   partial(process_unit, ctx, pdf, [1], stem))

        kdoc_jobs = []
        for i, name in enumerate(kd["pdfs"], 1):
            pdf = kd["dir"] / "pdfs" / name
            stem = Path(name).stem
            key = f"l1_kdoc/{stem}"
            kdoc_jobs.append((key, name, partial(checkpoint_kdoc, i, key, pdf, stem)))

        status_by_pdf = {}
        for key, name, rec in checked_units(kdoc_jobs):
            status_by_pdf[name] = rec["status"]
            if not _ok(rec):
                res["unit_errors"].append(_unit_error(key, rec))
            tests = by_pdf.get(name, [])
            for side, field in (("planb", "tables"), ("master_emulation", "master_tables")):
                result = kdoc_table_tests(rec[field] if _ok(rec) else [], tests)
                _add_kdoc(planned[side], result)
                if _ok(rec):
                    _add_kdoc(succeeded[side], result)
            if _ok(rec):
                _accumulate(kagg, rec)
        coverage = _coverage(status_by_pdf.values())
        if kd.get("unavailable"):
            coverage["planned"] = coverage["missing"] = kd.get("expected")
        if kd.get("tests_unavailable"):
            res["unit_errors"].append({"unit": "l1_kdoc/tables.jsonl", "status": "missing_input",
                                       "error": kd["tests_unavailable"]})
        pair = _layer_pair(kagg)
        res["kdoc"] = {"pdfs": coverage["completed"], "planned": coverage["planned"], "coverage": coverage,
                       **{side: _rate_kdoc(total) for side, total in succeeded.items()},
                       "scores_planned": {side: _rate_kdoc(total) for side, total in planned.items()},
                       "planned_tests": None if kd.get("tests_unavailable") else planned["planb"]["tests"],
                       "unavailable": kd.get("unavailable"),
                       **{f"layer_{side}": value for side, value in pair.items()}}

    syn = ctx.get("synth")
    if syn:
        synth_jobs = []
        for item in (x for x in syn["items"] if x["kind"] in ("table_pdf", "image_table_pdf", "scan_pdf", "chart_pdf")):
            golds = _golds(item)
            pdf = syn["dir"] / item["path"]
            pages = [g["page"] for g in golds]
            key = f"l1_synth/{item['id']}"
            digest = cache(partial(_input_hash, pdf))
            compute = partial(process_unit, ctx, pdf, pages, item["id"])
            synth_jobs.append((key, (item, golds, pages), partial(_pdf_checkpoint, ck, key, digest, pages, compute)))

        rows = []
        charts_pdf = None
        for key, (item, golds, pages), rec in checked_units(synth_jobs):
            if not _ok(rec):
                res["unit_errors"].append(_unit_error(key, rec))
            statuses = _page_statuses(rec, pages)
            if item["kind"] == "chart_pdf":
                found = [f for f in rec.get("figures", []) if f["source_path"] == "image_model"
                         and f.get("page") in {p for p, status in statuses.items() if status == "ok"}
                         and f.get("review", {}).get("status") != "repair_rejected"]
                obs = [o for f in found for o in f["observations"] if o["origin"] == "printed_label"]
                charts_pdf = {"charts": len(golds), "coverage": _coverage(statuses.values()),
                              "figures_detected": len(rec.get("figures", [])), "figures_analyzed": len(found),
                              "printed_labels": len(obs), "printed_labels_verified_in_pdf": sum(bool(o.get("verified_in_pdf")) for o in obs),
                              "routes": [r["route"] for r in rec.get("regions", [])]}
                continue
            for g in golds:
                status = statuses[g["page"]]
                pb = _best_table([t for t in rec["tables"] if t["page"] == g["page"]], g) if status == "ok" else None
                ms = _best_table([t for t in rec["master_tables"] if t["page"] == g["page"]], g) if status == "ok" else None
                missing_grid = gold_grid_stats({"cells": []}, g["cells"]) if not (pb and ms) else None
                rows.append({"id": f"{item['id']}_p{g['page']}", "kind": item["kind"],
                             "status": status if status != "ok" or pb else "missing_table",
                             "planb": gold_grid_stats(pb, g["cells"]) if pb else None,
                             "master_emulation": gold_grid_stats(ms, g["cells"]) if ms else None,
                             "empty_grid": missing_grid,
                             "planb_unit_ok": bool(pb and pb.get("unit") and g.get("unit")
                                                   and norm_text(pb["unit"]["text"]) == norm_text(g["unit"]["text"])),
                             "planb_title_ok": bool(pb and pb.get("title") and g.get("title")
                                                    and norm_text(g["title"]["text"]) in norm_text(pb["title"]["text"])),
                             "planb_source_path": pb["source_path"] if pb else None})
        res["synth"] = {"tables": rows, "charts_pdf": charts_pdf,
                        "summary": {k: _synth_summary([r for r in rows if r["kind"] == k])
                                    for k in ("table_pdf", "image_table_pdf", "scan_pdf") if any(r["kind"] == k for r in rows)}}
    res["_figures"] = figures
    return res


def _table_aggregate():
    from .scorers.table_layer import score_table_layer

    return {side: score_table_layer([], words_by_page={}) for side in ("planb", "master_emulation")} | {
        "vlm": 0, "regions": 0, "vlm_targets": 0, "sec": 0.0, "pages": 0,
    }


def _accumulate(agg, rec, *, completed_pages=None):
    """한 단위에서 점수를 산출하고 가산 가능한 카운트만 남긴다."""
    from .scorers.table_layer import score_table_layer

    pages = set(rec["pages"]) if completed_pages is None else completed_pages
    words = {int(p): entries for p, entries in rec["words_by_page"].items() if int(p) in pages}
    for side, field in (("planb", "tables"), ("master_emulation", "master_tables")):
        tables = [t for t in rec[field] if t["page"] in pages]
        score = score_table_layer(tables, words_by_page=words)
        total = agg[side]
        for target, points in ((total["cell_links"], score["cell_links"]),
                               (total["cell_links"]["numeric"], score["cell_links"]["numeric"])):
            for key in ("cells", "linked", "unlinkable", "value_grounded"):
                target[key] += points[key]
        for key in ("tables", "with_unit_bbox"):
            total["units"][key] += score["units"][key]
        total["hard_gate"]["mixed_header_violations"] += score["hard_gate"]["mixed_header_violations"]
    c = rec["counts"]
    agg["vlm"] += c.get("table_regions_with_vlm", 0)
    agg["regions"] += c.get("table_regions", 0)
    agg["vlm_targets"] += c.get("vlm_target_regions", c.get("table_regions", 0))
    agg["sec"] += rec["seconds"]["docling"] + rec["seconds"]["pipeline"]
    agg["pages"] += len(rec["pages"])


def _layer_pair(agg) -> dict:
    for side in ("planb", "master_emulation"):
        score = agg[side]
        for counts in (score["cell_links"], score["cell_links"]["numeric"]):
            counts["link_rate"] = counts["linked"] / max(counts["cells"], 1)
            counts["value_grounding_rate"] = counts["value_grounded"] / max(counts["cells"], 1)
        units = score["units"]
        units["unit_bbox_rate"] = units["with_unit_bbox"] / max(units["tables"], 1)
        score["tables"] = units["tables"]
        score["hard_gate"]["pass"] = not score["hard_gate"]["mixed_header_violations"]
    agg["planb"].update(vlm_call_ratio=agg["vlm"] / max(agg["vlm_targets"], 1),
                        seconds_per_page=agg["sec"] / max(agg["pages"], 1), table_regions=agg["regions"],
                        table_regions_with_vlm=agg["vlm"], vlm_target_regions=agg["vlm_targets"])
    agg["master_emulation"]["seconds_per_page"] = None
    return {side: agg[side] for side in ("planb", "master_emulation")}


def _page_weighted_scores(pair, coverage):
    """실패·누락 쪽을 0으로 반영한 보정 점수를 계산한다."""
    factor = coverage["completed"] / max(coverage["planned"], 1)
    return {
        side: {
            "link_rate": scores["cell_links"]["link_rate"] * factor,
            "value_grounding_rate": scores["cell_links"]["value_grounding_rate"] * factor,
            "unit_bbox_rate": scores["units"]["unit_bbox_rate"] * factor,
        }
        for side, scores in pair.items()
    }


def _empty_kdoc():
    return {"tests": 0, "passed": 0, "cell_not_found": 0, "by_constraint": {}}


def _golds(item):
    gold = item["gold"]
    return gold if isinstance(gold, list) else [gold]


def _add_kdoc(total, r):
    total["tests"] += r["tests"]
    total["passed"] += r["passed"]
    total["cell_not_found"] += r.get("cell_not_found", 0)
    for k, v in r.get("by_constraint", {}).items():
        slot = total["by_constraint"].setdefault(k, {"n": 0, "passed": 0})
        slot["n"] += v["n"]
        slot["passed"] += v["passed"]


def _rate_kdoc(t):
    return dict(t, rate=round(t["passed"] / t["tests"], 4) if t["tests"] else None)


def _best_table(tables, gold):
    if not tables:
        return None
    best = max(tables, key=lambda t: iou(t["bbox"], gold["table_bbox"]))
    return best if iou(best["bbox"], gold["table_bbox"]) > 0.3 else None


def _synth_summary(rows):
    out = {}
    for side in ("planb", "master_emulation"):
        vals = [r[side] for r in rows if r[side]]
        found = len(vals)
        out[side] = {"tables_found": found, "tables_total": len(rows)}
        for k in ("value_match_rate", "numeric_match_rate", "header_attribution_rate"):
            xs = [v[k] for v in vals if v.get(k) is not None]
            out[side][k] = round(statistics.mean(xs), 4) if xs else None
            all_scores = [score[k] for row in rows if (score := row[side] or row.get("empty_grid"))
                          and score.get(k) is not None]
            out[side][f"{k}_planned"] = round(statistics.mean(all_scores), 4) if all_scores else None
        out[side]["coverage"] = _coverage("ok" if row[side] else
                                           row.get("status") if row.get("status") not in (None, "ok")
                                           else "missing_table" for row in rows)
    out["planb_unit_rate"] = round(sum(r["planb_unit_ok"] for r in rows) / max(len(rows), 1), 4)
    out["planb_title_rate"] = round(sum(r["planb_title_ok"] for r in rows) / max(len(rows), 1), 4)
    out["planb_source_paths"] = {p: sum(r["planb_source_path"] == p for r in rows)
                                 for p in sorted({str(r["planb_source_path"]) for r in rows})}
    return out


# ================================================================ 2계층

def layer2(ctx: dict, l1: dict, out_dir: Path) -> dict:
    from .scorers.grid import koocr_rows_to_cells
    from .scorers.image_layer import score_charts
    from .synth import rasterize_region

    ck, log = ctx["ck"], ctx["log"]
    map_items = ctx.get("pmap", partial(pmap, concurrency=1))
    res: dict = {"unit_errors": []}
    items = []
    charts = []

    def read_table(png: bytes, tid: str, page: int, bbox):
        t0 = time.time()
        table = ctx["image_reader"].read(png, table_id=tid, page=page, bbox=bbox)
        return _image_result({"pred_cells": table["cells"], "review": table["review"],
                              "seconds": round(time.time() - t0, 2),
                              "title": table.get("title"), "unit": table.get("unit")})

    def checked(key, result):
        if isinstance(result, Exception):
            result = {"status": "error", "error": f"{type(result).__name__}: {result}"}
        result = _image_result(result)
        if not _ok(result):
            res["unit_errors"].append(_unit_error(key, result))
        return result

    def add_table(result, item_id, slice_name, gold_cells):
        items.append({"id": item_id, "slice": slice_name, "status": result["status"],
                      "error": result.get("error"), "pred_cells": result["pred_cells"] if _ok(result) else [],
                      "gold_cells": gold_cells, "seconds": result.get("seconds", result.get("unit_seconds", 0.0))})

    ko = ctx.get("koocr")
    if ko:
        def koocr_unit(record):
            img = ko["dir"] / record["image"]
            digest = cache(partial(_input_hash, img))
            return ck(f"l2_koocr/{record['id']}", lambda: read_table(img.read_bytes(), "k_t01", 1, [0, 0, 1, 1])
                      if digest() else {"status": "missing_image"}, inputs=digest)

        if ko["records"]:
            log(f"2계층 KoOCR {len(ko['records'])}개")
        for record, result in map_items(koocr_unit, ko["records"]):
            result = checked(f"l2_koocr/{record['id']}", result)
            add_table(result, record["id"], record["slice"], koocr_rows_to_cells(record["truth"]["rows"]))

    syn = ctx.get("synth")
    if syn:
        table_jobs = []
        for item in (x for x in syn["items"] if x["kind"] == "image_table_pdf"):
            pdf = syn["dir"] / item["path"]
            digest = cache(partial(_input_hash, pdf))
            table_jobs.extend((f"l2_synth_table/{item['id']}_p{gold['page']}", pdf, digest, gold) for gold in _golds(item))

        def synthetic_table(job):
            key, pdf, digest, gold = job
            page, bbox = gold["page"], gold.get("table_bbox") or gold.get("image_bbox")
            return ck(key, lambda: read_table(rasterize_region(pdf, page, bbox, dpi=150), "s_t01", page, bbox)
                      if digest() else {"status": "missing_pdf"}, inputs=lambda: [digest(), page, bbox])

        for (key, _, _, gold), result in map_items(synthetic_table, table_jobs):
            result = checked(key, result)
            add_table(result, key, "synth_image_table", gold.get("cells", []))

        def synthetic_chart(item):
            img = syn["dir"] / item["path"]
            digest = cache(partial(_input_hash, img))

            def analyze():
                if not digest():
                    return {"status": "missing_image"}
                fig = ctx["figure_analyzer"].analyze(img.read_bytes(), figure_id=item["id"], page=1, bbox=[0, 0, 1, 1])
                return _image_result({"observations": fig["observations"], "kind": fig["kind"], "review": fig["review"],
                                      "description": (fig.get("description") or {}).get("text")})

            return ck(f"l2_chart/{item['id']}", analyze, inputs=digest)

        for item, result in map_items(synthetic_chart, (x for x in syn["items"] if x["kind"] == "chart_png")):
            result = checked(f"l2_chart/{item['id']}", result)
            charts.append(dict(result, id=item["id"], gold=item["gold"], observations=result["observations"] if _ok(result)
                               else [], description=result.get("description") if _ok(result) else None))

    missing_gold = (ko.get("expected") or 0) if ko and ko.get("unavailable") else 0
    overall, overall_with_failures = _image_table_scores(items, missing_gold=missing_gold) if items or missing_gold else (None, None)
    by_slice, by_slice_with_failures, by_slice_coverage = {}, {}, {}
    for slice_name in sorted({i["slice"] for i in items}):
        group = [i for i in items if i["slice"] == slice_name]
        by_slice[slice_name], by_slice_with_failures[slice_name] = _image_table_scores(group)
        by_slice_coverage[slice_name] = _coverage(i["status"] for i in group)
    ko_coverage = None
    if ko and ko.get("unavailable"):
        ko_coverage = _coverage()
        ko_coverage["planned"] = ko_coverage["missing"] = ko.get("expected")
        res["unit_errors"].append({"unit": "l2_koocr", "status": "missing_input", "error": ko["unavailable"]})
        if missing_gold:
            by_slice["KoOCR"], by_slice_with_failures["KoOCR"] = _image_table_scores([], missing_gold=missing_gold)
    ko_groups = [i for i in items if i["slice"] != "synth_image_table"]
    coverage = _coverage(i["status"] for i in items)
    coverage["planned"] += missing_gold
    coverage["missing"] += missing_gold
    res["image_tables"] = {"overall": overall, "by_slice": by_slice,
                           "with_failures": {"overall": overall_with_failures, "by_slice": by_slice_with_failures},
                           "coverage": coverage, "by_slice_coverage": by_slice_coverage,
                           "koocr_coverage": ko_coverage if ko_coverage is not None else _coverage(i["status"] for i in ko_groups),
                           "koocr_unavailable": ko.get("unavailable") if ko else None,
                           "failed": overall["failed"] if overall else 0}
    successful_charts = [chart for chart in charts if _ok(chart)]
    res["synthetic_charts"] = {"scores": _strip_items(score_charts(successful_charts)) if charts else None,
                               "scores_with_failures": _strip_items(score_charts(charts)) if charts else None,
                               "coverage": _coverage(chart["status"] for chart in charts),
                               "failed": len(charts) - len(successful_charts),
                               "per_chart": [_chart_row(c) for c in charts]}
    if ctx.get("kdtc"):
        res["kdtc"] = _layer2_kdtc(ctx, map_items, checked)
    res["real_figures"] = figure_summary(l1.get("_figures", []))
    _write_json(out_dir / "layer2_items.json", {"image_tables": items, "charts": charts})
    res["_charts"] = charts
    return res


def _layer2_kdtc(ctx, map_items, checked):
    from .kdtc import ask, score

    ck, kt = ctx["ck"], ctx["kdtc"]
    items = kt["items"]
    current = kt.get("current")
    if kt.get("unavailable"):
        checked("l2_kdtc", {"status": "missing_input", "error": kt["unavailable"]})
        coverage = _coverage()
        coverage["planned"] = coverage["missing"] = kt.get("expected")
        return score([]) | {"coverage": coverage, "accuracy_planned": 0.0 if coverage["planned"] else None}

    def run_question(item):
        key = f"l2_kdtc/{item['index']}"
        data = current.get(item["index"]) if current is not None else item
        digest = cache(lambda: _item_digest(data) if data is not None else None)

        def compute():
            if data is None:
                return {"status": "missing_input"}
            if item.get("digest") and digest() != item["digest"]:
                return {"status": "fingerprint_mismatch", "error": "K-DTC 입력 fingerprint 불일치"}
            result = ask(ctx["client"], data, ctx["model"])
            if result.get("error"):
                return dict(result, status="error")
            return result

        return ck(key, compute, inputs=lambda: [item, digest()])

    statuses = []
    successes, slots = [], []
    for item, result in map_items(run_question, items):
        result = checked(f"l2_kdtc/{item['index']}", result)
        statuses.append(result["status"])
        slots.append({"category": item["category"], "pred": result.get("pred") if _ok(result) else None,
                      "correct": bool(_ok(result) and result.get("correct"))})
        if _ok(result):
            successes.append(result)
    successful_scores = score(successes)
    planned_scores = score(slots)
    return successful_scores | {"coverage": _coverage(statuses), "accuracy_planned": planned_scores["accuracy"],
                                 "by_category_planned": planned_scores["by_category"],
                                 "coverage_by_category": {cat: _coverage(status for item, status in zip(items, statuses)
                                                                        if item["category"] == cat)
                                                          for cat in planned_scores["by_category"]}}


def _image_result(result: dict) -> dict:
    """리더가 반환한 응답 실패와 이전 체크포인트의 검토 상태를 함께 처리한다."""
    review = result.get("review") or {}
    reasons = review.get("reasons") or []
    failed = review.get("status") == "repair_rejected" or any(
        reason in ("image_model_failed", "figure_model_failed") for reason in reasons)
    if result.get("status", "ok") == "ok" and failed:
        return dict(result, status="error", error=", ".join(review.get("reasons") or ["repair_rejected"]))
    return result


def _image_table_scores(items: list[dict], *, missing_gold=0) -> tuple[dict, dict]:
    from .scorers.image_layer import numeric_exact, score_image_tables

    successful = [i for i in items if _ok(i)]
    failed = [i for i in items if not _ok(i)]
    scores = _strip_items(score_image_tables(successful)) | {"failed": len(failed) + missing_gold}
    matched = scores["numeric_exact"]["matched"]
    slots = scores["numeric_exact"]["numeric_slots"] + sum(numeric_exact([], i["gold_cells"])["numeric_slots"] for i in failed)
    return scores, {
        "count": len(items) + missing_gold, "failed": len(failed) + missing_gold,
        "teds": scores["teds"] * len(successful) / (len(items) + missing_gold),
        "teds_structure_only": scores["teds_structure_only"] * len(successful) / (len(items) + missing_gold),
        "numeric_exact": {"matched": matched, "numeric_slots": None if missing_gold else slots,
                          "rate": None if missing_gold else (matched / slots if slots else 0.0)},
    }


def _strip_items(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "items"}


def _chart_row(c) -> dict:
    return {"id": c["id"], "status": c["status"], "kind": c.get("kind"), "observations": len(c["observations"]),
            "printed_label": sum(o["origin"] == "printed_label" for o in c["observations"]),
            "axis_estimate": sum(o["origin"] == "axis_estimate" for o in c["observations"]),
            "description": (c.get("description") or "")[:160]}


def figure_summary(figs: list[dict]) -> dict:
    out = {"figures": len(figs), "register_only": 0, "analyzed": 0, "with_description": 0, "failed": 0,
           "observations": {}, "printed_label": 0, "printed_label_verified_in_pdf": 0,
           "printed_label_checkable": 0, "axis_estimate": 0, "description_numbers": 0,
           "description_numbers_not_in_observations": 0, "kinds": {}, "examples": []}
    for f in figs:
        out["kinds"][f["kind"]] = out["kinds"].get(f["kind"], 0) + 1
        if f["source_path"] == "register_only":
            out["register_only"] += 1
            continue
        out["analyzed"] += 1
        if f["review"]["status"] == "repair_rejected":
            out["failed"] += 1
        seen = set()
        for o in f["observations"]:
            out["observations"][o["kind"]] = out["observations"].get(o["kind"], 0) + 1
            if o["origin"] == "printed_label":
                out["printed_label"] += 1
                verified = o.get("verified_in_pdf")
                if verified is not None:
                    out["printed_label_checkable"] += 1
                    out["printed_label_verified_in_pdf"] += int(bool(verified))
            if o["origin"] == "axis_estimate":
                out["axis_estimate"] += 1
            seen.update(_nums(o.get("value") or o.get("text")))
        desc = (f.get("description") or {}).get("text") or ""
        if desc:
            out["with_description"] += 1
            for n in _nums(desc):
                out["description_numbers"] += 1
                out["description_numbers_not_in_observations"] += int(n not in seen)
        if len(out["examples"]) < 8:
            out["examples"].append({"doc_id": f.get("doc_id"), "figure_id": f["figure_id"], "kind": f["kind"],
                                    "observations": [f"{o['kind']}[{o['origin']}]: {o['text']}" for o in f["observations"][:8]],
                                    "description": desc[:200]})
    out["printed_label_mismatched"] = out["printed_label_checkable"] - out["printed_label_verified_in_pdf"]
    out["printed_label_uncheckable"] = out["printed_label"] - out["printed_label_checkable"]
    return out


def _nums(text) -> list[str]:
    return [n for n in numbers_in(text) if not re.fullmatch(r"-?\d", n)]


# ================================================================ 3계층

def layer3(ctx: dict, l1: dict, l2: dict, out_dir: Path) -> dict:
    from .scorers.e2e_layer import Bm25Index, allowed_numbers_from_evidence, recall_at_k, ungrounded_numbers

    res: dict = {"unit_errors": []}
    charts = l2.get("_charts") or []
    if charts:
        corpus_meta, corpus_plain = {}, {}
        for f in l1.get("_figures", []):
            fid = f"{f['doc_id']}:{f['figure_id']}"
            cap = (f.get("caption") or {}).get("text") or ""
            corpus_plain[fid] = cap
            corpus_meta[fid] = " ".join([cap] + [o["text"] for o in f["observations"]]
                                        + [(f.get("description") or {}).get("text") or ""])
        for c in charts:
            caption = c["gold"]["title"]
            corpus_plain[c["id"]] = caption
            corpus_meta[c["id"]] = " ".join([caption] + [o["text"] for o in c["observations"]]
                                            + [c.get("description") or ""])
        idx_meta, idx_plain = Bm25Index(corpus_meta), Bm25Index(corpus_plain)
        rows = []
        for c in charts:
            g = c["gold"]
            title = norm_text(g["title"]).casefold()
            query_terms = []
            for terms in (g.get("legend") or [], reversed(g.get("categories") or []), [g.get("unit")]):
                term = next((term for term in terms if term and norm_text(term).casefold() not in title), None)
                if term:
                    query_terms.append(term)
            q = " ".join(query_terms)
            ev = [{"kind": "observation", "text": o["text"], "value": o.get("value"), "origin": o["origin"],
                   "usable_as_number": o["origin"] == "printed_label"} for o in c["observations"]]
            if c.get("description"):
                ev.append({"kind": "figure_description", "text": c["description"], "usable_as_number": False})
            allowed = allowed_numbers_from_evidence(ev)
            printed = " ".join(str(o["value"]) for o in c["observations"]
                               if o["origin"] == "printed_label" and o.get("value") is not None)
            gold_printed = {v["value"] for v in g.get("printed_values", [])}
            rows.append({"id": c["id"], "query": q,
                         "status": c.get("status", "ok"),
                         "recall5_meta": recall_at_k([i for i, _ in idx_meta.search(q, 5)], [c["id"]], 5),
                         "recall5_plain": recall_at_k([i for i, _ in idx_plain.search(q, 5)], [c["id"]], 5),
                         "answer_numbers_not_in_gold": ungrounded_numbers(printed, _norm_set(gold_printed)),
                         "description_numbers_not_usable": ungrounded_numbers(c.get("description") or "", allowed)})
        completed = [r for r in rows if _ok(r)]
        res["synthetic_charts"] = {
            "queries": len(rows),
            "recall5_with_metadata": round(statistics.mean(r["recall5_meta"] for r in rows), 4),
            "recall5_without_metadata": round(statistics.mean(r["recall5_plain"] for r in rows), 4),
            "coverage": _coverage(r["status"] for r in rows),
            "recall5_successful": {side: round(statistics.mean(r[f"recall5_{key}"] for r in completed), 4)
                                  if completed else None for side, key in (("with_metadata", "meta"), ("without_metadata", "plain"))},
            "recall5_planned": {side: round(sum(r[f"recall5_{key}"] for r in completed) / len(rows), 4)
                               for side, key in (("with_metadata", "meta"), ("without_metadata", "plain"))},
            "printed_numbers_not_in_gold": sum(len(r["answer_numbers_not_in_gold"]) for r in rows),
            "description_numbers_not_usable": sum(len(r["description_numbers_not_usable"]) for r in rows),
            "rows": rows}
    if ctx.get("kopub_plan"):
        res["kopub"] = _layer3_kopub(ctx, out_dir, res["unit_errors"])
    return res


def _layer3_kopub(ctx, out_dir, unit_errors):
    from .kopub import METRICS_VERSION, QUERY_METRICS, run as kopub_run

    plan = ctx["kopub_plan"]
    base = Path(plan["dir"])
    key = "l3_kopub_summary/run"
    planned_count = plan.get("expected", len(plan["questions"]))
    if plan.get("unavailable"):
        unit_errors.append({"unit": key, "status": "missing_input", "error": plan["unavailable"]})
        totals = _coverage()
        totals["planned"] = totals["missing"] = planned_count
        return {"coverage": totals, "queries": 0, "unavailable": plan["unavailable"]}

    source_hashes = cache(partial(_kopub_hashes, base))

    def compute():
        hashes = source_hashes()
        if not all(hashes):
            return {"status": "missing_input", "error": "KoPub 로컬 QA 또는 annotation 누락"}
        if hashes != plan["source_hashes"]:
            return {"status": "fingerprint_mismatch", "error": "KoPub 질문 입력 fingerprint 불일치"}
        result = kopub_run(ctx, per_domain=plan["per_domain"], top_k=plan["top_k"], out_dir=out_dir,
                           log=ctx["log"], base=base, read_only=False)
        failed = len(result.get("unit_errors", []))
        failed_groups = result.get("failed_row_groups", [])
        failed += failed_groups if isinstance(failed_groups, int) else len(failed_groups)
        row_file = out_dir / "layer3_kopub_rows.json"
        if row_file.is_file():
            result["query_results"] = json.loads(row_file.read_text(encoding="utf-8"))
        return dict(result, failed_subtasks=failed)

    record = ctx["ck"](key, compute, inputs=lambda: {
        "source_hashes": source_hashes(), "metrics_version": METRICS_VERSION,
    })
    record = dict(record, recall5_tautology=plan["top_k"] <= 5)
    if not _ok(record):
        unit_errors.append(_unit_error(key, record))
    unit_errors.extend(record.get("unit_errors", []))
    if "query_results" in record:
        return _kopub_query_scores(record, plan["questions"])
    completed = min(record.get("queries", 0), planned_count)
    pending = planned_count - completed
    missing = pending if record.get("status", "").startswith("missing") else 0
    coverage = {"planned": planned_count, "completed": completed, "failed": pending - missing, "missing": missing}
    result = {k: v for k, v in record.items() if k not in ("fingerprint", "unit", "unit_errors")}
    result.setdefault("queries", 0)
    overall = record.get("overall", {})
    by_type = record.get("by_type", {})
    available_metrics = {
        metric for scores in (overall, *by_type.values()) for metric in QUERY_METRICS
        if scores.get(metric) is not None
    }

    def planned_scores(scores, done, planned):
        totals = dict.fromkeys(QUERY_METRICS)
        if not planned:
            return totals
        for metric in available_metrics:
            value = scores.get(metric) if done else 0.0
            if value is not None:
                totals[metric] = round(value * done / planned, 4)
        return totals

    result["coverage"] = coverage
    result["overall_planned"] = planned_scores(overall, completed, planned_count)
    coverage_by_type = {}
    by_type_planned = {}
    for kind in sorted({question["type"] for question in plan["questions"]}):
        count = sum(question["type"] == kind for question in plan["questions"])
        scores = by_type.get(kind, {})
        done = min(scores.get("queries", 0), count)
        absent = count - done if missing else 0
        coverage_by_type[kind] = {"planned": count, "completed": done, "failed": count - done - absent, "missing": absent}
        by_type_planned[kind] = planned_scores(scores, done, count)
    result["coverage_by_type"] = coverage_by_type
    result["by_type_planned"] = by_type_planned
    return result


def _kopub_query_scores(record, questions):
    """계획에 고정한 질문과 저장된 검색 결과를 일대일로 집계한다."""
    from .kopub import QUERY_METRICS

    by_id = {row["qid"]: row for row in record["query_results"]}
    available_metrics = {metric for row in by_id.values() for metric in QUERY_METRICS if row.get(metric) is not None}

    def tally(targets):
        statuses = []
        successful = []
        for target in targets:
            row = by_id.get(target["qid"])
            if row is None:
                statuses.append("missing_result")
            elif row.get("data_mismatch") or row.get("failed_candidate_pages"):
                statuses.append("error")
            elif row.get("missing_text_pages") or row.get("missing_candidate_images"):
                statuses.append("missing_input")
            else:
                statuses.append("ok")
                successful.append(row)
        successful_scores = {}
        planned_scores = {}
        for metric in QUERY_METRICS:
            values = [row.get(metric) for row in successful]
            total = sum(values) if None not in values else None
            successful_scores[metric] = round(total / len(successful), 4) if successful and total is not None else None
            planned_scores[metric] = (round(total / len(targets), 4)
                                      if targets and total is not None and metric in available_metrics else None)
        return _coverage(statuses), successful_scores, planned_scores

    result = {k: v for k, v in record.items() if k not in ("fingerprint", "unit", "unit_errors", "query_results")}
    result["coverage"], result["overall"], result["overall_planned"] = tally(questions)
    typed = {kind: tally([q for q in questions if q["type"] == kind]) for kind in sorted({q["type"] for q in questions})}
    for index, name in enumerate(("coverage_by_type", "by_type", "by_type_planned")):
        result[name] = {kind: values[index] for kind, values in typed.items()}
    return result


def _norm_set(values) -> set[str]:
    out = set()
    for v in values:
        out.update(numbers_in(v))
    return out


# ================================================================ 보고서

def _pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _g(d, *ks):
    for k in ks:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def _image_table_report(results: dict) -> list[str]:
    if not results.get("overall"):
        return []

    def row(name, basis, scores):
        numeric = scores["numeric_exact"]
        exact = (f"{_pct(numeric['rate'])} ({numeric['matched']}/{numeric['numeric_slots']})"
                 if scores["count"] and numeric["numeric_slots"] is not None else "-")
        teds = _f(scores["teds"]) if scores["count"] else "-"
        teds_structure = _f(scores["teds_structure_only"]) if scores["count"] else "-"
        return (f"| {name} | {basis} | {scores['count']} | {scores.get('failed', '-')} | {teds} | {teds_structure} | "
                f"{exact} | {_f(scores.get('text_cer')) if scores['count'] else '-'} | "
                f"{_f(scores.get('seconds'), 1) if scores['count'] else '-'} |")

    lines = ["| 묶음 | 채점 기준 | 표 수 | 실패 | TEDS | TEDS-S | 숫자 칸 일치 | 글자 CER | 표당 초 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    inclusive = results.get("with_failures", {})
    for name, scores, with_failures in [("전체", results["overall"], inclusive.get("overall"))] + [
        (name, scores, inclusive.get("by_slice", {}).get(name)) for name, scores in sorted(results["by_slice"].items())
    ]:
        lines.append(row(name, "성공 항목 기준", scores))
        if with_failures:
            lines.append(row(name, "실패=0점 포함", with_failures))
    return lines + [""]


def _coverage_report(m: dict) -> list[str]:
    l1, l2, l3 = (m.get(f"layer{i}") or {} for i in (1, 2, 3))
    groups = [
        ("공개 PDF 쪽", l1.get("multipage_coverage")),
        ("KDoc PDF", _g(l1, "kdoc", "coverage")),
        ("벡터 차트 PDF 쪽", _g(l1, "synth", "charts_pdf", "coverage")),
        ("이미지 표 채점 목록", _g(l2, "image_tables", "coverage")),
        ("KoOCR", _g(l2, "image_tables", "koocr_coverage")),
        ("합성 차트", _g(l2, "synthetic_charts", "coverage")),
        ("K-DTCBench", _g(l2, "kdtc", "coverage")),
        ("합성 차트 검색 질문", _g(l3, "synthetic_charts", "coverage")),
        ("KoPub 질문", _g(l3, "kopub", "coverage")),
    ]
    groups.extend((f"공개 PDF {doc['id']} 쪽", doc.get("coverage")) for doc in l1.get("multipage", []))
    groups.extend((f"합성 표 {kind} · {label}", score[side].get("coverage"))
                  for kind, score in (_g(l1, "synth", "summary") or {}).items()
                  for side, label in (("planb", "안 B"), ("master_emulation", "master")))
    for category, coverage in ((_g(l2, "image_tables", "by_slice_coverage"), "이미지 표"),
                               (_g(l2, "kdtc", "coverage_by_category"), "K-DTCBench"),
                               (_g(l3, "kopub", "coverage_by_type"), "KoPub")):
        groups.extend((f"{coverage} {name}", counts) for name, counts in (category or {}).items())
    lines = ["| 묶음 | 예정 | 완료 | 실패 | 누락 |", "|---|---:|---:|---:|---:|"]
    for label, counts in groups:
        if counts is not None:
            values = [str(counts[k]) if counts[k] is not None else "확인 불가"
                      for k in ("planned", "completed", "failed", "missing")]
            lines.append("| " + " | ".join([label, *values]) + " |")
    return ["## 예정 대상과 처리 상태\n", *lines, ""] if len(lines) > 2 else []


def write_report(out_dir: Path, m: dict) -> Path:
    L = [f"# 안 B 벤치마크 실행 결과 — `{m['tier']}` ({m['started']} 시작)\n"]
    s = m["vlm_calls"]
    L.append(f"- VLM 모드: **{m['vlm_mode']}** · 모델: `{m['model']}` · Docling {m['docling'].get('docling_version')} "
             f"(OCR {m['docling']['do_ocr']}, TableFormer {m['docling']['table_former_mode']}, cell_matching {m['docling']['do_cell_matching']})")
    L.append(f"- VLM 요청(이번 실행): 라이브 {s['live']} · 캐시 {s['cache']} · 모의 {s['mock']} · dry-run {s['dry_run']} · 오류 {s['errors']}"
             f" · 라이브 누적 {s['live_seconds']}초 · 토큰 입력 {s['prompt_tokens']} / 출력 {s['output_tokens']}")
    if s_total := m.get("vlm_calls_total"):
        L.append(f"- VLM 요청(누적): 라이브 {s_total['live']} · 캐시 {s_total['cache']} · 모의 {s_total['mock']} · "
                 f"dry-run {s_total['dry_run']} · 오류 {s_total['errors']} · 라이브 {s_total['live_seconds']}초"
                 f" · 토큰 입력 {s_total['prompt_tokens']} / 출력 {s_total['output_tokens']}")
    task_errors = [f"`{task}` {counts['errors']}건" for task, counts in sorted(s["by_task"].items()) if counts.get("errors")]
    L.append(f"- VLM 작업별 오류(이번 실행) {s['errors']}건" + (" · " + " · ".join(task_errors) if task_errors else ""))
    L.append(f"- 작업별 요청: `{json.dumps(s['by_task'], ensure_ascii=False)}`")
    ckp = m.get("checkpoints", {})
    L.append(f"- 작업 단위: 새로 계산 {ckp.get('computed')} · 저장분 재사용 {ckp.get('reused')} · 오류 {ckp.get('errors')} · 총 {m.get('seconds_total')}초")
    if m["vlm_mode"].startswith("mock"):
        L.append("- **주의: 모의 응답 실행입니다. VLM이 관여하는 수치(구조 보정·이미지 표·차트·그림)는 의미가 없습니다.**")
    L.append("")
    L.extend(_coverage_report(m))
    l1 = m.get("layer1")
    if l1:
        L.append("## 1계층 — 표 추출·원문 연결\n")
        L.append("비교 기준 **master 방식 재현**: 같은 Docling 결과의 셀 글자를 그대로 쓰고, 셀 bbox·PDF 단어 연결·제목·단위를 "
                 "보관하지 않는 표현(master의 parser_only 표 저장 방식). master의 VLM 재인식 경로는 포함하지 않았다.\n")
        L.append("### 다중 페이지 공개 PDF\n")
        if l1.get("multipage_coverage"):
            L.append("성공 쪽의 산출 표 기준\n")
        L += _l1_table(l1.get("multipage_scores", {}))
        if pair := l1.get("multipage_scores_planned"):
            L.append("예정 전체 기준 점수는 공개 PDF에서 성공 쪽 점수에 완료 쪽 비율을 곱해 계산합니다.\n")
            L.append("| 예정 전체 기준 | 안 B | master 방식 재현 |\n|---|---:|---:|")
            for field, label in (("link_rate", "셀 원문 연결률"), ("value_grounding_rate", "값 근거율"),
                                 ("unit_bbox_rate", "단위 보유율")):
                L.append(f"| {label} | {_pct(pair['planb'][field])} | {_pct(pair['master_emulation'][field])} |")
            L.append("")
        kd = l1.get("kdoc")
        if kd:
            L.append("### KDoc-OCRBench-V2\n")
            count = kd.get("planned_tests")
            L.append(f"- 예정 PDF의 사람 확인 표 테스트 {count if count is not None else '확인 불가'}\n")
            L.append("| 항목 | 안 B | master 방식 재현 |\n|---|---:|---:|")
            pb, ms = kd["planb"], kd["master_emulation"]
            L.append(f"| 표 테스트 통과율 (성공 항목 기준) | {_pct(pb['rate'])} ({pb['passed']}/{pb['tests']}) | {_pct(ms['rate'])} ({ms['passed']}/{ms['tests']}) |")
            if count is not None and kd.get("scores_planned"):
                a, b = (kd["scores_planned"][side] for side in ("planb", "master_emulation"))
                L.append(f"| 표 테스트 통과율 (예정 전체 기준) | {_pct(a['rate'])} ({a['passed']}/{a['tests']}) | "
                         f"{_pct(b['rate'])} ({b['passed']}/{b['tests']}) |")
            L.append(f"| 셀을 못 찾은 테스트 | {pb['cell_not_found']} | {ms['cell_not_found']} |")
            for k in sorted(pb["by_constraint"]):
                a, b = pb["by_constraint"][k], ms["by_constraint"].get(k, {"n": 0, "passed": 0})
                L.append(f"| 제약 `{k}` 통과 | {a['passed']}/{a['n']} | {b['passed']}/{b['n']} |")
            L.append("")
            L += _l1_table({"planb": kd.get("layer_planb"), "master_emulation": kd.get("layer_master_emulation")})
        sy = l1.get("synth")
        if sy:
            names = {"table_pdf": "글자 있는 표 PDF", "image_table_pdf": "표만 그림으로 바꾼 사본(유형 3)",
                     "scan_pdf": "쪽 전체 스캔 사본(유형 6)"}
            for kind, sm in sy["summary"].items():
                L.append(f"### 합성 표 — {names[kind]} (정답 격자 {sm['planb']['tables_total']}개)\n")
                L.append("| 항목 | 안 B | master 방식 재현 |\n|---|---:|---:|")
                L.append(f"| 표 검출 | {sm['planb']['tables_found']}/{sm['planb']['tables_total']} | {sm['master_emulation']['tables_found']}/{sm['master_emulation']['tables_total']} |")
                for k, label in (("value_match_rate", "칸 값 일치율"), ("numeric_match_rate", "숫자 칸 일치율"),
                                 ("header_attribution_rate", "머리글 경로 귀속률")):
                    L.append(f"| {label} | {_pct(sm['planb'].get(k))} | {_pct(sm['master_emulation'].get(k))} |")
                    if k + "_planned" in sm["planb"]:
                        L.append(f"| {label} (예정 전체 기준) | {_pct(sm['planb'].get(k + '_planned'))} | "
                                 f"{_pct(sm['master_emulation'].get(k + '_planned'))} |")
                L.append(f"| 단위 정답 일치 | {_pct(sm['planb_unit_rate'])} | 보관 안 함 |")
                L.append(f"| 제목 정답 포함 | {_pct(sm['planb_title_rate'])} | 보관 안 함 |")
                L.append(f"\n- 안 B 경로 분포: `{json.dumps(sm['planb_source_paths'], ensure_ascii=False)}`\n")
            cp = sy.get("charts_pdf")
            if cp:
                L.append(f"- 벡터 차트 PDF {cp['charts']}쪽: Docling 그림 검출 {cp['figures_detected']}개, 분석 {cp['figures_analyzed']}개, "
                         f"인쇄 숫자 {cp['printed_labels']}개 중 PDF 글자로 확인 {cp['printed_labels_verified_in_pdf']}개\n")
        L.append("### 문서별 처리 요약\n")
        failure_columns = [(key, label) for key, label in (
            ("image_table_failed", "이미지 표 실패"), ("figure_failed", "그림 분석 실패"), ("repair_failed", "구조 보정 실패"),
        ) if any(key in doc["counts"] for doc in l1["multipage"])]
        extra_headers = "".join(f" {label} |" for _, label in failure_columns)
        L.append("| 문서 | 쪽 | 표 | 그림 | 경로 A | 구조 보정 요청/채택/거절 | 경로 B | 그림 분석/등록만 | 영역 오류 | 실패 단위 |"
                 + extra_headers)
        L.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|" + "---:|" * len(failure_columns))
        for d in l1["multipage"]:
            c = d["counts"]
            extra_counts = "".join(f" {c.get(key, '-')} |" for key, _ in failure_columns)
            L.append(f"| {d['id']} | {d['pages']} | {d['tables']} | {d['figures']} | {c.get('pdf_text_tables', 0)} | "
                     f"{c.get('repair_requested', 0)}/{c.get('repair_accepted', 0)}/{c.get('repair_rejected', 0)} | "
                     f"{c.get('path_b_tables', 0)} | {c.get('figure_regions', 0)}/{c.get('register_only', 0)} | {d['errors']} | {len(d['failed_units'])} |"
                     + extra_counts)
        L.append("")
    l2 = m.get("layer2")
    if l2:
        L.append("## 2계층 — 이미지 표·차트\n")
        L += _image_table_report(l2["image_tables"])
        if l2["image_tables"].get("koocr_unavailable"):
            L.append("- KoOCR 인덱스에서 정답 칸 수를 확인하지 못했습니다.\n")
        chart_results = l2.get("synthetic_charts") or {}
        ch = chart_results.get("scores")
        if ch:
            all_charts = chart_results.get("scores_with_failures")
            chart_count = f"{all_charts['count']}개(실패 {chart_results['failed']}개)" if all_charts else f"{ch['count']}개"
            fb = ch["fabrication"]
            L.append(f"### 합성 차트 {chart_count}\n")
            for label, scores in (("성공 항목 기준", ch), ("실패=0점 포함", all_charts)):
                if scores and scores["count"]:
                    ov = scores["observation_f1"]["overall"]
                    numeric = scores["observation_f1"]["by_kind"]["data_label"]
                    L.append(f"- {label} 관찰값 F1 {_f(ov['f1'])} (정밀도 {_f(ov['precision'])}, 재현율 {_f(ov['recall'])}) · "
                             f"인쇄 숫자 라벨 일치 {_pct(numeric['recall'])} ({numeric['tp']}/{numeric['gold']})")
            L.append("- 종류별 F1: " + ", ".join(f"{k} {_f(v.get('f1'))}" for k, v in ch["observation_f1"]["by_kind"].items()))
            L.append(f"- 인쇄 숫자 라벨 {fb['printed_numeric_labels']}개 중 정답에 없는 숫자(지어내기) {fb['fabricated']}개 ({_pct(fb['rate'])}), "
                     f"라벨 없는 계열에 써 넣은 숫자 {fb['fabricated_unlabeled_series']}개, 눈금 추정 {fb['axis_estimates']}개\n")
        kt = l2.get("kdtc")
        if kt:
            L.append(f"### K-DTCBench {kt['items']}문항 (4지선다, 참고치)\n")
            L.append(f"- 정답률 (성공 항목 기준) {_pct(kt['accuracy'])} · " + ", ".join(f"{k} {_pct(v['accuracy'])}({v['items']})" for k, v in kt["by_category"].items())
                     + f" · 형식 오류 {kt['invalid_answers']}\n")
            if "accuracy_planned" in kt:
                L.append(f"- 정답률 (예정 전체 기준) {_pct(kt['accuracy_planned'])}")
                for kind, scores in kt.get("by_category_planned", {}).items():
                    L.append(f"- {kind} 정답률 (예정 전체 기준) {_pct(scores['accuracy'])}")
        rf = l2.get("real_figures")
        if rf and rf["figures"]:
            L.append("### 실제 문서 그림 메타데이터\n")
            L.append(f"- 그림 {rf['figures']}개(분석 {rf['analyzed']}, 등록만 {rf['register_only']}, 분석 실패 {rf['failed']}), 설명 있음 {rf['with_description']}")
            L.append(f"- 관찰값 종류별: `{json.dumps(rf['observations'], ensure_ascii=False)}`")
            verified = rf["printed_label_verified_in_pdf"]
            mismatched = rf.get("printed_label_mismatched", rf["printed_label_checkable"] - verified)
            uncheckable = rf.get("printed_label_uncheckable", rf["printed_label"] - rf["printed_label_checkable"])
            L.append(f"- 인쇄 숫자(printed_label) {rf['printed_label']}개 · PDF 확인됨 {verified}개 · 불일치 {mismatched}개 · "
                     f"확인 불가 {uncheckable}개 · 눈금 추정 {rf['axis_estimate']}개")
            L.append(f"- 설명 속 숫자 {rf['description_numbers']}개 중 관찰값에 없는 숫자 {rf['description_numbers_not_in_observations']}개 (설명은 검색 전용)\n")
            for ex in rf["examples"]:
                L.append(f"- `{ex['doc_id']}:{ex['figure_id']}` ({ex['kind']}) — " + " / ".join(ex["observations"][:5])
                         + (f" — 설명: {ex['description']}" if ex["description"] else ""))
            L.append("")
    l3 = m.get("layer3")
    if l3:
        L.append("## 3계층 — 그림 메타데이터의 검색 효과\n")
        sc = l3.get("synthetic_charts")
        if sc:
            L.append(f"- 합성 차트 질문 {sc['queries']}개(배관 확인): Recall@5 메타데이터 있음 {_pct(sc['recall5_with_metadata'])} / 없음 {_pct(sc['recall5_without_metadata'])}")
            for label, key in (("성공 항목 기준", "recall5_successful"), ("예정 전체 기준", "recall5_planned")):
                if scores := sc.get(key):
                    L.append(f"- Recall@5 ({label}) 메타데이터 있음 {_pct(scores['with_metadata'])} / 없음 {_pct(scores['without_metadata'])}")
            L.append(f"- 인쇄 숫자로 표시된 값 중 정답에 없는 숫자 {sc['printed_numbers_not_in_gold']}개 · 설명 속 숫자 중 답변 근거로 못 쓰는 것 {sc['description_numbers_not_usable']}개\n")
        kp = l3.get("kopub")
        if kp:
            L.append("### SDS KoPub VDR 문서 내 검색\n")
            top_k = kp.get("top_k_candidates")
            if top_k is not None:
                L.append(f"- 후보 상위 {top_k}쪽 · 메타데이터 분석 {kp['analyzed_pages']}쪽")
            for key, title in (("data_mismatch", "질문·문서 불일치"), ("failed_row_groups", "실패 row group"),
                               ("missing_candidate_pages", "누락 후보 쪽"), ("affected_queries", "영향 질문")):
                if key in kp:
                    value = kp[key]
                    L.append(f"- {title} {len(value) if isinstance(value, (list, dict)) else value}")
            if kp.get("recall5_tautology", top_k is not None and top_k <= 5):
                L.append("\n> 후보가 5쪽 이하이면 관찰값 조건의 Recall@5에 후보 안 재정렬 효과가 가려집니다. "
                         "순위 개선은 Recall@1, Recall@3, MRR로 확인하세요.")
            L.append("\n| 채점 기준 | 묶음 | 검색 조건 | 후보 재현율(글자 상위 K) | Recall@1 | Recall@3 | Recall@5 | MRR |"
                     "\n|---|---|---|---:|---:|---:|---:|---:|")
            conditions = (("text", "글자만"), ("obs", "+관찰값"), ("obs_desc", "+관찰값+설명"))
            for label, groups in (("성공 항목 기준", [("전체", kp.get("overall"))] + sorted(kp.get("by_type", {}).items())),
                                  ("예정 전체 기준", [("전체", kp.get("overall_planned"))] + sorted(kp.get("by_type_planned", {}).items()))):
                for name, scores in groups:
                    if scores:
                        candidate_recall = _pct(scores.get("candidate_recall"))
                        for cond, condition_label in conditions:
                            recalls = " | ".join(_pct(scores.get(f"recall{k}_{cond}")) for k in (1, 3, 5))
                            L.append(f"| {label} | {name} | {condition_label} | {candidate_recall} | "
                                     f"{recalls} | {_f(scores.get(f'mrr_{cond}'), 4)} |")
            L.append("")
    errs = m.get("unit_errors") or []
    if errs:
        L.append(f"## 실패·건너뛴 작업 단위 {len(errs)}개\n")
        for e in errs[:40]:
            L.append(f"- `{e['unit']}` — {e.get('status')}: {e.get('error')}")
        L.append("")
    p = out_dir / "report.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def _l1_table(pair) -> list[str]:
    pb, ms = pair.get("planb"), pair.get("master_emulation")
    if not pb:
        return ["(결과 없음)\n"]
    spec = [("표 수", ("tables",), "n"),
            ("글자 있는 셀", ("cell_links", "cells"), "n"),
            ("셀 원문 연결률 (단어 ID+bbox로 PDF와 일치)", ("cell_links", "link_rate"), "p"),
            ("값 근거율 (셀 글자가 같은 쪽 PDF 단어와 일치)", ("cell_links", "value_grounding_rate"), "p"),
            ("숫자 셀 원문 연결률", ("cell_links", "numeric", "link_rate"), "p"),
            ("숫자 셀 값 근거율", ("cell_links", "numeric", "value_grounding_rate"), "p"),
            ("단위 보유율 (글자+bbox)", ("units", "unit_bbox_rate"), "p"),
            ("다른 표 머리글 혼합 (Hard Gate)", ("hard_gate", "mixed_header_violations"), "n"),
            ("VLM을 부른 표 영역 비율", ("vlm_call_ratio",), "p"),
            ("쪽당 처리 초 (Docling 포함)", ("seconds_per_page",), "f")]
    rows = ["| 항목 | 안 B | master 방식 재현 |", "|---|---:|---:|"]
    for label, path, fmt in spec:
        vals = []
        for side in (pb, ms):
            v = _g(side, *path)
            vals.append(_pct(v) if fmt == "p" else (_f(v, 2) if fmt == "f" and v is not None else ("-" if v is None else str(v))))
        if path == ("vlm_call_ratio",):
            vals[1] = "0 (VLM 경로 제외)"
        if path == ("seconds_per_page",):
            vals[1] = "Docling 공유(별도 측정 안 함)"
        rows.append(f"| {label} | {vals[0]} | {vals[1]} |")
    if pb.get("table_regions") is not None:
        target_regions = pb.get("vlm_target_regions", pb["table_regions"])
        rows.append(f"\n- 안 B VLM 대상 영역 {target_regions}개 중 VLM 사용 {pb['table_regions_with_vlm']}개")
    return rows + [""]


# ================================================================ main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="안 B 표·그림 벤치마크 실행기(재개 가능)")
    ap.add_argument("--tier", default="quick", choices=["quick", "standard", "full", "holdout"])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock-vlm", action="store_true", help="모의 응답(네트워크 없음)")
    mode.add_argument("--live-vlm", action="store_true", help="Ollama Cloud 실제 호출(명시적 opt-in)")
    mode.add_argument("--dry-run", action="store_true", help="보낼 요청만 기록")
    ap.add_argument("--layers", default="1,2,3")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None, help="출력 폴더(같은 폴더로 다시 실행하면 이어서 진행)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--think", choices=["off", "on", "default"], default="off", help="Ollama thinking 설정(기본 off)")
    ap.add_argument("--num-predict", type=int, default=16384, help="Ollama 최대 생성 토큰 수(기본 16384)")
    ap.add_argument("--retry-errors", action="store_true", help="실패 또는 부분 실패로 끝난 작업 단위를 다시 계산")
    ap.add_argument("--report-only", action="store_true", help="저장된 단위로 집계·보고서만 다시 만듦(새 계산 없음)")
    ap.add_argument("--concurrency", type=int, default=3, help="1~3계층 VLM 작업 스레드 수(기본 3, 1이면 순차)")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--no-describe", action="store_true")
    ap.add_argument("--only-docs", default=None, help="쉼표로 구분한 문서 id만")
    ap.add_argument("--max-pages-per-doc", type=int, default=None)
    ap.add_argument("--max-kdoc", type=int, default=None)
    ap.add_argument("--max-koocr", type=int, default=None)
    ap.add_argument("--kdtc-per-category", type=int, default=-1, help="-1: 티어 기본값, 0: 끔")
    ap.add_argument("--kopub-per-domain", type=int, default=-1, help="-1: 티어 기본값, 0: 끔")
    ap.add_argument("--kopub-top-k", type=int, default=10)
    ap.add_argument("--no-synth", action="store_true")
    args = ap.parse_args(argv)
    if args.concurrency < 1:
        ap.error("--concurrency는 1 이상이어야 합니다.")

    from .extract_docling import DoclingSettings
    from .figures import VlmFigureAnalyzer
    from .path_b import VlmImageTableReader

    mode_name = "mock" if args.mock_vlm else ("live" if args.live_vlm else ("dry_run" if args.dry_run else "cache_only"))
    out_dir = (Path(args.out) if args.out else BENCH_DIR / "runs" / f"{args.tier}_{mode_name}").resolve()
    plan_path = out_dir / "run_plan.json"
    if args.report_only and not plan_path.is_file():
        ap.error(f"--report-only에 최초 실행의 run_plan.json이 필요합니다: {plan_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "progress.log"
    log_lock = Lock()

    def log(msg):
        line = f"{datetime.now():%H:%M:%S} {msg}"
        with log_lock:
            print(line, flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    docling_settings = DoclingSettings()
    selection = {name: getattr(args, name) for name in (
        "tier", "layers", "only_docs", "max_pages_per_doc", "max_kdoc", "max_koocr",
        "kdtc_per_category", "kopub_per_domain", "kopub_top_k", "no_synth",
    )}
    settings = {"model": args.model, "mode": mode_name, "repair": not args.no_repair,
                "describe": not args.no_describe, "docling": docling_settings.as_dict()}
    if not args.report_only:
        from . import figures, kdtc, path_b, repair_structure

        prompts = [
            kdtc.PROMPT,
            repair_structure.PROMPT, repair_structure._WORD_LIST_PROMPT,
            path_b._PROMPT, path_b._CONTEXT_PROMPT,
            figures._OBSERVATIONS_PROMPT, figures._DESCRIPTION_PROMPT,
            figures._CONTEXT_PROMPT, figures._PDF_WORDS_PROMPT,
        ]
        settings["prompt_digest"] = sha256_bytes(canonical_json(prompts).encode("utf-8"))
    if not args.mock_vlm:
        cache_dir = Path(args.cache_dir) if args.cache_dir else BENCH_DIR / "cache" / "vlm"
        settings.update(cache_dir=str(cache_dir.resolve()), timeout=args.timeout, max_retries=args.max_retries,
                        **_cloud_generation_options(args))
    if plan_path.exists():
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            ap.error(f"run_plan.json 읽기 실패: {exc}")
        if not isinstance(plan, dict) or plan.get("version") != PLAN_VERSION:
            ap.error("지원하지 않는 run_plan.json 버전입니다.")
        if not args.report_only:
            if plan["settings"].get("prompt_digest") != settings["prompt_digest"]:
                ap.error("기존 run_plan.json의 VLM 프롬프트 해시가 없거나 현재와 다릅니다. 새 --out 경로를 지정하세요.")
            if plan["settings"] != settings or plan["selection"] != selection:
                ap.error("기존 run_plan.json의 설정과 다릅니다. 같은 설정 또는 새 --out을 사용하세요.")
    else:
        try:
            layers = sorted({int(x) for x in args.layers.split(",") if x.strip()})
        except ValueError:
            ap.error("--layers에는 1,2,3 중 실행할 계층을 지정하세요.")
        if not layers or not set(layers) <= {1, 2, 3}:
            ap.error("--layers에는 1,2,3 중 실행할 계층을 지정하세요.")
        plan = _make_run_plan(args, selection, settings, layers)
        _write_json(plan_path, plan)

    original = plan["settings"]
    ck_settings = {"settings": original, "run_plan": sha256_bytes(canonical_json(plan).encode("utf-8"))}
    ck = Checkpoints(out_dir / "units", retry_errors=args.retry_errors, read_only=args.report_only,
                     settings=ck_settings, log=log, fingerprint_log=out_dir / "unit_fingerprints.jsonl")
    stats = CallStats()
    client = None if args.report_only else make_client(args, out_dir, stats)[0]
    if not args.report_only:
        (out_dir / "docs").mkdir(exist_ok=True)
    ctx = {"client": client, "model": original["model"], "no_repair": not original["repair"],
           "ck": ck, "checkpoint": ck, "log": log, "pmap": partial(pmap, concurrency=args.concurrency),
           "docling_settings": docling_settings,
           "image_reader": VlmImageTableReader(client, model=original["model"]),
           "figure_analyzer": VlmFigureAnalyzer(client, model=original["model"], describe=original["describe"]),
           "local_path": lambda d: Path(d["path"]), "pages_for": lambda d: d["pages"],
           "kopub_plan": plan["kopub"]}
    for name in ("kdoc", "koocr", "synth", "kdtc"):
        dataset = plan[name]
        ctx[name] = dict(dataset, dir=Path(dataset["dir"])) if dataset and dataset.get("dir") else dataset
    if not args.report_only and ctx["kdtc"] and not ctx["kdtc"].get("unavailable"):
        ctx["kdtc"] = dict(ctx["kdtc"], current=_current_kdtc(ctx["kdtc"]["path"]))

    metrics = {"started": plan["started"], "tier": plan["selection"]["tier"], "vlm_mode": original["mode"],
               "model": original["model"], "docling": original["docling"], "layers": plan["layers"],
               "plan": _plan_counts(plan), "report_only": args.report_only}
    log(f"시작: {json.dumps(metrics['plan'], ensure_ascii=False)} → {out_dir}")
    t0 = time.time()
    try:
        l1 = layer1(ctx, plan["documents"], out_dir)
        l2 = layer2(ctx, l1, out_dir) if set(plan["layers"]) & {2, 3} else {}
        if 1 in plan["layers"]:
            metrics["layer1"] = {k: v for k, v in l1.items() if not k.startswith("_")}
        if 2 in plan["layers"]:
            metrics["layer2"] = {k: v for k, v in l2.items() if not k.startswith("_")}
        l3 = layer3(ctx, l1, l2, out_dir) if 3 in plan["layers"] else {}
        if 3 in plan["layers"]:
            metrics["layer3"] = {k: v for k, v in l3.items() if k != "unit_errors"}
        metrics["unit_errors"] = l1.get("unit_errors", []) + l2.get("unit_errors", []) + l3.get("unit_errors", [])
    finally:
        metrics["vlm_calls"] = stats.as_dict()
        metrics["vlm_calls_total"] = _vlm_stats_total(out_dir, metrics["vlm_calls"], read_only=args.report_only)
    metrics["seconds_total"] = round(time.time() - t0, 1)
    metrics["checkpoints"] = ck.stats
    _write_json(out_dir / "metrics.json", metrics, indent=1)
    report = write_report(out_dir, metrics)
    log(f"완료: {report} · VLM {json.dumps(metrics['vlm_calls'], ensure_ascii=False)[:300]}")
    return 0


def _vlm_stats_total(out_dir, current, *, read_only):
    path = out_dir / "vlm_stats_total.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if read_only:
        return saved or current
    total = {key: saved.get(key, 0) + value for key, value in current.items() if key != "by_task"}
    by_task = {task: dict(counts) for task, counts in saved.get("by_task", {}).items()}
    for task, counts in current["by_task"].items():
        slot = by_task.setdefault(task, {})
        for key, value in counts.items():
            slot[key] = slot.get(key, 0) + value
    total["by_task"] = by_task
    _write_json(path, total, indent=1)
    return total


def _make_run_plan(args, selection, settings, layers):
    """첫 실행의 평가 대상과 판정에 필요한 인덱스 데이터를 고정한다."""
    from .corpus_manifest import dataset_files, documents_for_tier, load_manifest, local_path, pages_for_tier

    manifest = load_manifest()
    docs = documents_for_tier(manifest, args.tier)
    if args.only_docs:
        keep = {name.strip() for name in args.only_docs.split(",")}
        docs = [d for d in docs if d["id"] in keep]
    documents = [{"id": d["id"], "url": d.get("url"), "path": str(local_path(d).resolve()),
                  "pages": pages_for_tier(d, args.tier)[:args.max_pages_per_doc]} for d in docs]
    tier = TIER_DEFAULTS[args.tier]
    kdtc_n = tier["kdtc"] if args.kdtc_per_category < 0 else args.kdtc_per_category
    kopub_n = tier["kopub"] if args.kopub_per_domain < 0 else args.kopub_per_domain
    datasets = {
        "kdoc": _load_kdoc(manifest, args, dataset_files),
        "koocr": _load_koocr(manifest, args, dataset_files) if set(layers) & {2, 3} else None,
        "kdtc": _load_kdtc(kdtc_n) if set(layers) & {2, 3} else None,
        "synth": None if args.no_synth else _load_synth(),
        "kopub": _load_kopub(kopub_n, args.kopub_top_k) if 3 in layers else None,
    }
    for data in datasets.values():
        if data and "dir" in data:
            data["dir"] = str(Path(data["dir"]).resolve())
    return {"version": PLAN_VERSION, "started": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "selection": selection, "settings": settings, "layers": layers, "documents": documents, **datasets}


def _plan_counts(plan):
    kdoc, koocr, kdtc, kopub = (plan[k] or {} for k in ("kdoc", "koocr", "kdtc", "kopub"))
    synthetic = (plan.get("synth") or {}).get("items", [])
    return {"documents": len(plan["documents"]), "pages": sum(len(d["pages"]) for d in plan["documents"]),
            "kdoc_pdfs": kdoc.get("expected", len(kdoc.get("pdfs", []))),
            "kdoc_tests": None if kdoc.get("tests_unavailable") else len(kdoc.get("tests", [])),
            "koocr_images": koocr.get("expected", len(koocr.get("records", []))),
            "kdtc_items": kdtc.get("expected", len(kdtc.get("items", []))),
            "synthetic_pdf_pages": sum(len(_golds(item)) for item in synthetic if item["kind"].endswith("_pdf")),
            "synthetic_chart_images": sum(item["kind"] == "chart_png" for item in synthetic),
            "kopub_questions": kopub.get("expected", len(kopub.get("questions", [])))}


def _read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _dataset_rule(manifest, dataset_id, tier):
    return next((data["files"].get(tier, {}) for data in manifest["datasets"] if data["id"] == dataset_id), {})


def _full_dataset_count(manifest, dataset_id):
    revision = next((d["revision"] for d in manifest["datasets"] if d["id"] == dataset_id), None)
    return FULL_DATASET_COUNTS.get(revision)


def _load_kdoc(manifest, args, dataset_files):
    if TIER_DEFAULTS[args.tier]["kdoc"] == 0 or args.max_kdoc == 0:
        return None
    base = BENCH_DIR / "datasets" / "kdoc_ocrbench_v2"
    try:
        files = dataset_files(manifest, "kdoc_ocrbench_v2", args.tier, index_dir=base)
    except (OSError, ValueError, KeyError) as exc:
        rule = _dataset_rule(manifest, "kdoc_ocrbench_v2", args.tier)
        expected = rule.get("sample") if isinstance(rule, dict) else None
        if args.tier == "full":
            expected = _full_dataset_count(manifest, "kdoc_ocrbench_v2")
        if expected is not None and args.max_kdoc is not None:
            expected = min(args.max_kdoc, expected)
        return {"dir": base, "pdfs": [], "tests": [], "unavailable": str(exc), "tests_unavailable": str(exc),
                "expected": expected}
    pdfs = [f.split("/", 1)[1] for f in files if f.startswith("pdfs/")][:args.max_kdoc]
    names = set(pdfs)
    try:
        tests = [row for row in _read_jsonl(base / "tables.jsonl") if row["pdf"] in names and row.get("type") == "table"]
    except (OSError, ValueError, KeyError) as exc:
        return {"dir": base, "pdfs": pdfs, "tests": [], "tests_unavailable": str(exc)}
    return {"dir": base, "pdfs": pdfs, "tests": tests}


def _load_koocr(manifest, args, dataset_files):
    if TIER_DEFAULTS[args.tier]["koocr"] == 0 or args.max_koocr == 0:
        return None
    base = BENCH_DIR / "datasets" / "koocr_bench_v2"
    try:
        files = set(dataset_files(manifest, "koocr_bench_v2", args.tier, index_dir=base))
        records = [{"id": row["id"], "image": row["image"], "slice": row["slice"], "truth": row["truth"]}
                   for row in _read_jsonl(base / "manifest.jsonl")
                   if row["image"] in files and row["truth"].get("type") == "table_grid"]
    except (OSError, ValueError, KeyError) as exc:
        rule = _dataset_rule(manifest, "koocr_bench_v2", args.tier)
        rule = rule if isinstance(rule, dict) else {}
        ids = rule.get("ids", [])[:args.max_koocr]
        expected = len(ids) if ids else None
        if rule.get("slices"):
            expected = len(rule["slices"]) * rule["per_slice"]
        if args.tier == "full":
            expected = _full_dataset_count(manifest, "koocr_bench_v2")
        if expected is not None and args.max_koocr is not None:
            expected = min(expected, args.max_koocr)
        return {"dir": base, "records": [], "unavailable": str(exc), "expected": expected, "ids": ids}
    return {"dir": base, "records": records[:args.max_koocr]}


def _item_digest(item):
    return sha256_bytes(canonical_json(item).encode("utf-8"))


def _current_kdtc(path):
    from .kdtc import load_items

    try:
        return {item["index"]: item for item in load_items(Path(path))}
    except (OSError, ValueError):
        return {}


def _load_kdtc(per_category):
    from .kdtc import select

    if per_category == 0:
        return None
    tsv = BENCH_DIR / "datasets" / "k_dtcbench" / "K-DTCBench.tsv"
    current = _current_kdtc(tsv)
    if not current:
        expected = 3 * (80 if per_category is None else min(80, per_category))
        return {"items": [], "expected": expected, "unavailable": f"K-DTC 입력을 읽지 못함: {tsv}"}
    return {"path": str(tsv.resolve()), "items": [
        {"index": item["index"], "category": item["category"], "digest": _item_digest(item)}
        for item in select(list(current.values()), per_category)
    ]}


def _kopub_hashes(base):
    return [_input_hash(base / filename) for filename in ("SDS-KoPub-QA.parquet", "SDS-KoPub-annotations.parquet")]


def _load_kopub(per_domain, top_k):
    from .kopub import load_qa, select_queries

    if per_domain == 0:
        return None
    base = BENCH_DIR / "datasets" / "sds_kopub_vdr"
    plan = {"dir": base, "per_domain": per_domain, "top_k": top_k, "questions": []}
    try:
        hashes = _kopub_hashes(base)
        qa, _ = load_qa(base)
        questions = [{key: row[key] for key in ("qid", "type", "domain")} for row in select_queries(qa, per_domain)]
    except (OSError, ValueError, KeyError, ImportError) as exc:
        expected = 6 * (100 if per_domain is None else min(per_domain, 100))
        return dict(plan, expected=expected, unavailable=str(exc))
    return dict(plan, questions=questions, source_hashes=hashes)


def _load_synth(*, read_only=False):
    from . import synth

    d = BENCH_DIR / "synth"
    manifest_path = d / "synth_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            current = getattr(synth, "SYNTH_GENERATOR_VERSION", None)
            version_ok = current is None or manifest.get("generator_version") == current
            if version_ok and (read_only or all((d / item["path"]).is_file() for item in manifest["items"])):
                return {"dir": d, "items": manifest["items"], "generator_version": manifest.get("generator_version")}
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if read_only:
        return None
    manifest = synth.build_synth_set(d)
    return {"dir": d, "items": manifest["items"], "generator_version": manifest.get("generator_version")}


if __name__ == "__main__":
    sys.exit(main())
