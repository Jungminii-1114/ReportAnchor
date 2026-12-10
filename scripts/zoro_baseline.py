"""Measure the Zoro-1 pilot against a running local model (no ReportAnchor server, no document changes).

1. Decision support: the code-checked budget cases built by `decision_support.candidates`, the exact state and
   question production sends, repeated to measure latency and stability. There are no reference labels yet, so
   the choice distribution is recorded; constraint violations must be 0. Single-candidate cases skip the model.
2. VLM review: (a) the real NW audit flags of an existing NW output (how many regions the pilot would score),
   (b) a stress run on real table crops with an injected boundary flag, once per image pixel budget, in a
   temporary copy of the output. The NW output itself is never written.

    REPORTANCHOR_ZORO_URL=http://127.0.0.1:30001 REPORTANCHOR_ZORO_MODEL=trillionlabs/Zoro-1 \\
    REPORTANCHOR_ZORO_REVISION=<snapshot> python scripts/zoro_baseline.py --pdf kistep.pdf --nw-output <dir> \\
      --out docs/zoro-baseline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "prototype" / "backend"), str(ROOT / "scripts")]

from rag.llm.zoro import MAX_STATE_TOKENS, ZoroClient, ZoroError  # noqa: E402
from reportanchor import decision_support as ds  # noqa: E402
import zoro_decide as zd  # noqa: E402
from zoro_shadow import FILENAME, TABLE_FLAGS, evaluate  # noqa: E402

# KISTEP 2025 사업계획서 p.109, 코드와 원문 인용으로 확인된 값(백만원)
AMOUNTS = {2024: Decimal("4532"), 2025: Decimal("4566")}
# p.109 지출계획 표의 같은 줄에 적힌 증가 사유(find_stated_reason으로 확인한 블록 b0019의 부분 문자열)
REASON = ds.StatedReason("신규인력(5명) 복리후생비 및 공공요금 등 증액", 109, "doc_0530d100e08517b6:p0109:b0019", 23, 49)
# 측정할 금액 조건(상한 이하·미만, 하한 이상). 경계값(같은 금액)을 포함한다.
CASES = [(Decimal("4500"), "<="), (Decimal("4532"), "<="), (Decimal("4550"), "<="), (Decimal("4566"), "<"),
         (Decimal("4566"), "<="), (Decimal("4580"), "<="), (Decimal("5000"), "<="), (Decimal("4550"), ">="),
         (Decimal("4600"), ">="), (Decimal("4520"), ">=")]
# 정답 라벨은 아직 없다(팀이 상황별 허용 범위로 확정). 이 측정은 모델의 선택 분포·안정성·지연·위반만 기록한다.
STRESS_PAGES = (109, 111, 112, 114, 115)
STRESS_FLAG = "table_source_cell_boundary_requires_review"


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def decision_cases(client: ZoroClient, repeats: int, reason: ds.StatedReason | None = REASON) -> dict:
    rows, latencies = [], []
    for limit, operator in CASES:
        request = ds.BudgetRequest("경상운영비", (2024, 2025), limit, "백만원", operator)
        options = ds.candidates(AMOUNTS, request, reason)
        allowed = options.allowed
        eligible = [s["id"] for s in options.scenarios if s["eligible"]]
        state = zd.model_state(request, options)
        runs = []
        for _ in range(1 if len(allowed) <= 1 else repeats):  # 후보가 하나면 모델을 부르지 않는다
            started = time.perf_counter()
            try:
                decision = zd.decide(client, state, allowed)
                runs.append({"action": decision.action, "decided_by": decision.decided_by,
                             "probabilities": decision.probabilities, "input_tokens": decision.input_tokens,
                             "low_confidence": decision.low_confidence,
                             "ms": round((time.perf_counter() - started) * 1000)})
            except ZoroError as exc:
                runs.append({"error": str(exc), "ms": round((time.perf_counter() - started) * 1000)})
        ok = [run for run in runs if "action" in run]
        latencies += [run["ms"] for run in ok if run["decided_by"] == "model"]
        actions = sorted({run["action"] or "-" for run in ok})
        first = ok[0] if ok else {}
        rows.append({
            "bound": f"{limit} {operator}", "offered": list(allowed), "eligible": eligible, "focus": options.focus,
            "actions": actions, "stable": len(actions) == 1,
            "violation": any(a not in allowed for a in actions if a != "-"),
            "message": ds.next_step(first.get("action"), options, request) if ok else None,
            "probabilities": first.get("probabilities"), "input_tokens": first.get("input_tokens"),
            "decided_by": first.get("decided_by"), "low_confidence": any(run["low_confidence"] for run in ok),
            "errors": len(runs) - len(ok),
        })
    return {"change_reason": reason.text if reason else None, "cases": rows, "latency_ms": {"p50": percentile(latencies, 0.5), "p95": percentile(latencies, 0.95),
                                          "n": len(latencies)},
            "violations": sum(r["violation"] for r in rows),
            "model_calls": sum(r["decided_by"] == "model" for r in rows),
            "low_confidence": sum(r["low_confidence"] for r in rows),
            "unstable": sum(not r["stable"] for r in rows)}


def real_flags(nw_output: Path) -> dict:
    extraction = json.loads((nw_output / "document_result.json").read_text(encoding="utf-8"))
    tables = flagged = 0
    codes: dict[str, int] = {}
    for page in extraction.get("pages", []):
        for region in page.get("selection", {}).get("regions", []):
            flags = ((region.get("vlm") or {}).get("quality_audit") or {}).get("flags", [])
            for flag in flags:
                codes[flag.get("code")] = codes.get(flag.get("code"), 0) + 1
            if region.get("kind") == "table":
                tables += 1
                flagged += any(flag.get("code") in TABLE_FLAGS for flag in flags)
    return {"table_regions": tables, "flagged_table_regions": flagged, "audit_flag_codes": codes}


def stress(pdf: Path, nw_output: Path, client: ZoroClient, pixel_budgets: list[int]) -> list[dict]:
    extraction = json.loads((nw_output / "document_result.json").read_text(encoding="utf-8"))
    version = extraction["document"]["sha256"]
    results = []
    for pixels in pixel_budgets:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            pages = []
            for page in extraction["pages"]:
                if page["pdf_page"] not in STRESS_PAGES:
                    continue
                regions = []
                for region in page["selection"]["regions"]:
                    if region.get("kind") != "table" or not region.get("crop_path"):
                        continue
                    target = copy / region["crop_path"]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(nw_output / region["crop_path"], target)
                    vlm = {**(region.get("vlm") or {}), "quality_audit": {"version": "baseline-injected", "flags": [
                        {"code": STRESS_FLAG, "detail": "baseline stress: injected, not reported by NW"}]}}
                    regions.append({**region, "vlm": vlm})
                pages.append({**page, "selection": {**page["selection"], "regions": regions}})
            (copy / "document_result.json").write_text(json.dumps(
                {"document": extraction["document"], "pages": pages}, ensure_ascii=False), encoding="utf-8")
            report = evaluate(pdf, copy, version, _with_pixels(client, pixels), max_calls=20)
            for record in report["regions"]:
                results.append({"max_image_pixels": pixels, **{k: record.get(k) for k in (
                    "page", "region_id", "status", "action", "probabilities", "input_tokens", "image_size",
                    "elapsed_ms", "reason")}})
            assert (copy / FILENAME).is_file()
    return results


def _with_pixels(client: ZoroClient, pixels: int) -> ZoroClient:
    clone = ZoroClient.__new__(ZoroClient)
    clone.__dict__.update(client.__dict__)
    clone.max_image_pixels = pixels
    return clone


def markdown(report: dict) -> str:
    d = report["decision"]
    lines = [
        "# Zoro-1 파일럿 기준선 측정", "",
        f"- 측정 시각: {report['measured_at']} · 모델 `{report['model']}` · 리비전 `{report['revision']}` · 서버 `{report['server']}`",
        f"- PDF SHA-256: `{report['pdf_sha256']}`",
        "- 후보는 '다음에 확인할 정보'(초점은 코드가 정함). 정답 라벨은 아직 없어 선택 분포만 기록한다.", "",
        "## 의사결정 지원", "",
        f"- 문서 문맥: 변동 사유 " + (f"‘{d['change_reason']}’ (p.109)" if d.get("change_reason") else "미사용"),
        f"- 제약 위반 {d['violations']} · 반복 간 불일치 {d['unstable']}",
        f"- 모델 호출 사례 {d['model_calls']}/{len(d['cases'])}(나머지는 후보 1개라 코드 규칙으로 결정) · "
        f"약한 판단 {d['low_confidence']} (최고 확률 < {zd.LOW_CONFIDENCE_TOP} 또는 1·2위 차 < {zd.LOW_CONFIDENCE_MARGIN})",
        f"- 지연(왕복, 모델 호출만) p50 {d['latency_ms']['p50']} ms · p95 {d['latency_ms']['p95']} ms · n={d['latency_ms']['n']}", "",
        "| 조건 | 통과 가정 | 초점 | 후보 | 결정 | 선택 | 확률 | 약한 판단 | 입력 토큰 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in d["cases"]:
        probs = ", ".join(f"{k} {v:.2f}" for k, v in (c["probabilities"] or {}).items())
        lines.append(f"| {c['bound']} | {', '.join(c['eligible']) or '없음'} | {c['focus']} | "
                     f"{', '.join(c['offered']) or '없음'} | {c['decided_by']} | {', '.join(c['actions'])} | {probs or '-'} | "
                     f"{'예' if c['low_confidence'] else ''} | {c['input_tokens'] or '-'} |")
    v = report["vlm"]
    lines += ["", "## VLM 내부 평가", "",
              f"- 실제 NW 감사: 표 영역 {v['real']['table_regions']}개 중 허용 플래그가 있는 영역 {v['real']['flagged_table_regions']}개"
              f" → 실제 호출 {v['real']['flagged_table_regions']}건. 감사 코드 {v['real']['audit_flag_codes'] or '없음'}",
              "- 부하 측정: 실제 표 crop에 경계 플래그를 **주입**해 화소 한도별로 실행(결과의 정확도 평가는 아님)", "",
              "| 화소 한도 | 쪽 | 영역 | 상태 | 조치 | 확률 | 입력 토큰 | crop 크기 | ms |", "|---|---|---|---|---|---|---|---|---|"]
    for r in v["stress"]:
        probs = ", ".join(f"{k} {val:.2f}" for k, val in (r["probabilities"] or {}).items())
        lines.append(f"| {r['max_image_pixels']} | {r['page']} | {r['region_id']} | {r['status']} | {r['action']} | "
                     f"{probs} | {r['input_tokens']} | {r['image_size']} | {r['elapsed_ms']} |")
    lines += ["", "### 사용자 안내 문장", ""] + [f"- **{c['bound']}** {c['message']}" for c in d["cases"]]
    lines += ["", f"state 한도 {MAX_STATE_TOKENS}토큰. 이 서버의 입력 토큰은 자르기 전 길이(이미지 포함)다."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--nw-output", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Output path prefix (.json and .md are written)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pixels", type=int, nargs="+", default=[448 * 448, 896 * 896])
    parser.add_argument("--no-reason", action="store_true", help="Measure without the document change reason")
    args = parser.parse_args()
    client = ZoroClient.from_env()
    if client is None:
        parser.error("Set REPORTANCHOR_ZORO_URL, REPORTANCHOR_ZORO_MODEL and REPORTANCHOR_ZORO_REVISION")
    with args.pdf.open("rb") as source:
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    report = {"measured_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "model": client.model, "revision": client.revision,
              "server": client.endpoint, "pdf_sha256": sha,
              "decision": decision_cases(client, args.repeats, None if args.no_reason else REASON),
              "vlm": {"real": real_flags(args.nw_output), "stress": stress(args.pdf, args.nw_output, client, args.pixels)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.out.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"model_calls": report["decision"]["model_calls"], "violations": report["decision"]["violations"],
                      "latency_ms": report["decision"]["latency_ms"], "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
