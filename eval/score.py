"""저장된 실행 결과(eval/runs/<id>)와 라벨로 지표 표를 만든다. 엔진·모델을 다시 부르지 않는다.

    python eval/score.py all eval/runs/<id>             # 있는 실험을 모두 채점 → report.md, scores.json
    python eval/score.py claim-sheet eval/runs/<id>     # 실험 03: 주장 라벨링 시트(CSV) 만들기
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness.common import (EVAL_DIR, LABEL_FILES, EvalParser, check_run_identity, display_path, doc_versions,  # noqa: E402
                            manifest_entries, norm, read_jsonl, sha256_file)
from harness.metrics import (SCORER_VERSION, VERDICTS_T02, VERDICTS_T04, claim_rows,  # noqa: E402
                             evidence_group_recall, score_agent, score_controlled_claim, score_retrieval,
                             score_table_cell)
from harness.stats import (bootstrap_ci, fmt, macro_f1, mcnemar_exact, mean_sd, percentile, rate,  # noqa: E402
                           wilson_ci)
from harness.visuals import result_pages, score_visuals, visual_targets  # noqa: E402

SHEET = "exp03_claim_sheet.csv"


def _arms(run_dir: Path, prefix: str) -> dict[str, list[dict]]:
    return {path.stem.split("__", 1)[1]: read_jsonl(path) for path in sorted(run_dir.glob(f"{prefix}__*.jsonl"))}


def _result_doc_ids(run_dir, table_arms, questions, pairs, docs, *, strict):
    """업로드 목록 대신 실제로 저장한 결과에서 문서 키를 모은다."""
    present = {row["doc"] for rows in table_arms.values() for row in rows}
    for prefix in ("exp02_retrieval", "exp03_claims", "exp04_agent", "oracle"):
        for path in run_dir.glob(f"{prefix}__*.jsonl"):
            for row in read_jsonl(path):
                if "doc" in row:
                    present.add(row["doc"])
                elif "documents" in row:
                    present.update(row["documents"].values())
                elif "doc_ids" in row:
                    present.update(row["doc_ids"])
                elif row.get("qid") in questions:
                    present.update(questions[row["qid"]].get("doc_ids") or [])
                elif row.get("pid") in pairs:
                    present.add(pairs[row["pid"]]["doc"])
    unknown = present - docs.keys()
    if strict and unknown:
        sys.exit("실행 결과에 요청한 문서 목록에 없는 키가 있습니다: " + ", ".join(sorted(unknown)))
    return [key for key in docs if key in present] + sorted(unknown)


def _by_question(rows: list[dict], key="qid") -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return grouped


def _rate_ci(rows: list[dict], predicate, key="qid") -> tuple:
    value = rate(rows, predicate)
    return value, bootstrap_ci(_by_question(rows, key), lambda sample: rate(sample, predicate))


def _count_ci(rows: list[dict], predicate) -> str:
    """성공 수/전체와 Wilson 95% 구간. 반복이 있으면 질문 단위 bootstrap이 기본이고, 이것은 참고용이다."""
    hits = sum(1 for row in rows if predicate(row))
    return f"{hits}/{len(rows)}, Wilson {fmt(hits / len(rows) if rows else None, wilson_ci(hits, len(rows)))}"


def _label_warnings(run_dir: Path, args) -> list[str]:
    path = run_dir / "meta.json"
    if not path.exists():
        return ["meta.json이 없습니다. 실행 조건을 확인할 수 없습니다."]
    warnings = []
    current = {name: getattr(args, name) for name in LABEL_FILES}
    for run in json.loads(path.read_text(encoding="utf-8"))["runs"]:
        for name, label in (run.get("labels") or {}).items():
            file = current.get(name)
            if file and Path(file).exists() and sha256_file(file) != label["sha256"]:
                warnings.append(f"{run['experiment']}/{run.get('name')}: 실행 뒤 {name} 라벨이 바뀌었습니다. "
                                "라벨을 고친 뒤에는 다시 실행하거나, 바뀐 이유를 보고서에 적으세요.")
    return sorted(set(warnings))


# ---------------------------------------------------------------- 실험 02
def score_exp02(run_dir: Path, questions: dict[str, dict], docs=EVAL_DIR / "docs.json") -> tuple[list[str], dict]:
    lines, out = [], {}
    versions = doc_versions(docs)
    for name, rows in _arms(run_dir, "exp02_retrieval").items():
        section, data = _score_exp02_one(name, rows, questions, versions)
        lines += section
        out[name] = data
    return lines, out


def _score_exp02_one(name: str, rows: list[dict], questions: dict[str, dict], versions: dict) -> tuple[list[str], dict]:
    scored = [score_retrieval(questions[row["qid"]], row["trace"], row.get("top_k", 5), versions)
              for row in rows if row["qid"] in questions and questions[row["qid"]].get("answerable", "yes") == "yes"]
    k = rows[0].get("top_k", 5) if rows else 5
    lines = [f"## 실험 02. 검색과 재검색 — 엔진 {name} (n={len(scored)}, top_k={k})", "",
             "Hit@k: 상위 k개에 필수 근거가 하나라도 있는 질문 비율(예전 표의 Recall@k). "
             "Evidence Recall@k: 필수 근거 중 상위 k개에서 찾은 비율의 평균. 후보 문서가 정답 문서와 달라도 맞힌 것으로 세지 않는다.", "",
             "| 비교군 | Hit@1 | Hit@3 | Hit@5 | Evidence Recall@5 | MRR | 필수 근거 확보율 | 후보→문맥 손실 근거 수 |",
             "|---|---|---|---|---|---|---|---|"]
    out = {}
    for arm, label in (("baseline", "Baseline (BM25 후보)"), ("v1_context", "Ours v1 (+N-02 문맥)"),
                       ("v2_expansion", "Ours v2 (+재검색)"), ("diag_always_expand", "진단: 항상 확장")):
        flat = [dict(qid=s["qid"], **s["arms"][arm]) for s in scored]
        cells = []
        for metric in ("hit@1", "hit@3", "hit@5"):
            value, ci = _rate_ci(flat, lambda r, m=metric: r[m])
            cells.append(fmt(value, ci))
        er = [r["evidence_recall@5"] for r in flat if r.get("evidence_recall@5") is not None]
        er_value = mean(er) if er else None
        cells.append(fmt(er_value, bootstrap_ci(_by_question([r for r in flat if r.get("evidence_recall@5") is not None]),
                                                lambda s: mean(r["evidence_recall@5"] for r in s))))
        mrr = mean(r["mrr"] for r in flat) if flat else None
        mrr_ci = bootstrap_ci(_by_question(flat), lambda s: mean(r["mrr"] for r in s))
        value, ci = _rate_ci(flat, lambda r: r["context_all"])
        lost = sum(r.get("context_lost") or 0 for r in flat) if arm != "baseline" else None
        lines.append(f"| {label} | {' | '.join(cells)} | {fmt(mrr, mrr_ci, pct=False, digits=3)} | {fmt(value, ci)} | "
                     f"{'–' if lost is None else lost} |")
        out[arm] = dict(n=len(flat), mrr=mrr, context_all=value, context_all_ci=ci, lost=lost,
                        evidence_recall_at_5=er_value,
                        **{m: rate(flat, lambda r, m=m: r[m]) for m in ("hit@1", "hit@3", "hit@5")})
    v1 = {s["qid"]: s["arms"]["v1_context"]["context_all"] for s in scored}
    v2 = {s["qid"]: s["arms"]["v2_expansion"]["context_all"] for s in scored}
    b = sum(1 for q in v1 if v1[q] and not v2[q])
    c = sum(1 for q in v1 if v2[q] and not v1[q])
    lines += ["", f"- v1 → v2 필수 근거 확보: v1만 성공 {b}건, v2만 성공 {c}건, McNemar p={mcnemar_exact(b, c):.3f}"]
    empty = [s for s in scored if s["first_empty"]]
    triggered = [s for s in scored if s["triggered"]]
    lines += [f"- 첫 검색 후보 0개: {len(empty)}건 / 재검색 실행(trigger rate): {len(triggered)}/{len(scored)}"
              f" / 실행된 질문 중 근거 확보(rescue rate): {sum(1 for s in triggered if s['rescued'])}/{len(triggered) or 0}"]
    # 표현 바꾸기 쌍: 원문 단어 질문과 바꾼 질문의 확보율 차이
    pairs = [(questions[s["qid"]]["paraphrase_of"], s["qid"]) for s in scored if s.get("paraphrase_of")]
    by_qid = {s["qid"]: s for s in scored}
    pairs = [(a, b) for a, b in pairs if a in by_qid]
    if pairs:
        lines += ["", "| 비교군 | 원문 단어 질문 확보율 | 표현 바꾼 질문 확보율 | Paraphrase gap ↓ |", "|---|---|---|---|"]
        for arm in ("v1_context", "v2_expansion", "diag_always_expand"):
            orig = rate(pairs, lambda p, a=arm: by_qid[p[0]]["arms"][a]["context_all"])
            para = rate(pairs, lambda p, a=arm: by_qid[p[1]]["arms"][a]["context_all"])
            lines.append(f"| {arm} | {fmt(orig)} | {fmt(para)} | {fmt(orig - para if None not in (orig, para) else None)} |")
            out.setdefault("paraphrase", {})[arm] = dict(pairs=len(pairs), original=orig, paraphrased=para)
    # 근거 형태별
    groups = defaultdict(list)
    for s in scored:
        groups[questions[s["qid"]].get("evidence_type", "text")].append(s["arms"]["v1_context"]["context_all"])
    lines += ["", "근거 형태별 v1 필수 근거 확보율: " + ", ".join(f"{k} {fmt(mean(v))} (n={len(v)})" for k, v in sorted(groups.items()))]
    lines.append("")
    return lines, out


# ---------------------------------------------------------------- 실험 04
def _agent_scores(run_dir: Path, questions: dict) -> dict[str, list[dict]]:
    scored = {}
    for arm, rows in _arms(run_dir, "exp04_agent").items():
        scored[arm] = [score_agent(questions[r["qid"]], r, r.get("documents") or {}) for r in rows if r["qid"] in questions]
    return scored


def _per_repeat(rows: list[dict], fn) -> tuple:
    repeats = sorted({r["repeat"] for r in rows})
    return mean_sd([fn([r for r in rows if r["repeat"] == k]) for k in repeats])


def score_exp04(run_dir: Path, questions: dict, *, extended=False) -> tuple[list[str], dict]:
    arms = _agent_scores(run_dir, questions)
    if not arms:
        return [], {}
    lines, out = ["## 실험 04. 전체 업무 수행", ""], {}
    for arm, rows in arms.items():
        repeats = len({r["repeat"] for r in rows})
        nq = len({r["qid"] for r in rows})
        yes = [r for r in rows if r["answerable"] == "yes"]
        no = [r for r in rows if r["answerable"] != "yes"]
        answered = [r for r in yes if r.get("answered")]
        summary = {
            "Routing Accuracy": _rate_ci(rows, lambda r: r["route_correct"]),
            "Coverage (답한 비율)": _rate_ci(yes, lambda r: r.get("answered")),
            "Selective Accuracy (답한 것 중 정답)": _rate_ci(answered, lambda r: r["outcome"] == "correct"),
            "Abstention Accuracy (답 없음에서 보류)": _rate_ci(no, lambda r: r["outcome"] == "correct_abstain"),
            "Task Success Rate": _rate_ci(rows, lambda r: r["task_success"]),
        }
        counted = {"Routing Accuracy": (rows, lambda r: r["route_correct"]),
                   "Coverage (답한 비율)": (yes, lambda r: r.get("answered")),
                   "Selective Accuracy (답한 것 중 정답)": (answered, lambda r: r["outcome"] == "correct"),
                   "Abstention Accuracy (답 없음에서 보류)": (no, lambda r: r["outcome"] == "correct_abstain"),
                   "Task Success Rate": (rows, lambda r: r["task_success"])}
        lines += [f"### {arm} (질문 {nq}개 × {repeats}회)", "",
                  "| 지표 | 값 [bootstrap 95% CI] | 성공/전체, Wilson 95% | 반복 간 평균±SD |", "|---|---|---|---|"]
        for name, (value, ci) in summary.items():
            predicate = {"Routing Accuracy": lambda s: rate(s, lambda r: r["route_correct"]),
                         "Task Success Rate": lambda s: rate(s, lambda r: r["task_success"])}.get(name)
            spread = _per_repeat(rows, predicate) if predicate else (None, None)
            sd = f"{fmt(spread[0])} ± {fmt(spread[1])}" if spread[0] is not None else "–"
            lines.append(f"| {name} | {fmt(value, ci)} | {_count_ci(*counted[name])} | {sd} |")
        cites = [r for r in rows if r.get("citation_precision") is not None]
        recall_rows = [r for r in rows if r.get("citation_recall") is not None] if extended else cites
        precision = mean(r["citation_precision"] for r in cites) if cites else None
        recall = mean(r["citation_recall"] for r in recall_rows) if recall_rows else None
        cite_count = f"n={len(cites)} / {len(recall_rows)}" if extended else f"n={len(cites)}"
        coverage = [r["citation_coverage"] for r in rows if r.get("citation_coverage") is not None]
        lines.append(f"| Citation precision / recall (쪽 단위) | {fmt(precision)} / {fmt(recall)} | {cite_count} | – |")
        lines.append(f"| Citation Coverage (숫자 문장 중 인용 붙은 비율) | {fmt(mean(coverage) if coverage else None)} | "
                     f"n={len(coverage)} | – |")
        outcomes = defaultdict(int)
        for r in rows:
            outcomes[r["outcome"]] += 1
        lines += ["", "결과 분포: " + ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items())), ""]
        # 도구별
        lines += ["| 대상 | n | 핵심 지표 | 값 | Latency p50 / p95 (초) |", "|---|---|---|---|---|"]
        task_out = {}
        for task in ("T-01", "T-02", "T-03", "T-04", "T-05", "multi", "chat", "ambiguous", "unsupported"):
            subset = [r for r in rows if r["task"] == task]
            if not subset:
                continue
            times = [r["wall_ms"] / 1000 for r in subset if r.get("wall_ms")]
            latency = f"{percentile(times, .5):.1f} / {percentile(times, .95):.1f}" if times else "–"
            if task == "T-02":
                pairs = [p for r in subset for p in r.get("verdict_pairs") or []]
                value, per = macro_f1(pairs, VERDICTS_T02)
                metric = "Verdict Macro-F1 (조건 단위)"
                shown = fmt(value) + " (" + ", ".join(f"{k} {fmt(v)}" for k, v in per.items()) + ")"
            elif task == "T-04":
                pairs = [p for r in subset for p in r.get("verdict_pairs") or []]
                value, per = macro_f1(pairs, VERDICTS_T04)
                metric, shown = "Verification Macro-F1", fmt(value) + " (" + ", ".join(f"{k} {fmt(v)}" for k, v in per.items()) + ")"
            elif task == "T-05":
                recalls = [r["key_fact_recall"] for r in subset if r.get("key_fact_recall") is not None]
                pages = [r["page_coverage"] for r in subset if r.get("page_coverage") is not None]
                value = mean(recalls) if recalls else None
                metric = "Key Fact Coverage / Page Coverage"
                shown = f"{fmt(value)} / {fmt(mean(pages) if pages else None)}"
            elif task == "multi":
                value = rate(subset, lambda r: r.get("completed_in_order"))
                metric, shown = "요청 순서대로 모두 실행 / 전체 완료", f"{fmt(value)} / {fmt(rate(subset, lambda r: r['correct']))}"
            elif task in ("chat", "ambiguous", "unsupported"):
                value = rate(subset, lambda r: r["route_correct"])
                metric, shown = "Routing Accuracy", fmt(value)
            else:
                value = rate(subset, lambda r: r["correct"])
                metric = ("Answer Accuracy" if task == "T-01"
                          else "정답 숫자 존재 + 비교 블록 (보류 정답 포함)")
                shown = fmt(value, bootstrap_ci(_by_question(subset), lambda s: rate(s, lambda r: r["correct"])))
            lines.append(f"| {task} | {len({r['qid'] for r in subset})} | {metric} | {shown} | {latency} |")
            task_out[task] = dict(n=len(subset), value=value, latency_p50=percentile(times, .5), latency_p95=percentile(times, .95))
        # 개발/검증
        for split in sorted({r.get("split") for r in rows if r.get("split")}):
            subset = [r for r in rows if r.get("split") == split]
            lines.append(f"\n- {split}: 정답(보류 정답 포함) {fmt(rate(subset, lambda r: r['correct']))} (실행 {len(subset)}건)")
        lines.append("")
        out[arm] = dict(questions=nq, repeats=repeats, tasks=task_out,
                        **{name: dict(value=v, ci=ci) for name, (v, ci) in summary.items()})
        if extended:
            out[arm].update(citation_precision=precision, citation_recall=recall,
                            citation_coverage=mean(coverage) if coverage else None)
    return lines, out


# ---------------------------------------------------------------- 실험 03
def make_claim_sheet(run_dir: Path, questions: dict) -> Path:
    path = run_dir / SHEET
    previous = {}
    if path.exists():
        with path.open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                previous[(row["qid"], norm(row["claim_text"]))] = row
    rows = []
    for arm, runs in _arms(run_dir, "exp04_agent").items():
        for run in runs:
            question = questions.get(run["qid"])
            if not question or question["task"] not in ("T-01", "multi"):
                continue
            for claim in claim_rows(question, run):
                key = (claim["qid"], norm(claim["claim_text"]))
                label = previous.get(key, {})
                rows.append(dict(arm=arm, qid=claim["qid"], repeat=claim["repeat"], published=int(claim["published"]),
                                 claim_text=claim["claim_text"], label=label.get("label", ""),
                                 note=label.get("note", "")))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["arm", "qid", "repeat", "published", "claim_text", "label", "note"])
        writer.writeheader()
        writer.writerows(rows)
    labeled = sum(1 for r in rows if r["label"])
    print(f"{path} ({len(rows)}개 주장, 라벨 {labeled}개 유지). label 열에 S(원문이 뒷받침) 또는 U(아님)를 적으세요.")
    return path


def score_exp03(run_dir: Path, pairs: dict) -> tuple[list[str], dict]:
    lines, out = [], {}
    sheet = run_dir / SHEET
    if sheet.exists():
        with sheet.open(encoding="utf-8-sig") as handle:
            rows = [r for r in csv.DictReader(handle) if r["label"].strip().upper() in ("S", "U")]
        if rows:
            lines += ["## 실험 03-A. 실제 답변의 주장 (사람 라벨)", "",
                      "| 비교군 | 주장 수 | Unsupported Claim Rate ↓ | 과잉 보류율 ↓ | 불량 주장이 공개된 질문 비율 ↓ |",
                      "|---|---|---|---|---|"]
            for arm in sorted({r["arm"] for r in rows}):
                subset = [dict(r, qid=r["qid"], S=r["label"].strip().upper() == "S", pub=r["published"] == "1")
                          for r in rows if r["arm"] == arm]
                published = [r for r in subset if r["pub"]]
                supported = [r for r in subset if r["S"]]
                ucr = _rate_ci(published, lambda r: not r["S"])
                over = _rate_ci(supported, lambda r: not r["pub"])
                runs = defaultdict(list)  # 답변 하나 = (질문, 반복)
                for r in subset:
                    runs[(r["qid"], r["repeat"])].append(r)
                unsafe = rate(list(runs.values()), lambda group: any(r["pub"] and not r["S"] for r in group))
                lines.append(f"| {arm} | {len(subset)} | {fmt(*ucr)} | {fmt(*over)} | {fmt(unsafe)} |")
                out.setdefault("answers", {})[arm] = dict(claims=len(subset), unsupported_claim_rate=ucr[0],
                                                          over_hold_rate=over[0], unsafe_question_rate=unsafe)
            lines.append("")
    arms = _arms(run_dir, "exp03_claims")
    if arms and pairs:
        lines += ["## 실험 03-B. 통제된 주장 쌍 (T-04)", "",
                  "| 비교군 | n | Macro-F1 | supported / contradicted / insufficient F1 | 불량 주장 통과율 ↓ | 과잉 보류율 ↓ | T-04 라우팅 실패 |",
                  "|---|---|---|---|---|---|---|"]
        scored_by_arm = {}
        for arm, runs in arms.items():
            scored = [dict(score_controlled_claim(pairs[r["pid"]], r), qid=r["pid"]) for r in runs if r["pid"] in pairs]
            scored_by_arm[arm] = scored
            value, per = macro_f1([(s["gold"], s["predicted"]) for s in scored], VERDICTS_T04)
            bad = [s for s in scored if s["gold"] != "supported"]
            good = [s for s in scored if s["gold"] == "supported"]
            lines.append(f"| {arm} | {len(scored)} | {fmt(value)} | {' / '.join(fmt(per[k]) for k in VERDICTS_T04)} | "
                         f"{fmt(*_rate_ci(bad, lambda s: s['published_unsupported']))} | "
                         f"{fmt(*_rate_ci(good, lambda s: s['over_held']))} | {sum(1 for s in scored if not s['routed'])} |")
            variants = defaultdict(list)
            for s in bad:
                variants[s["variant"]].append(not s["published_unsupported"])
            out.setdefault("claims", {})[arm] = dict(n=len(scored), macro_f1=value, per_class=per,
                                                     detection_by_variant={k: mean(v) for k, v in variants.items()})
        for arm, data in out.get("claims", {}).items():
            if data["detection_by_variant"]:
                lines.append(f"\n- {arm} 변형 유형별 탐지율: " + ", ".join(f"{k} {fmt(v)}" for k, v in sorted(data["detection_by_variant"].items())))
        names = sorted(scored_by_arm)
        for i, a in enumerate(names):
            for b_name in names[i + 1:]:
                first = {(s["pid"], s["repeat"]): s["predicted"] == s["gold"] for s in scored_by_arm[a]}
                second = {(s["pid"], s["repeat"]): s["predicted"] == s["gold"] for s in scored_by_arm[b_name]}
                keys = first.keys() & second.keys()
                b = sum(1 for k in keys if first[k] and not second[k])
                c = sum(1 for k in keys if second[k] and not first[k])
                lines.append(f"- {a} vs {b_name} 판정 정답 McNemar: {a}만 {b}, {b_name}만 {c}, p={mcnemar_exact(b, c):.3f}")
        lines.append("")
    return lines, out


# ---------------------------------------------------------------- 실험 01
def score_exp01(run_dir: Path, cells: list[dict], questions: dict, *, arms=None, extended=False) -> tuple[list[str], dict]:
    if arms is None:
        arms = _arms(run_dir, "exp01_tables")
    if not arms or not cells:
        return [], {}
    lines = [f"## 실험 01. 표 구조 보존 (정답 셀 {len(cells)}개)", "",
             "| 비교군 | Value Recall (텍스트) | Value Recall (셀) | Cell Acc. strict / lenient | Header Acc. strict / lenient | "
             "Unit 정확 / 틀림 / 없음 | 행 머리·값 같은 줄 | Evidence Group Recall |",
             "|---|---|---|---|---|---|---|---|"]
    out = {}
    table_questions = [q for q in questions.values() if q.get("evidence_type") in ("table", "scanned_table", "chart")]
    for arm in [a for a in ("b0", "b1", "ours") if a in arms] + [a for a in arms if a not in ("b0", "b1", "ours")]:
        dumps = {row["doc"]: row for row in arms[arm]}
        if extended:
            pages = result_pages(dumps)
            missing = [c for c in cells if (c["doc"], c["page"]) not in pages]
            eligible = [c for c in cells if (c["doc"], c["page"]) in pages]
        else:
            # 기존 실험은 문서 결과가 있으면 쪽이 빠진 셀도 분모에 포함한다.
            eligible = [c for c in cells if c["doc"] in dumps]
        scored = [dict(score_table_cell(c, dumps[c["doc"]]), qid=c["cid"]) for c in eligible]
        structured = (extended and arm != "b0") or any(dumps[d].get("cells") for d in dumps)
        found = [s for s in scored if s["value_in_cells"]]
        units = [s for s in scored if s["unit_expected"]]
        egr = []
        for q in table_questions:
            if not q.get("doc_ids") or q["doc_ids"][0] not in dumps:
                continue
            doc = q["doc_ids"][0]
            if extended and any((ev.get("doc", doc), page) not in pages for ev in q.get("evidence") or []
                                for page in ev.get("pages") or [ev.get("page")] if page):
                continue
            egr.append(evidence_group_recall(q, dumps[doc].get("chunks")))
        egr = [v for v in egr if v is not None]
        na = "N/A (구조 없음)"
        lines.append("| " + " | ".join([
            arm, fmt(*_rate_ci(scored, lambda s: s["value_in_text"])),
            fmt(*_rate_ci(scored, lambda s: s["value_in_cells"])) if structured else na,
            f"{fmt(rate(scored, lambda s: s['cell_strict']))} / {fmt(rate(scored, lambda s: s['cell_lenient']))}" if structured else na,
            f"{fmt(rate(found, lambda s: s['cell_strict']))} / {fmt(rate(found, lambda s: s['cell_lenient']))}" if structured else na,
            (f"{fmt(rate(units, lambda s: s['unit_state'] == 'correct'))} / {fmt(rate(units, lambda s: s['unit_state'] == 'wrong'))} / "
             f"{fmt(rate(units, lambda s: s['unit_state'] in ('missing', 'no_cell')))}") if structured else
            f"쪽에 단위 표기 {fmt(rate(units, lambda s: s['unit_in_text']))}",
            fmt(rate(scored, lambda s: s["colocated"])),
            f"{fmt(mean(egr))} (n={len(egr)})" if egr else "–"]) + " |")
        kinds = defaultdict(list)
        for s in scored:
            kinds[s["table_kind"]].append(s["cell_lenient"] if structured else s["value_in_text"])
        out[arm] = dict(n=len(scored), by_kind={k: mean(v) for k, v in kinds.items()},
                        review_required_accuracy=rate([s for s in found if s["review_required"]], lambda s: s["cell_lenient"]))
        if extended:
            failed = [s for s in scored if not s["value_in_cells" if structured else "value_in_text"]]
            out[arm].update(missing_count=len(missing), failure_count=len(failed),
                            missing_doc_ids=sorted({c["doc"] for c in missing if c["doc"] not in dumps}),
                            missing_pages=[dict(doc=doc, page=page) for doc, page in
                                           sorted({(c["doc"], c["page"]) for c in missing})])
            out[arm].update(value_recall_text=rate(scored, lambda s: s["value_in_text"]),
                            value_recall_cells=rate(scored, lambda s: s["value_in_cells"]) if structured else None,
                            cell_strict=rate(scored, lambda s: s["cell_strict"]) if structured else None,
                            cell_lenient=rate(scored, lambda s: s["cell_lenient"]) if structured else None,
                            header_strict=rate(found, lambda s: s["cell_strict"]),
                            header_lenient=rate(found, lambda s: s["cell_lenient"]),
                            unit_accuracy=rate(units, lambda s: s["unit_state"] == "correct") if structured else None,
                            evidence_group_recall=mean(egr) if egr else None)
    lines.append("")
    for arm, data in out.items():
        if "missing_count" in data:
            lines.append(f"- {arm} 표 셀 {data['n']}개 채점, 결과 누락 {data['missing_count']}개, "
                         f"값 추출 실패 {data['failure_count']}개")
        lines.append(f"- {arm} 표 종류별 ({'Cell lenient' if arm != 'b0' else 'Value in text'}): "
                     + ", ".join(f"{k} {fmt(v)}" for k, v in sorted(data["by_kind"].items()))
                     + (f" / 이미지 판독 셀 정확도 {fmt(data['review_required_accuracy'])}" if data.get("review_required_accuracy") is not None else ""))
    lines.append("")
    return lines, out


def score_figures(arms: dict, targets: dict) -> tuple[list[str], dict]:
    if not arms or not targets:
        return [], {}
    lines = ["## 실험 01. 시각 요소와 OCR", "",
             "| 비교군 | 채점 쪽 수 | 결과 누락 | 추출 실패 | 블록 생성률 | 실패율 | 키워드 포함률 | 개체명 포함률 |",
             "|---|---|---|---|---|---|---|---|"]
    out = {}
    for arm, rows in arms.items():
        data = score_visuals(targets, {row["doc"]: row for row in rows})
        out[arm] = data
        lines.append(f"| {arm} | {data['n']} | {data['missing_count']} | {data['failure_count']} | "
                     f"{fmt(data['block_coverage'])} | {fmt(data['failure_rate'])} | "
                     f"{fmt(data['keyword_coverage'])} | {fmt(data['entity_coverage'])} |")
    lines.append("")
    for arm, data in out.items():
        lines.append(f"- {arm} 유형별 블록 생성률 " + ", ".join(
            f"{kind} {fmt(item['block_coverage'])} (n={item['n']})" for kind, item in data["by_type"].items()))
    return lines + [""], out


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    p = EvalParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("all", "retrieval", "agent", "verification", "tables", "figures", "claim-sheet"))
    p.add_argument("run_dir")
    p.add_inputs()
    args = p.parse_args(argv)
    run_dir = Path(args.run_dir)
    recorded = check_run_identity(run_dir, args.pack, args.docs)
    questions = {q["qid"]: q for q in read_jsonl(args.questions)} if Path(args.questions).exists() else {}
    pairs = {c["pid"]: c for c in read_jsonl(args.claims)} if Path(args.claims).exists() else {}
    cells = read_jsonl(args.cells) if Path(args.cells).exists() else []
    if args.command == "claim-sheet":
        make_claim_sheet(run_dir, questions)
        return 0
    docs = manifest_entries(args.docs)
    figures = read_jsonl(args.figures) if Path(args.figures).exists() else []
    targets = visual_targets(docs, figures)
    extended = bool(args.pack or targets)
    arms = _arms(run_dir, "exp01_tables") if extended or args.command in ("all", "tables", "figures") else {}
    sections = {"tables": lambda: score_exp01(run_dir, cells, questions, arms=arms, extended=bool(args.pack)),
                "figures": lambda: score_figures(arms, targets),
                "retrieval": lambda: score_exp02(run_dir, questions, args.docs),
                "verification": lambda: score_exp03(run_dir, pairs),
                "agent": lambda: score_exp04(run_dir, questions, extended=extended)}
    chosen = list(sections) if args.command == "all" else [args.command]
    if args.command == "tables" and targets:
        chosen.append("figures")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8")) if (run_dir / "meta.json").exists() else {"runs": []}
    lines = [f"# 평가 결과: {run_dir.name}", ""]
    identity = {}
    if extended:
        present = _result_doc_ids(run_dir, arms, questions, pairs, docs, strict=bool(args.pack))
        identity = dict(pack_name=recorded["pack_name"], pack_dir=recorded["pack_dir"], doc_ids=present)
        lines += [f"- pack_name: {identity['pack_name']}", f"- pack_dir: {identity['pack_dir']}",
                  f"- doc_ids: {', '.join(present)}", ""]
    for run in meta["runs"]:
        model = run.get("model") or {}
        lines.append(f"- {run['experiment']} / {run.get('name')}: 엔진 `{(run.get('engine_commit') or '?')[:12]}`, "
                     f"모델 {model.get('provider', '–')}/{model.get('model', '–')}, 추출기 {run.get('extractor', '–')}, "
                     f"반복 {run.get('repeat', 1)}, {run['started_at']}")
    warnings = _label_warnings(run_dir, args)
    lines += [""] + [f"> [!warning] {w}" for w in warnings] + ([""] if warnings else [])
    lines += [f"채점 규칙 버전 {SCORER_VERSION}. 신뢰구간: 질문 단위 bootstrap 95% (1,000회), "
              "반복 없는 비율은 Wilson 95%도 함께 적는다. 비율은 %.", ""]
    scores = {}
    for name in chosen:
        section, data = sections[name]()
        lines += section
        if data:
            scores[name] = data
    if not scores:
        print("채점할 결과가 없습니다. run_eval.py로 먼저 실행하세요.", file=sys.stderr)
        return 1
    report = run_dir / ("report.md" if args.command == "all" else f"report_{args.command}.md")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    scores["scorer_version"] = SCORER_VERSION
    output = json.dumps({**identity, **scores}, ensure_ascii=False, indent=2, default=str)
    (run_dir / "scores.json").write_text(output, encoding="utf-8")
    if extended:
        (run_dir / "summary.json").write_text(output, encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {display_path(report) if extended else report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
