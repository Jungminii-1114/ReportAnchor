"""Assemble release metrics from immutable predictions without invoking a model."""
from collections import Counter
import csv
import json
from pathlib import Path

from harness.common import EVAL_DIR, read_jsonl
from harness.metrics import VERDICTS_T04, score_agent
from harness.stats import macro_f1, percentile

RUNS = EVAL_DIR / "runs"


def agent_rows(run_id, questions):
    rows = []
    for path in sorted((RUNS / run_id).glob("exp04_agent__*.jsonl")):
        arm = path.stem.split("__", 1)[1]
        for run in read_jsonl(path):
            scored = score_agent(questions[run["qid"]], run, run.get("documents") or {})
            rows.append({"run": run_id, "arm": arm, **scored})
    return rows


def outcome_summary(rows):
    counts = Counter(row["outcome"] for row in rows)
    times = [row["wall_ms"] for row in rows if row.get("wall_ms") is not None]
    return {
        "n": len(rows), "outcomes": dict(counts),
        "task_success": sum(bool(row.get("task_success")) for row in rows),
        "route_correct": sum(row["route_correct"] for row in rows),
        "answered": sum(bool(row.get("answered")) for row in rows),
        "correct_among_answered": sum(row["correct"] and bool(row.get("answered")) for row in rows),
        "latency_ms": {"p50": percentile(times, .5), "p95": percentile(times, .95)},
        "confusion": dict(Counter(f"{row['task']} → {row.get('route') or 'missing'}" for row in rows)),
    }


def verification(run_ids, labels):
    scores, rows = {}, []
    for run_id in run_ids:
        for path in sorted((RUNS / run_id).glob("oracle__*.jsonl")):
            arm = path.stem.split("__", 1)[1]
            actual = read_jsonl(path)
            for row in actual:
                rows.append({"run": run_id, "arm": arm, "pid": row["pid"], "gold": labels[row["pid"]],
                             "predicted": row.get("predicted"), "status": row["status"],
                             "model_calls": row["model_calls"], "wall_ms": row.get("wall_ms")})
            pairs = [(labels[row["pid"]], row.get("predicted") or "missing") for row in actual]
            f1, per_class = macro_f1(pairs, VERDICTS_T04)
            scores[f"{run_id}/{arm}"] = {
                "n": len(pairs), "evaluated": sum(p in VERDICTS_T04 for _, p in pairs),
                "accuracy_count": sum(g == p for g, p in pairs), "macro_f1": f1, "f1_by_class": per_class,
                "confusion": dict(Counter(f"{g} → {p}" for g, p in pairs)),
                "false_acceptance": {"count": sum(g != "supported" and p == "supported" for g, p in pairs),
                                     "n": sum(g != "supported" for g, _ in pairs)},
                "false_rejection": {"count": sum(g == "supported" and p in {"contradicted", "insufficient"}
                                                 for g, p in pairs),
                                    "n": sum(g == "supported" for g, _ in pairs)},
                "predicted_supported": sum(p == "supported" for _, p in pairs),
                "model_calls": sum(row["model_calls"] for row in actual),
                "latency_ms": {"p50": percentile([r["wall_ms"] for r in actual if r.get("wall_ms") is not None], .5),
                               "p95": percentile([r["wall_ms"] for r in actual if r.get("wall_ms") is not None], .95)},
                "wrong_ids": [row["pid"] for row, (g, p) in zip(actual, pairs) if g != p],
            }
    return scores, rows


def write_csv(path, rows):
    headers = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, headers)
        writer.writeheader()
        writer.writerows(rows)


def vanilla_rows(questions):
    path = RUNS / "release-vanilla/predictions.jsonl"
    rows = []
    if not path.exists():
        return rows
    for run in read_jsonl(path):
        q = questions[run["qid"]]
        result = {}
        if data := run.get("output"):
            result = {"route": "T-01", "thread_status": "insufficient" if data["abstain"] else "complete",
                      "summary_text": data["answer"],
                      "answer": {"citations": [{"document_id": q["doc_ids"][0], "page": (c.get("pages") or [None])[0],
                                               "quote": c.get("text", "")} for c in run["citations"]]}}
        rows.append({"run": "release-vanilla", "arm": "vanilla",
                     **score_agent(q, {**run, "result": result}, {doc: doc for doc in q["doc_ids"]})})
    return rows


def main():
    qs = {q["qid"]: q for q in read_jsonl(EVAL_DIR / "labels/questions.jsonl")}
    labels = {q["pid"]: q["label"] for q in read_jsonl(EVAL_DIR / "labels/claims.jsonl")}
    rows = (agent_rows("release-e2e", qs) + agent_rows("release-candidate-v2", qs) + vanilla_rows(qs))
    groups = {(row["run"], row["arm"]) for row in rows}
    agents = {}
    for run, arm in sorted(groups):
        subset = [row for row in rows if (row["run"], row["arm"]) == (run, arm)]
        agents[f"{run}/{arm}"] = outcome_summary(subset)
        for dimension in ("task", "split"):
            agents[f"{run}/{arm}"][dimension] = {
                label: outcome_summary([r for r in subset if r.get(dimension) == label])
                for label in sorted({r[dimension] for r in subset if r.get(dimension)})
            }
    verified, claims = verification(["release-oracle", "release-candidate-oracle", "release-candidate-targeted"], labels)
    vanilla = {r["qid"] for r in rows if r["arm"] == "vanilla"}
    same_questions = {arm: outcome_summary([r for r in rows if r["qid"] in vanilla and r["arm"] == arm
                                           and r["run"] in {"release-e2e", "release-vanilla"}])
                      for arm in ("full", "no-n03", "vanilla")}
    maps = {arm: {r["qid"]: bool(r.get("task_success")) for r in rows if r["run"] == "release-e2e" and r["arm"] == arm}
            for arm in ("full", "no-n03")}
    comparable = maps["full"].keys() & maps["no-n03"].keys()
    paired = Counter(f"{int(maps['full'][qid])}{int(maps['no-n03'][qid])}" for qid in comparable)
    output = RUNS / "release-summary"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "e2e-cases.csv", rows)
    write_csv(output / "verification-cases.csv", claims)
    summary = {"agent": agents, "oracle": verified, "pair_full_then_no_n03": dict(paired),
               "pair_count": len(comparable), "vanilla_paired_subset": same_questions, "annotations": "provisional"}
    (output / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
