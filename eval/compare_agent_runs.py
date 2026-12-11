"""Separate routing, answer and citation failures without changing the release score."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from harness.common import EVAL_DIR, read_jsonl, sha256_file
from harness.metrics import score_agent


def first_blocker(row: dict) -> str:
    if row["outcome"] == "failed":
        return "execution_error"
    if not row["route_correct"]:
        return "routing"
    if not row["correct"]:
        return row["outcome"]
    if row["task_success"]:
        return "strict_success"
    if row["citation_recall"] != 1.0:
        return "missing_gold_pages"
    if row["task"] == "T-03" and row.get("value_citation_ok") is not None:
        if not row["value_citation_ok"]:
            return "value_not_in_its_citation"
    elif row["quote_recall"] != 1.0:
        return "missing_gold_quote_terms"
    return "additional_non_gold_citations"


def compare(questions: Path, runs: list[Path]) -> tuple[list[dict], dict]:
    gold = {q["qid"]: q for q in read_jsonl(questions)}
    digest = sha256_file(questions)
    details = []
    summary = {}
    for run_dir in runs:
        if run_dir.name in summary:
            raise ValueError(f"Run names must be distinct: {run_dir.name}")
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        specs = [entry for entry in meta["runs"]
                 if entry["experiment"] == "exp04_agent" and entry["name"] == "full"]
        if not specs or any(entry["labels"]["questions"]["sha256"] != digest for entry in specs):
            raise ValueError(f"Missing or different question labels: {run_dir}")
        spec = specs[0]
        fixed_fields = ("engine_commit", "model", "extractor", "top_k", "repeat", "documents")
        if any(entry[key] != spec[key] for entry in specs[1:] for key in fixed_fields):
            raise ValueError(f"Resumed run changed execution settings: {run_dir}")
        seen = set()
        rows = []
        for run in read_jsonl(run_dir / "exp04_agent__full.jsonl"):
            qid = run["qid"]
            if qid in seen or run["repeat"] != 0:
                raise ValueError(f"Expected one execution per question: {run_dir} {qid}")
            seen.add(qid)
            row = score_agent(gold[qid], run, run["documents"])
            rows.append(dict(run=run_dir.name, first_blocker=first_blocker(row), **row))
        if seen != set(gold):
            raise ValueError(f"Missing questions in {run_dir}: {sorted(set(gold) - seen)}")
        details.extend(rows)
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["task"]].append(row)
        summary[run_dir.name] = dict(
            engine_commit=spec["engine_commit"],
            provider=spec["model"]["provider"],
            model=spec["model"]["model"],
            total=len(rows),
            routing=sum(row["route_correct"] for row in rows),
            outcome_counts=dict(Counter(row["outcome"] for row in rows)),
            answer_and_route=sum(row["correct"] and row["route_correct"] for row in rows),
            first_blockers=dict(Counter(row["first_blocker"] for row in rows)),
            by_task={task: {
                "total": len(task_rows),
                "answer_and_route": sum(row["correct"] and row["route_correct"] for row in task_rows),
                "strict_success": sum(row["task_success"] for row in task_rows),
            } for task, task_rows in grouped.items()},
        )
    return details, {"questions_sha256": digest, "runs": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "labels/questions.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    details, summary = compare(args.questions, args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ("run", "qid", "task", "split", "route", "status", "route_correct", "correct",
              "task_success", "outcome", "citation_precision", "citation_recall", "quote_recall",
              "value_citation_ok", "citation_coverage", "first_blocker")
    with (args.out / "cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(details)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
