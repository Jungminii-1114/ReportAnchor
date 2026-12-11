"""Render release plots from measured summaries only (requires matplotlib)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from harness.common import EVAL_DIR, doc_versions, read_jsonl
from harness.metrics import rank_metrics


def count_matrix(mapping):
    pairs = [(tuple(key.split(" → ")), n) for key, n in mapping.items()]
    rows = sorted({pair[0] for pair, _ in pairs})
    cols = sorted({pair[1] for pair, _ in pairs})
    indexes = dict(pairs)
    return rows, cols, [[indexes.get((a, b), 0) for b in cols] for a in rows]


def main():
    runs = EVAL_DIR / "runs"
    summary = runs / "release-summary"
    out = summary / "figures"
    out.mkdir(exist_ok=True)
    data = json.loads((summary / "metrics.json").read_text())
    base = data["agent"]["release-e2e/full"]
    oracle = data["oracle"]["release-oracle/full"]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=170)
        plt.close(fig)

    def bar(name, title, labels, values, y_label):
        fig, ax = plt.subplots(figsize=(7.2, 4))
        ax.bar(labels, values, color="#256d85")
        ax.set(title=title, ylabel=y_label)
        save(fig, name)

    def heatmap(name, title, counts):
        rows, cols, values = count_matrix(counts)
        fig, ax = plt.subplots(figsize=(max(5.5, len(cols)*0.86), 4.7))
        ax.imshow(values, cmap="Blues", aspect="auto")
        ax.set(xticks=range(len(cols)), yticks=range(len(rows)), xticklabels=cols,
               yticklabels=rows, title=title, xlabel="Predicted", ylabel="Expected")
        ax.tick_params(axis="x", rotation=25)
        for i, row in enumerate(values):
            for j, n in enumerate(row):
                ax.text(j, i, str(n), ha="center", va="center", fontsize=8)
        save(fig, name)

    compare = data["vanilla_paired_subset"]
    comparable = {k: v for k, v in compare.items() if v["n"]}
    bar("01-baseline-comparison", "Task success on shared QA cases",
        [f"{k} (n={v['n']})" for k, v in comparable.items()],
        [100*v["task_success"]/v["n"] for v in comparable.values()], "%")

    questions = {r["qid"]: r for r in read_jsonl(EVAL_DIR / "labels/questions.jsonl")}
    retrieval = read_jsonl(runs / "release-retrieval/exp02_retrieval__trace.jsonl")
    versions = doc_versions()
    metrics = [rank_metrics(questions[r["qid"]]["evidence"], r["trace"]["original"]["candidates"],
                            versions=versions, docs=questions[r["qid"]].get("doc_ids") or [])
               for r in retrieval]
    names = [f"hit@{k}" for k in (1, 3, 5)]
    bar("02-retrieval", f"BM25 Hit@k (n={len(metrics)})", names,
        [100*sum(m[name] for m in metrics)/len(metrics) for name in names], "%")

    tasks = base["task"]
    bar("03-task-success", "Full ReportAnchor task success",
        [f"{k}\n(n={v['n']})" for k, v in tasks.items()],
        [100*v["task_success"]/v["n"] for v in tasks.values()], "%")
    heatmap("04-router-confusion", "Natural-language routing", base["confusion"])
    heatmap("05-verification-confusion", "N-03 with fixed PDF text", oracle["confusion"])

    f = [data["oracle"][f"release-oracle/{arm}"]["false_acceptance"] for arm in ("no-n03", "full")]
    bar("06-verification-ablation", "False acceptance among non-supported claims",
        [f"no N-03 (n={f[0]['n']})", f"N-03 (n={f[1]['n']})"],
        [100*x["count"]/x["n"] for x in f], "%")

    bad = {k: v for k, v in base["outcomes"].items() if k not in {"correct", "correct_abstain"}}
    bar("07-observed-failure-outcomes", "E2E failure outcomes", list(bad), list(bad.values()), "Cases")

    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, values in comparable.items():
        p50 = values["latency_ms"]["p50"]
        if p50 is not None:
            success = 100 * values["task_success"] / values["n"]
            ax.scatter(p50/1000, success, s=75, label=arm)
    ax.set(title="Shared QA subset", xlabel="Latency p50 (s)", ylabel="Task success (%)")
    ax.legend()
    save(fig, "08-accuracy-latency")


if __name__ == "__main__":
    main()
