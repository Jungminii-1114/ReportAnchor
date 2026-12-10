"""Check whether Zoro-1's next-information choice depends on the order or the names of the candidates.

For every baseline case where the model is called, the same state and question are sent with the candidates in
every order (k! orders, k <= 3), and once more per order with neutral ids (`a`, `b`, `c`) instead of the
descriptive ids. A choice that follows the content stays the same in every row; a choice that follows the slot
lands on the same position instead.

    REPORTANCHOR_ZORO_URL=http://127.0.0.1:30001 REPORTANCHOR_ZORO_MODEL=trillionlabs/Zoro-1 \\
    REPORTANCHOR_ZORO_REVISION=<snapshot> python scripts/zoro_order_check.py --out docs/zoro-order-check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zoro_baseline import AMOUNTS, CASES, ds  # noqa: E402  (also puts the repo on sys.path)
import zoro_decide as zd  # noqa: E402

from rag.llm.zoro import ZoroClient  # noqa: E402

NEUTRAL = "abc"


def run_case(client: ZoroClient, limit, operator) -> dict | None:
    request = ds.BudgetRequest("경상운영비", (2024, 2025), limit, "백만원", operator)
    options = ds.candidates(AMOUNTS, request)
    if len(options.allowed) <= 1:
        return None
    state = zd.model_state(request, options)
    rows = []
    for order in permutations(options.allowed):
        for naming in ("descriptive", "neutral"):
            ids = list(order) if naming == "descriptive" else list(NEUTRAL[:len(order)])
            back = dict(zip(ids, order))
            sent = {qid: options.allowed[info] for qid, info in zip(ids, order)}
            choice = client.choose(state, zd.decision_question(state), sent)
            rows.append({"order": list(order), "naming": naming, "action": back[choice.action],
                         "position": ids.index(choice.action),
                         "probabilities": {back[k]: v for k, v in choice.probabilities.items()}})
    actions = {row["action"] for row in rows}
    spread = {info: round(max(r["probabilities"][info] for r in rows) - min(r["probabilities"][info] for r in rows), 3)
              for info in options.allowed}
    mean = {info: round(sum(r["probabilities"][info] for r in rows) / len(rows), 3) for info in options.allowed}
    return {"bound": f"{limit} {operator}", "focus": options.focus, "offered": list(options.allowed),
            "rows": rows, "consistent": len(actions) == 1, "actions": sorted(actions),
            "first_position": sum(r["position"] == 0 for r in rows), "n": len(rows),
            "chance_first": round(len(rows) / len(options.allowed), 2),
            "probability_spread": spread, "mean_probability": mean}


def markdown(report: dict) -> str:
    lines = ["# Zoro-1 후보 순서·이름 편향 확인", "",
             f"- 측정 시각: {report['measured_at']} · 모델 `{report['model']}` · 리비전 `{report['revision']}`",
             "- 모델을 부르는 사례마다 후보를 가능한 모든 순서로 보내고, 순서마다 설명적 ID와 중립 ID(a·b·c)로 한 번씩 보냈다.",
             "- 내용을 보고 고른다면 모든 행에서 같은 정보를 고른다. 자리를 보고 고른다면 같은 위치를 고른다.", "",
             "| 조건 | 초점 | 후보 수 | 요청 수 | 선택된 정보 | 일관 | 첫 자리 선택 (우연 기대) | 평균 확률 | 확률 변동폭(최대-최소) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in report["cases"]:
        mean = ", ".join(f"{k} {v:.2f}" for k, v in c["mean_probability"].items())
        spread = ", ".join(f"{k} {v:.2f}" for k, v in c["probability_spread"].items())
        lines.append(f"| {c['bound']} | {c['focus']} | {len(c['offered'])} | {c['n']} | {', '.join(c['actions'])} | "
                     f"{'예' if c['consistent'] else '아니오'} | {c['first_position']}/{c['n']} ({c['chance_first']}) | "
                     f"{mean} | {spread} |")
    lines += ["", "## 요청별 결과", ""]
    for c in report["cases"]:
        lines += [f"### {c['bound']} ({c['focus']})", "", "| 순서 | ID | 선택 | 위치 | 확률 |", "|---|---|---|---|---|"]
        for r in c["rows"]:
            probs = ", ".join(f"{k} {v:.2f}" for k, v in r["probabilities"].items())
            lines.append(f"| {' → '.join(r['order'])} | {r['naming']} | {r['action']} | {r['position'] + 1} | {probs} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="Output path prefix (.json and .md are written)")
    args = parser.parse_args()
    client = ZoroClient.from_env()
    if client is None:
        parser.error("Set REPORTANCHOR_ZORO_URL, REPORTANCHOR_ZORO_MODEL and REPORTANCHOR_ZORO_REVISION")
    cases = [case for limit, operator in CASES if (case := run_case(client, limit, operator))]
    report = {"measured_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "model": client.model,
              "revision": client.revision, "cases": cases}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.out.with_suffix(".md").write_text(markdown(report) + "\n", encoding="utf-8")
    print(json.dumps([{k: c[k] for k in ("bound", "actions", "consistent", "first_position", "n", "chance_first",
                                         "probability_spread")} for c in cases], ensure_ascii=False))


if __name__ == "__main__":
    main()
