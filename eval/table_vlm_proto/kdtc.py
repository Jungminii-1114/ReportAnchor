"""K-DTCBench(문서·표·차트 4지선다 240문항) — 2계층 보조 지표.

CC BY-NC 4.0: 비상업 내부 평가에만 쓴다. 값은 지어낸 합성 데이터라 '그림 이해력' 참고치로만 본다.
"""
from __future__ import annotations

import base64
import csv
from pathlib import Path

from .vlm_client import DEFAULT_MODEL, VlmClient, VlmRequest

PROMPT = ("Answer the question using only the image. Choose exactly one option (A, B, C, or D). Do not guess.\n"
          "Question: {q}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\n"
          'Return only a JSON object: {{"answer": "A|B|C|D"}}')


def load_items(tsv: Path) -> list[dict]:
    csv.field_size_limit(10 ** 9)
    with tsv.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def select(items: list[dict], per_category: int | None) -> list[dict]:
    """범주별 앞에서부터 per_category개(None이면 전부). 결정적."""
    if per_category is None:
        return items
    out, seen = [], {}
    for it in items:
        k = it["category"]
        if seen.get(k, 0) < per_category:
            out.append(it)
            seen[k] = seen.get(k, 0) + 1
    return out


def ask(client: VlmClient, item: dict, model: str = DEFAULT_MODEL) -> dict:
    """문항을 요청하고 호출 예외와 보기 밖 응답을 구분한다."""
    img = base64.b64decode(item["image"])
    req = VlmRequest(task="chart_qa", prompt=PROMPT.format(q=item["question"], A=item["A"], B=item["B"],
                                                         C=item["C"], D=item["D"]), images=[img], model=model)
    res = client.complete(req)
    raw = str(res.data.get("answer", "")).strip().upper()
    pred = raw if raw in {"A", "B", "C", "D"} else None
    return {"index": item["index"], "category": item["category"], "pred": pred, "gold": item["answer"],
            "correct": pred is not None and pred == item["answer"], "invalid": pred is None, "source": res.source}


def score(rows: list[dict]) -> dict:
    out = {"items": len(rows), "accuracy": None, "by_category": {}, "invalid_answers": sum(r["pred"] is None for r in rows)}
    if rows:
        out["accuracy"] = round(sum(r["correct"] for r in rows) / len(rows), 4)
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        out["by_category"][cat] = {"items": len(rs), "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4)}
    return out
