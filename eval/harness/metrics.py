"""실험별 채점 함수. 모두 순수 함수라 저장된 실행 결과만으로 다시 계산할 수 있다."""
from __future__ import annotations

import re
from typing import Any

from .common import evidence_matches, groups_satisfied, norm, term_groups

TOOL_LABELS = {"문서 질의": "T-01", "기준 검토": "T-02", "정량 비교": "T-03", "주장 검증": "T-04", "문서 전체 요약": "T-05"}
GOLD_ROUTE = {"chat": {"general_chat"}, "unsupported": {"unsupported_request", "needs_clarification"}}
ANSWERED = ("complete", "partial")
VERDICTS_T02 = ("met", "not_met", "undetermined")
VERDICTS_T04 = ("supported", "contradicted", "insufficient")


# ---------------------------------------------------------------- 실험 02: 검색
def _hit(evidence: list[dict], item: dict) -> list[bool]:
    return [evidence_matches(ev, item.get("pages") or [], item.get("text", "")) for ev in evidence]


def rank_metrics(evidence: list[dict], candidates: list[dict], ks=(1, 3, 5)) -> dict:
    """후보 기준: Recall@k(필수 근거 하나라도), MRR, 필수 근거 전부 확보(all@k)."""
    hits = [_hit(evidence, c) for c in candidates]
    first = next((index for index, row in enumerate(hits, 1) if any(row)), None)
    out = {"mrr": 1 / first if first else 0.0, "first_hit_rank": first}
    for k in ks:
        top = hits[:k]
        out[f"recall@{k}"] = any(any(row) for row in top)
        out[f"all@{k}"] = bool(evidence) and all(any(row[i] for row in top) for i in range(len(evidence)))
    return out


def context_metrics(evidence: list[dict], candidates: list[dict], context: list[dict]) -> dict:
    """문맥 복원 뒤: N-03에 넘어가는 근거 문맥 안에 필수 근거가 모두 있는가, 후보에서 잃은 근거는 몇 개인가."""
    in_candidates = [any(evidence_matches(ev, c.get("pages") or [], c.get("text", "")) for c in candidates) for ev in evidence]
    in_context = [any(evidence_matches(ev, c.get("pages") or [], c.get("text", "")) for c in context) for ev in evidence]
    lost = sum(1 for a, b in zip(in_candidates, in_context) if a and not b)
    return {"context_all": bool(evidence) and all(in_context),
            "context_any": any(in_context),
            "context_lost": lost, "candidate_groups": sum(in_candidates)}


def score_retrieval(question: dict, trace: dict, k: int = 5) -> dict:
    evidence = question.get("evidence") or []
    original = trace["original"]
    expansion = trace["expansion"]
    always = trace.get("expansion_always") or original
    arms = {
        "baseline": {**rank_metrics(evidence, original["candidates"]),
                     "context_all": None},
        "v1_context": {**rank_metrics(evidence, original["candidates"]),
                       **context_metrics(evidence, original["candidates"], original["context"])},
        "v2_expansion": {**rank_metrics(evidence, expansion["result"]["candidates"]),
                         **context_metrics(evidence, expansion["result"]["candidates"], expansion["result"]["context"])},
        "diag_always_expand": {**rank_metrics(evidence, always["candidates"]),
                               **context_metrics(evidence, always["candidates"], always["context"])},
    }
    # Baseline에는 문맥 복원이 없으므로 "필수 근거 확보율"은 후보 상위 k개 기준이다.
    arms["baseline"]["context_all"] = arms["baseline"].get(f"all@{k}")
    return dict(qid=question["qid"], paraphrase_of=question.get("paraphrase_of"),
                first_empty=not original["candidates"], triggered=expansion["triggered"],
                rescued=expansion["triggered"] and arms["v2_expansion"]["context_all"] and not arms["v1_context"]["context_all"],
                arms=arms)


# ---------------------------------------------------------------- 실험 04: 업무
def blocks(result: dict) -> list[dict]:
    return ((result or {}).get("answer") or {}).get("blocks") or []


def answer_text(result: dict) -> str:
    parts = [str((result or {}).get("summary_text") or "")]
    for block in blocks(result):
        kind = block.get("type")
        if kind == "paragraph":
            parts += [s.get("text", "") for s in block.get("segments") or []]
        elif kind == "checklist":
            parts.append(block.get("summary", ""))
            parts += [f"{i.get('label', '')} {i.get('detail') or ''}" for i in block.get("items") or []]
        elif kind == "comparison":
            parts += [s.get("text", "") for s in block.get("sentence") or []]
            parts.append(((block.get("formula") or {}).get("display")) or "")
        elif kind == "claim_verdicts":
            parts += [i.get("statement", "") for i in block.get("items") or []]
        elif kind == "document_summary":
            parts += [p.get("text", "") for sec in block.get("sections") or [] for p in sec.get("passages") or []]
    return "\n".join(part for part in parts if part)


def executed_tasks(result: dict) -> list[str]:
    """여러 작업 응답은 `[작업명]` 문단으로 나뉜다. 그 순서를 실행 순서로 본다."""
    tasks = []
    for block in blocks(result):
        if block.get("type") == "paragraph":
            segments = block.get("segments") or []
            if len(segments) == 1 and (m := re.fullmatch(r"\[(.+)\]", segments[0].get("text", "").strip())):
                if m.group(1) in TOOL_LABELS:
                    tasks.append(TOOL_LABELS[m.group(1)])
    if len(tasks) >= 2:
        return tasks
    route = (result or {}).get("route")
    return [route] if route else []


def route_correct(question: dict, result: dict) -> bool:
    gold = question.get("gold") or {}
    executed = executed_tasks(result)
    if gold.get("route"):
        return bool(executed) and executed[0] == gold["route"]
    task = question["task"]
    if task == "multi":
        return executed == list(gold.get("tasks") or [])
    if task in GOLD_ROUTE:
        return bool(executed) and executed[0] in GOLD_ROUTE[task]
    return executed == [task]


def _items(result: dict, kind: str) -> list[dict]:
    return [item for block in blocks(result) if block.get("type") == kind for item in block.get("items") or []]


def _match_conditions(gold_conditions: list[dict], items: list[dict]) -> list[tuple[str, str]]:
    """T-02: 정답 조건마다 가장 잘 맞는 체크리스트 항목의 판정을 짝짓는다. 못 찾으면 'missing'."""
    pairs, used = [], set()
    for condition in gold_conditions:
        groups = term_groups(condition.get("terms")) or [[condition.get("text", "")]]
        best = None
        for index, item in enumerate(items):
            if index in used:
                continue
            label = f"{item.get('label', '')} {item.get('detail') or ''}"
            if groups_satisfied(groups, label) or (norm(item.get("label")) and norm(item.get("label")) in norm(condition.get("text"))):
                best = index
                break
        if best is None:
            pairs.append((condition["verdict"], "missing"))
        else:
            used.add(best)
            pairs.append((condition["verdict"], items[best].get("verdict")))
    return pairs


def _key_fact_recall(gold: dict, text: str) -> float | None:
    facts = gold.get("key_facts") or []
    if not facts:
        return None
    # 문자열 사실은 그 문구 하나, 목록 사실은 용어 묶음(예: ["주관기관", ["중소", "중견"]])으로 본다.
    found = sum(1 for fact in facts if groups_satisfied([[fact]] if isinstance(fact, str) else term_groups(fact), text))
    return found / len(facts)


def _numbers_present(gold: dict, text: str) -> bool | None:
    numbers = gold.get("numbers") or []
    if not numbers:
        return None
    body = norm(text)
    return all(re.search(r"(?<![\d.])" + re.escape(norm(number)) + r"(?!\d|\.\d)", body)
               for number in numbers)


def citation_scores(question: dict, result: dict, doc_keys: dict[str, str]) -> dict:
    """쪽 단위 인용 정확도. precision: 인용 중 정답 근거 쪽을 가리키는 비율. recall: 정답 근거 중 인용된 비율."""
    evidence = question.get("evidence") or []
    citations = ((result or {}).get("answer") or {}).get("citations") or []
    if not evidence:
        return {"citation_precision": None, "citation_recall": None, "quote_recall": None,
                "citations": len(citations)}
    if not citations:
        return {"citation_precision": None, "citation_recall": 0.0, "quote_recall": 0.0, "citations": 0}
    docs = question.get("doc_ids") or []

    def wanted(ev):
        pages = ev.get("pages") or ([ev["page"]] if ev.get("page") else [])
        targets = [ev["doc"]] if ev.get("doc") else docs
        return {(doc, page) for doc in targets for page in pages}

    gold_pages = set().union(*(wanted(ev) for ev in evidence))
    cited = {(doc_keys.get(c.get("document_id")), c.get("page")) for c in citations}
    precision = sum(1 for c in citations if (doc_keys.get(c.get("document_id")), c.get("page")) in gold_pages) / len(citations)
    recall = sum(1 for ev in evidence if wanted(ev) & cited) / len(evidence)
    quote_recall = sum(any((doc_keys.get(c.get("document_id")), c.get("page")) in wanted(ev)
                           and evidence_matches(ev, [c["page"]], c.get("quote", ""))
                           for c in citations) for ev in evidence) / len(evidence)
    return {"citation_precision": precision, "citation_recall": recall, "quote_recall": quote_recall,
            "citations": len(citations)}


def score_agent(question: dict, run: dict, doc_keys: dict[str, str]) -> dict:
    """질문 하나의 실행 하나를 채점한다. outcome: correct / wrong / correct_abstain / over_abstain / failed."""
    gold = question.get("gold") or {}
    result = run.get("result") or {}
    task, answerable = question["task"], question.get("answerable", "yes")
    status = result.get("thread_status")
    text = answer_text(result)
    row: dict[str, Any] = dict(qid=question["qid"], task=task, answerable=answerable, repeat=run.get("repeat", 0),
                               status=status, route=result.get("route"), executed=executed_tasks(result),
                               route_correct=route_correct(question, result) if result else False,
                               wall_ms=run.get("wall_ms"), split=question.get("split"),
                               evidence_type=question.get("evidence_type"))
    if run.get("status") != "completed" or not result or status in {"error", "failed"}:
        row.update(outcome="failed", correct=False, task_success=False)
        return row
    answered = status in ANSWERED
    if task == "T-01" and answered:
        answered = bool(result.get("verified_claims")) or bool(text.strip())
    row["answered"] = answered
    correct = None
    if task == "T-01":
        row["key_fact_recall"] = _key_fact_recall(gold, text)
        numbers = _numbers_present(gold, text)
        correct = (row["key_fact_recall"] == 1.0 if row["key_fact_recall"] is not None else True) and numbers is not False
    elif task == "T-02":
        pairs = _match_conditions(gold.get("conditions") or [], _items(result, "checklist"))
        row["verdict_pairs"] = pairs
        correct = bool(pairs) and all(g == p for g, p in pairs)
        if gold.get("answer"):
            row["overall_answer"] = gold["answer"]
    elif task == "T-03":
        numbers = _numbers_present(gold, text)
        row["numbers_correct"] = numbers
        correct = bool(numbers) and any(b.get("type") == "comparison" for b in blocks(result))
    elif task == "T-04":
        predicted = [item.get("verdict") for item in _items(result, "claim_verdicts")]
        expected = list(gold.get("verdicts") or [])
        row["verdict_pairs"] = [(g, predicted[i] if i < len(predicted) else "missing") for i, g in enumerate(expected)]
        correct = bool(expected) and all(g == p for g, p in row["verdict_pairs"])
    elif task == "T-05":
        summary = next((b for b in blocks(result) if b.get("type") == "document_summary"), None)
        row["key_fact_recall"] = _key_fact_recall(gold, text)
        if summary:
            row["page_coverage"] = (summary["examined_count"] / summary["page_count"]) if summary.get("page_count") else None
            row["unavailable_pages"] = len(summary.get("unavailable_pages") or [])
            passages = [p for sec in summary.get("sections") or [] for p in sec.get("passages") or []]
            row["passages"] = len(passages)
            row["passages_cited"] = sum(1 for p in passages if p.get("cite"))
        threshold = gold.get("min_key_fact_recall", 0.6)
        correct = summary is not None and (row["key_fact_recall"] or 0) >= threshold
    elif task == "multi":
        row["completed_in_order"] = row["executed"] == list(gold.get("tasks") or [])
        recall = _key_fact_recall(gold, text)
        row["key_fact_recall"] = recall
        correct = row["completed_in_order"] and answered and (recall is None or recall == 1.0)
    else:  # chat / unsupported: 경로가 맞으면 정답
        correct = row["route_correct"]
        answered = task == "chat" and answered
        row["answered"] = answered
    row.update(citation_scores(question, result, doc_keys))
    if task in {"ambiguous", "unsupported"}:
        outcome = "correct_abstain" if correct and not answered else "wrong"
    elif answerable == "yes":
        outcome = ("correct" if correct else "wrong") if answered else "over_abstain"
    else:
        outcome = "correct_abstain" if not answered and row["route_correct"] else "wrong"
    row["outcome"] = outcome
    row["correct"] = outcome in ("correct", "correct_abstain")
    requires_evidence = answerable == "yes" and bool(question.get("evidence"))
    citation_ok = (row["citation_precision"] == row["citation_recall"] == row["quote_recall"] == 1.0
                   if requires_evidence else True)
    row["task_success"] = row["correct"] and row["route_correct"] and citation_ok
    return row


# ---------------------------------------------------------------- 실험 03: 검증
def claim_rows(question: dict, run: dict) -> list[dict]:
    """실제 답변의 주장 목록(공개+보류). 보류된 주장 문장은 엔진 원본 상태(captured)에서 찾는다."""
    result = run.get("result") or {}
    published = {norm(c.get("claim_text")): c for c in result.get("verified_claims") or []}
    drafted: dict[str, str] = {}

    def walk(value):
        if isinstance(value, dict):
            if isinstance(value.get("claim_text"), str) and value.get("claim_id"):
                drafted.setdefault(norm(value["claim_text"]), value["claim_text"])
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(run.get("captured") or [])
    for key, claim in published.items():
        drafted.setdefault(key, claim["claim_text"])
    return [dict(qid=question["qid"], repeat=run.get("repeat", 0), task=question["task"], claim_text=text,
                 published=key in published) for key, text in drafted.items()]


def score_controlled_claim(pair: dict, run: dict) -> dict:
    result = run.get("result") or {}
    items = _items(result, "claim_verdicts")
    routed = (result.get("route") == "T-04")
    predicted = items[0].get("verdict") if routed and items else ("routing_error" if not routed else "missing")
    return dict(pid=pair["pid"], repeat=run.get("repeat", 0), gold=pair["label"], predicted=predicted,
                variant=pair.get("variant", "original"), source_pid=pair.get("source_pid"), routed=routed,
                published_unsupported=pair["label"] != "supported" and predicted == "supported",
                over_held=pair["label"] == "supported" and predicted != "supported", wall_ms=run.get("wall_ms"))


# ---------------------------------------------------------------- 실험 01: 표
def _contains_all(gold_path: list[str], predicted_path: list[str]) -> bool:
    body = norm(" ".join(predicted_path))
    return all(norm(part) in body for part in gold_path if part)


def _last_matches(gold_path: list[str], predicted_path: list[str]) -> bool:
    if not gold_path:
        return True
    return norm(gold_path[-1]) in norm(" ".join(predicted_path))


def score_table_cell(gold: dict, dump: dict) -> dict:
    """정답 셀 하나를 비교군 덤프(cells, page_text)와 대조한다."""
    page = gold["page"]
    value = norm(gold["value"])
    cells = [c for c in dump.get("cells") or [] if c.get("page") == page and norm(c.get("value")) == value]
    page_text = dump.get("page_text", {}).get(str(page), "")
    row_path, col_path = list(gold.get("row") or []), list(gold.get("col") or [])
    strict = [c for c in cells if _contains_all(row_path, c.get("row") or []) and _contains_all(col_path, c.get("col") or [])]
    lenient = [c for c in cells if _last_matches(row_path, c.get("row") or []) and _last_matches(col_path, c.get("col") or [])]
    best = (strict or lenient or cells or [None])[0]
    unit_state = None
    if gold.get("unit"):
        if best is None:
            unit_state = "no_cell"
        elif not best.get("unit"):
            unit_state = "missing"
        else:
            unit_state = "correct" if norm(gold["unit"]) in norm(best["unit"]) else "wrong"
    colocated = any(value in norm(line) and (not row_path or norm(row_path[-1]) in norm(line))
                    for line in page_text.splitlines())
    return dict(cid=gold["cid"], doc=gold["doc"], page=page, table_kind=gold.get("table_kind", "native"),
                value_in_text=value in norm(page_text), value_in_cells=bool(cells),
                cell_strict=bool(strict), cell_lenient=bool(lenient), colocated=colocated,
                unit_expected=bool(gold.get("unit")), unit_state=unit_state,
                unit_in_text=bool(gold.get("unit")) and norm(gold["unit"]) in norm(page_text),
                review_required=bool(best and best.get("review_required")))


def evidence_group_recall(question: dict, chunks: list[dict] | None) -> bool | None:
    """한 질문에 필요한 근거 묶음이 모두 '하나의 청크 안에' 함께 있는가(표 질문의 값+머리+단위)."""
    if chunks is None:
        return None
    evidence = question.get("evidence") or []
    if not evidence:
        return None
    return any(all(evidence_matches(ev, c.get("pages") or [], c.get("text", "")) for ev in evidence) for c in chunks)
