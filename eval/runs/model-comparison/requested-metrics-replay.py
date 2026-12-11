import json
from collections import Counter
from pathlib import Path
from statistics import mean
from harness.common import read_jsonl, evidence_matches
from harness.metrics import (score_agent, executed_tasks, _items, _match_conditions, _numbers_present,
                             answer_text, VERDICTS_T02, VERDICTS_T04, blocks)
from harness.stats import macro_f1, percentile, mcnemar_exact

base = Path("eval/runs")
gold = {r["qid"]: r for r in read_jsonl("eval/labels/questions.jsonl")}
claim_gold = {r["pid"]: r["label"] for r in read_jsonl("eval/labels/claims.jsonl")}
run_names = ("release-e2e", "deepseek-master", "qwen-release-final", "deepseek-release-final")
routes = ("T-01", "T-02", "T-03", "T-04", "T-05", "multi", "needs_clarification", "unsupported_request")
def div(a,b): return a/b if b else None
def avg(xs):
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else None
def cls(pairs, labels):
    confusion = Counter(f"{g} → {p}" for g,p in pairs)
    f1, detail = macro_f1(pairs, labels)
    out = {}
    for label in labels:
        gold_n = sum(g==label for g,p in pairs)
        pred_n = sum(p==label for g,p in pairs)
        tp = sum(g==p==label for g,p in pairs)
        out[label] = {"support":gold_n, "predictions":pred_n, "tp":tp, "precision":div(tp,pred_n) if pred_n else (0.0 if gold_n else None),
                      "recall": div(tp,gold_n), "f1":detail[label]}
    return {"macro_f1":f1,"per_class":out,"confusion":dict(confusion),"accuracy":div(sum(g==p for g,p in pairs),len(pairs))}
def classification_route(q, r):
    expect = q.get("gold", {}).get("route") or q["task"]
    pred = executed_tasks(r)
    if len(pred) > 1: predicted = "multi"
    else: predicted = (pred or ["missing"])[0]
    return expect,predicted
def task_citations(rows):
    cited = [a for a in rows if a.get("citation_precision") is not None]
    return {"n_cited":len(cited), "precision_among_cited":avg([a.get("citation_precision") for a in cited]),
            "recall_among_cited":avg([a.get("citation_recall") for a in cited]),
            "recall_all_evidence_questions":avg([a.get("citation_recall") for a in rows])}
def per_run(name):
    data = read_jsonl(base/name/"exp04_agent__full.jsonl")
    assert len(data)==len(gold) and {r["qid"] for r in data}==set(gold)
    rows = [(gold[r["qid"]],r["result"] or {},score_agent(gold[r["qid"]],r,r["documents"])) for r in data]
    pairs = [classification_route(q,result) for q,result,row in rows]
    t01 = [(q,r,a) for q,r,a in rows if q["task"]=="T-01"]
    numeric = [(q,r,a) for q,r,a in t01 if q["answerable"]=="yes" and q["gold"].get("numbers")]
    neg = [a for q,r,a in t01 if q["answerable"]!="yes"]
    t02 = [(q,r,a) for q,r,a in rows if q["task"]=="T-02"]
    conds = [_match_conditions(q["gold"]["conditions"],_items(r,"checklist")) for q,r,a in t02]
    cond_pairs = [pair for pairs2 in conds for pair in pairs2]
    t03 = [(q,r,a) for q,r,a in rows if q["task"]=="T-03"]
    t04 = [(q,r,a) for q,r,a in rows if q["task"]=="T-04"]
    t05 = [(q,r,a) for q,r,a in rows if q["task"]=="T-05"]
    comparison = [a for q,r,a in t03 if q["answerable"]=="yes"]
    times = [r["wall_ms"] for r in data]
    status = Counter(r.get("thread_status","missing") for _,r,_ in rows)
    return {"routing":cls(pairs,routes), "exact_routing":sum(a["route_correct"] for _,_,a in rows),
        "clarification_route":sum(a["route_correct"] for q,r,a in rows if q["task"]=="ambiguous"),
        "multi_exact_order":sum(a.get("completed_in_order",False) for q,r,a in rows if q["task"]=="multi"),
        "e2e":{"strict":sum(a["task_success"] for _,_,a in rows),"outcomes":dict(Counter(a["outcome"] for _,_,a in rows)),
                "status":dict(status),"citations":task_citations([a for _,_,a in rows]),
                "wall_seconds":[percentile(times,percent)/1000 for percent in (.5,.95)],
                "declared_timeout":sum(r.get("status")=="timeout" for r in data)},
        "T-01":{"n":len(t01),"answer":sum(a["correct"] for _,_,a in t01),
                "numeric_counts":[sum(bool(a.get("answered")) and _numbers_present(q["gold"],answer_text(r)) for q,r,a in numeric),len(numeric)],
                "fact_coverage":avg([a.get("key_fact_recall") for _,_,a in t01]),
                "correct_abstention":[sum(a["outcome"]=="correct_abstain" for a in neg),len(neg)],
                "citations":task_citations([a for _,_,a in t01])},
        "T-02":{"condition_n":len(cond_pairs),"matched":sum(p!="missing" for g,p in cond_pairs),
                "all_conditions_matched":sum(all(p!="missing" for g,p in ps) for ps in conds),
                "condition_verdict":cls(cond_pairs,VERDICTS_T02),"citations":task_citations([a for _,_,a in t02])},
        "T-03":{"answerable":len(comparison),"comparison_correct":sum(a["correct"] and a["route_correct"] for a in comparison),
                "mismatch_rejected":sum(a["outcome"]=="correct_abstain" for q,r,a in t03 if q["answerable"]=="mismatch")},
        "T-04":{"classification":cls([pair for _,_,a in t04 for pair in a.get("verdict_pairs",[])],VERDICTS_T04),
                "citations":task_citations([a for _,_,a in t04])},
        "T-05":{"facts":avg([a.get("key_fact_recall") for _,_,a in t05]),"pages":avg([a.get("page_coverage") for _,_,a in t05]),
                "passages_with_citations":[sum(a.get("passages_cited",0) for _,_,a in t05),sum(a.get("passages",0) for _,_,a in t05)]},
        "pairs_success": {a["qid"]:a["task_success"] for _,_,a in rows}}
def retrieval():
    traces = read_jsonl(base/"release-retrieval/exp02_retrieval__trace.jsonl")
    out = {}
    for name in ("bm25", "context", "conditional_expansion", "always_expanded"):
        rows = []
        for entry in traces:
            q = gold[entry["qid"]]
            assert len(q["doc_ids"]) == 1
            trace = entry["trace"]
            actual = trace["expansion"]["result"] if name=="conditional_expansion" else (trace["expansion_always"] or trace["original"] if name=="always_expanded" else trace["original"])
            groups = q["evidence"]
            candidates = actual["candidates"]
            context = candidates if name=="bm25" else actual["context"]
            def matches(ev, block):
                return evidence_matches(ev,block["pages"],block["text"],q["doc_ids"][0])
            relevant = [any(matches(ev,x) for ev in groups) for x in candidates]
            covered = sum(any(matches(ev,x) for x in context) for ev in groups)
            rows.append((relevant,covered,len(groups)))
        out[name]={"n":len(rows),"precision_at_k":{k:mean(sum(r[:k])/k for r,_,_ in rows) for k in (1,3,5)},
                   "group_coverage":mean(c/n for _,c,n in rows),"groups_micro":[sum(c for _,c,_ in rows),sum(n for _,_,n in rows)]}
    return out
def oracle():
    out = {}
    for arm in ("no-n03","full"):
        rows = read_jsonl(base/"release-oracle"/f"oracle__{arm}.jsonl")
        pairs = [(claim_gold[r["pid"]],r.get("predicted") or "missing") for r in rows]
        out[arm]={"n":len(rows), **cls(pairs,VERDICTS_T04),
                  "far":[sum(g!="supported" and p=="supported" for g,p in pairs),sum(g!="supported" for g,p in pairs)],
                  "frr":[sum(g=="supported" and p in ("contradicted","insufficient") for g,p in pairs),sum(g=="supported" for g,p in pairs)],
                  "model_calls":sum(r["model_calls"] for r in rows)}
    return out
runs = {n:per_run(n) for n in run_names}
def paired(first,second):
    counts=Counter((a,runs[second]["pairs_success"][qid]) for qid,a in runs[first]["pairs_success"].items())
    return {"both":counts[True,True],"first_only":counts[True,False],"second_only":counts[False,True],
            "neither":counts[False,False],"mcnemar_p":mcnemar_exact(counts[True,False],counts[False,True])}
output={"retrieval":retrieval(),"oracle":oracle(),"paired":{"baseline_models":paired(*run_names[:2]),
        "candidate_models":paired(*run_names[2:])},"runs":runs}
print(json.dumps(output,ensure_ascii=False,indent=2))
