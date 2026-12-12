"""Offline, version-pinned structure and citation audits. Never calls a model."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def normalize(s):
    # Do not join adjacent numeric cells. Preserve signs and thousands separators.
    s = unicodedata.normalize("NFKC", s).strip()
    return re.sub(r"\s+", lambda m: " " if s[m.start()-1].isdigit() and s[m.end()].isdigit() else "", s)


def key(row, col, value):
    return tuple(map(normalize, row)), tuple(map(normalize, col)), normalize(value)


def counts(gold, pred):
    tp = sum((gold & pred).values())
    return tp, sum(pred.values()) - tp, sum(gold.values()) - tp


def rates(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)


def structure(labels, predictions):
    gold, pred = defaultdict(Counter), defaultdict(Counter)
    for t in labels:
        page = (t["doc"], t["page"])
        for row, *vals in t["rows"]:
            for col, v in zip(t["columns"], vals, strict=True):
                if v is not None:
                    gold[page][key(row, col, v)] += 1
    seen = set()
    for d in predictions:
        if d["doc"] in seen:
            raise ValueError("duplicate prediction document")
        seen.add(d["doc"])
        for c in d["cells"]:
            page = (d["doc"], c["page"])
            if page in gold and c["value"].strip():
                pred[page][key(c["row"], c["col"], c["value"])] += 1
    if not gold or not {d for d, _ in gold} <= seen:
        raise ValueError("missing labels or prediction document")
    parts, errors = defaultdict(list), []
    for page, expected in gold.items():
        actual = pred[page]
        for label in (f"{page[0]}/{page[1]}", page[0], "total"):
            parts[label].append(counts(expected, actual))
        for tag, diff in (("fp", actual - expected), ("fn", expected - actual)):
            errors.extend(dict(doc=page[0], page=page[1], kind=tag, cell=k) for k in diff.elements())
    return {k: rates(*map(sum, zip(*v))) for k, v in parts.items()}, errors


def anchor(c, doc, allowed, versions, pages):
    if doc not in allowed or doc not in versions or c.get("document_version") != versions[doc]:
        return "wrong_document"
    page = c.get("page")
    if type(page) is not int or (doc, page) not in pages:
        return "wrong_page"
    q = normalize(c.get("quote") or "")
    if not q:
        return "empty"
    # A substring of 12,638 / 1.25 cannot support a citation of 2,638 / 25.
    pattern = (r"(?<!\d)(?<!\d[,.])" if q[0].isdigit() else "") + re.escape(q)
    if q[-1].isdigit():
        pattern += r"(?!\d|[,.]\d)"
    return "located" if re.search(pattern, pages[doc, page]) else "not_located"


def segments(x):
    if isinstance(x, dict):
        if "cite" in x:
            yield x
        for child in x.values():
            yield from segments(child)
    elif isinstance(x, list):
        for child in x:
            yield from segments(child)


def audit(runs, questions, versions, pages):
    stats, seen, review = defaultdict(Counter), set(), {}
    for r in runs:
        qid = r["qid"]
        q = questions[qid]
        run = (qid, r["repeat"])
        if run in seen:
            raise ValueError("duplicate run")
        seen.add(run)
        answer = ((r.get("result") or {}).get("answer") or {})
        citations = answer.get("citations") or []
        links = defaultdict(list)
        for s in segments(answer.get("blocks", [])):
            for n in set(s["cite"] or []):
                links[n].append({k: v for k, v in s.items() if k != "cite"})
        ids = [c["n"] for c in citations]
        if len(set(ids)) != len(ids):
            raise ValueError("ambiguous citation number")
        groups = ["total", q["task"]]
        for group in groups:
            stats[group].update(runs=1, cited_runs=int(bool(ids)), dangling=len(set(links)-set(ids)))
        for c in citations:
            doc = r["documents"].get(c["document_id"])
            status = anchor(c, doc, q["doc_ids"], versions, pages)
            claims = links[c["n"]]
            for group in groups:
                stats[group].update([status])
                stats[group].update(citations=1, unlinked=int(not claims), pairs=len(claims))
            for claim in claims or [None]:
                item = dict(qid=qid, question=q["question"], claim=claim, doc=doc,
                            version=c.get("document_version"), page=c.get("page"),
                            quote=c.get("quote"), anchor=status)
                uid = sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
                entry = review.setdefault(uid, dict(id=uid, **item, occurrences=[], verdict="", reason=""))
                entry["occurrences"].append([r["repeat"], c["n"]])
    for group, values in stats.items():
        values["location_rate"] = values["located"]/values["citations"] if values["citations"] else None
    return dict(stats), list(review.values())


def adjudicate(review, labels):
    """Each distinct claim/quote pair is reviewed once, weighted by actual use."""
    decisions = {}
    for row in labels:
        if (row["id"] in decisions or row["verdict"] not in {"supports", "contradicts", "insufficient"}
                or not row["reason"].strip()):
            raise ValueError("invalid/duplicate adjudication")
        decisions[row["id"]] = row["verdict"]
    if set(decisions) - {r["id"] for r in review if r["claim"]}:
        raise ValueError("stale or unlinked review id")
    total = correct = pending = 0
    for r in review:
        weight = len(r["occurrences"])
        total += weight
        if r["claim"] and r["id"] not in decisions:
            pending += weight
        if r["anchor"] == "located" and decisions.get(r["id"]) == "supports":
            correct += weight
    return dict(correct=correct, total=total, pending=pending,
                accuracy=correct/total if total and not pending else None)


def consensus(review, first, second):
    """Only independent agreements count, unless a reviewer explicitly settles a dispute."""
    adjudicate(review, first)
    adjudicate(review, second)
    a = {r["id"]: r for r in first}
    b = {r["id"]: r for r in second}
    agreed, unresolved = [], []
    for row in review:
        uid = row["id"]
        if uid in a and uid in b and a[uid]["verdict"] == b[uid]["verdict"]:
            agreed.append(a[uid])
        else:
            unresolved.append(dict(row, first=a.get(uid, {}).get("verdict"),
                                   second=b.get(uid, {}).get("verdict")))
    return agreed, unresolved


def main():
    import pymupdf
    p = argparse.ArgumentParser()
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reviews", type=Path)
    p.add_argument("--second-reviews", type=Path)
    p.add_argument("--repeat", type=int, default=3)
    a = p.parse_args()
    if a.repeat < 1:
        p.error("repeat must be positive")
    if a.second_reviews and (not a.reviews or a.reviews.resolve() == a.second_reviews.resolve()):
        p.error("two separate review directories required")
    if any(d and a.out.resolve() == d.resolve() for d in (a.reviews, a.second_reviews)):
        p.error("write results separately from completed reviews")
    if len({r.name for r in a.runs}) != len(a.runs):
        p.error("run directory names must be unique")
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    def load(path):
        manifest[str(path.name if path.parent == ROOT/"labels" else path.parent.name+"/"+path.name)] = digest(path)
        return list(rows(path))
    def emit(name, records):
        with (a.out/name).open("w", encoding="utf-8") as f:
            for r in records:
                print(json.dumps(r, ensure_ascii=False), file=f)
    gold = load(ROOT/"labels/structure_pages.jsonl")
    questions = {q["qid"]: q for q in load(ROOT/"labels/questions.jsonl")}
    docs = json.loads((ROOT/"docs.json").read_text(encoding="utf-8"))
    pages, versions = {}, {}
    for doc in {d for q in questions.values() for d in q["doc_ids"]}:
        file = a.eval_dir/docs[doc]["file"]
        versions[doc] = digest(file)
        if versions[doc] != docs[doc]["sha256"]:
            raise ValueError(f"wrong PDF version {doc}")
        with pymupdf.open(file) as pdf:
            for page in pdf:
                pages[doc, page.number+1] = normalize(page.get_text())
    report = dict(inputs=manifest, versions=versions, pymupdf=pymupdf.VersionBind, tables={}, citations={})
    for arm in ["b1", "docling"]:
        result, errors = structure(gold, load(a.tables/f"exp01_tables__{arm}.jsonl"))
        report["tables"][arm] = result
        emit(f"{arm}-diff.jsonl", errors)
    for run in a.runs:
        raw = load(run/"exp04_agent__full.jsonl")
        if Counter(r["qid"] for r in raw) != Counter({q: a.repeat for q in questions}):
            raise ValueError(f"expected {a.repeat} repeats per question")
        result, review = audit(raw, questions, versions, pages)
        name = run.name+"-review.jsonl"
        decisions = load(a.reviews/name) if a.reviews else []
        if a.second_reviews:
            decisions, disputed = consensus(review, decisions, load(a.second_reviews/name))
            emit(run.name+"-disputes.jsonl", disputed)
            result["disputes"] = len(disputed)
        for name_key, subset in {
                "semantic": review,
                "verbatim": [r for r in review if (r["claim"] or {}).get("text") == r["quote"]],
                "non_verbatim": [r for r in review if (r["claim"] or {}).get("text") != r["quote"]],
        }.items():
            ids = {r["id"] for r in subset}
            labels = decisions if name_key == "semantic" else [r for r in decisions if r["id"] in ids]
            result[name_key] = adjudicate(subset, labels)
            if result["total"]["dangling"]:
                result[name_key]["accuracy"] = None
        report["citations"][run.name] = result
        if not (a.out/name).exists():
            emit(name, review)
        elif list(rows(a.out/name)) != review:
            raise ValueError("review sheet changed or stale, use a fresh output directory")
    (a.out/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: v["total"] for group in ("tables", "citations")
                      for k, v in report[group].items()}, indent=2))


if __name__ == "__main__":
    main()
