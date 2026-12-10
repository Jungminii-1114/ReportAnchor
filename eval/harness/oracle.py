"""Run N-03 against identical, hash-pinned PDF page text in both offline evaluation arms."""
from dataclasses import asdict
import time

from .common import groups_satisfied, term_groups


def oracle_claim(pair, document, text, client, *, verify):
    from rag.contracts import DraftClaim, EvidenceBundle, EvidenceItem, ReviewDraft
    from rag.nodes.verify_grounding import VerifyGroundingNode

    ref = pair["pid"]
    if not groups_satisfied(term_groups(pair["terms"]), text):
        return {"pid": ref, "status": "source_missing", "predicted": None, "model_calls": 0}
    item = EvidenceItem(f"{document['key']}:{pair['page']}", document["key"], document["sha256"], 1,
                        text, [{"pdf_page": pair["page"]}], False)
    draft = ReviewDraft(ref, [DraftClaim(ref, pair["claim"], [item.chunk_id])], [])
    bundle = EvidenceBundle(ref, [item], "oracle-pdf-page-v1")
    started = time.monotonic()
    if verify:
        result = VerifyGroundingNode(client).run(ref, draft, bundle)
        checks = result.data.checks if result.data else []
        verdict = checks[0].verdict.value if checks else None
        calls = result.diagnostics.get("call_model")
        call_count = (calls.count or 0) + len(calls.failed_items or []) if calls else 0
        trace = asdict(result)
    else:
        verdict, call_count, trace = "supported", 0, None
    return {"pid": ref, "status": "completed" if verdict else "error", "predicted": verdict,
            "model_calls": call_count, "wall_ms": round((time.monotonic() - started) * 1000),
            "trace": trace, "engine_input": {"draft": asdict(draft), "bundle": asdict(bundle)}}


def run_oracle(args, docs, pairs, destination, done, append_jsonl):
    import pymupdf
    from rag.llm.ollama_client import OllamaClient

    client = OllamaClient(args.model, "http://127.0.0.1:11434", timeout=45)
    seen = {}
    for pair in pairs:
        key, page = pair["doc"], pair["page"]
        if (key, page) not in seen:
            with pymupdf.open(docs[key]["path"]) as pdf:
                seen[key, page] = pdf[page - 1].get_text()
        if (pair["pid"],) in done:
            continue
        record = oracle_claim(pair, docs[key], seen[key, page], client, verify=args.arm == "full")
        append_jsonl(destination, dict(record, arm=args.arm))
        print(f"{pair['pid']} {record['status']} {record['predicted']}", flush=True)
