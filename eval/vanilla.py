"""A small, explicit Kiwi/BM25 + Ollama baseline on the same retrieval trace."""
import argparse
import json
from pathlib import Path
import sys
import time
from urllib.error import URLError

from harness.common import EVAL_DIR, append_jsonl, read_jsonl, sha256_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--only", required=True, help="Comma-separated case IDs")
    parser.add_argument("--model", default="qwen2.5:3b")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from rag.llm.ollama_client import OllamaClient

    prompts = {
        "instruction": "Answer the Korean question from the text only. Use Korean for answer. "
                       "Return JSON with answer (string), citations (list of passage numbers) and "
                       "abstain (boolean). Abstain if the passages do not answer the question.",
    }
    out = EVAL_DIR / "runs/release-vanilla"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "predictions.jsonl"
    done = {row["qid"] for row in read_jsonl(path)} if path.exists() else set()
    qpath = EVAL_DIR / "labels/questions.jsonl"
    questions = {row["qid"]: row for row in read_jsonl(qpath)}
    trace_file = EVAL_DIR / "runs/release-retrieval/exp02_retrieval__trace.jsonl"
    traces = {row["qid"]: row["trace"]["original"]["candidates"] for row in read_jsonl(trace_file)}
    (out / "meta.json").write_text(json.dumps({
        "model": args.model, "questions_sha256": sha256_file(qpath), "retrieval_sha256": sha256_file(trace_file),
        "endpoint": "http://127.0.0.1:11434", "prompt": prompts, "top_k": 5,
    }, indent=2) + "\n")
    model = OllamaClient(args.model, "http://127.0.0.1:11434", timeout=45)
    for qid in args.only.split(","):
        if qid in done:
            continue
        cases = traces.get(qid, [])[:5]
        payload = {"question": questions[qid]["question"], "passages": [
            {"n": i, "pages": row.get("pages"), "text": row["text"]} for i, row in enumerate(cases, 1)
        ]}
        started = time.monotonic()
        raw = None
        try:
            raw = model.chat([{"role": "system", "content": prompts["instruction"]},
                              {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                             response_format="json")
            data = json.loads(raw)
            if not (isinstance(data["answer"], str) and type(data["abstain"]) is bool
                    and isinstance(data["citations"], list)
                    and all(type(i) is int and 1 <= i <= len(cases) for i in data["citations"])):
                raise ValueError("invalid answer fields")
            status, error = "completed", None
        except (ValueError, KeyError, TypeError, URLError) as exc:
            data, status, error = None, "error", type(exc).__name__
        append_jsonl(path, dict(qid=qid, status=status, error=error, output=data, raw=raw,
                                citations=[cases[i-1] for i in data["citations"]] if data else [],
                                wall_ms=round((time.monotonic() - started) * 1000)))
        print(qid, status, flush=True)


if __name__ == "__main__":
    main()
