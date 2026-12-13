"""ReportAnchor 성능 평가 실행기. 엔진을 돌려 원본 출력만 남긴다(채점은 score.py).

    python eval/run_eval.py check
    python eval/run_eval.py retrieval                        # 실험 02 (기본 BM25는 모델 불필요)
    python eval/run_eval.py tables --arm ours                # 실험 01 (자료함 추출 결과)
    python eval/run_eval.py tables --arm b1                  # 실험 01 (PyMuPDF find_tables)
    python eval/run_eval.py agent --arm full --repeat 3 --provider cloud --model deepseek-v4.1-flash
    python eval/run_eval.py claims --arm no-n03 --provider cloud --model deepseek-v4.1-flash

출력: eval/runs/<run-id>/<실험>__<arm>.jsonl, meta.json. 같은 파일에 이미 있는 (질문, 반복)은 건너뛰므로
중간에 멈춰도 같은 명령을 다시 실행하면 이어서 돈다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness.common import (EVAL_DIR, LABEL_FILES, REPO_DIR, EvalParser, append_jsonl, display_path,  # noqa: E402
                            check_run_identity, load_manifest, manifest_entries, read_jsonl, sha256_file, validate_questions)
from harness.visuals import visual_blocks, visual_targets  # noqa: E402


def _done(path: Path, key_fields: tuple[str, ...]) -> set[tuple]:
    if not path.exists():
        return set()
    return {tuple(row.get(field) for field in key_fields) for row in read_jsonl(path)}


def _meta(args, run_dir: Path, experiment: str, extra: dict) -> int:
    """실행 정보를 추가하고 이후 집계에 사용할 runs 배열의 위치를 반환한다."""
    from harness.engine import git_commit
    path = run_dir / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": []}
    labels = {}
    for name in LABEL_FILES:
        file = getattr(args, name, None)
        if file and Path(file).exists():
            resolved = Path(file).resolve()
            label_path = str(resolved.relative_to(REPO_DIR)) if resolved.is_relative_to(REPO_DIR) else str(file)
            labels[name] = {"file": display_path(file) if args.pack else label_path, "sha256": sha256_file(file)}
    if args.pack:
        extra.update(pack_name=Path(args.pack).resolve().name, pack_dir=display_path(args.pack))
        extra.setdefault("doc_ids", sorted(extra.get("documents", {})))
    meta["runs"].append(dict(experiment=experiment, arm=getattr(args, "arm", None), name=_name(args),
                             started_at=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                             engine_repo=display_path(args.repo) if args.pack else str(Path(args.repo).resolve()),
                             engine_commit=git_commit(Path(args.repo)),
                             harness_commit=git_commit(REPO_DIR), python=platform.python_version(),
                             labels=labels, **extra))
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_meta(run_dir, meta)
    return len(meta["runs"]) - 1


def _write_meta(run_dir: Path, meta: dict) -> None:
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _retrieval_meta(engine) -> dict:
    """설정한 검색 방식과 실제로 쓴 검색 방식을 함께 남긴다.

    시작할 때 임베딩 주소가 거부되면 자료함은 BM25로 실행된다. 그 경우 `retrieval_mode`는 bm25,
    `configured_retrieval_mode`는 설정값이 되고 모든 질문이 대체 검색으로 집계된다.
    """
    settings = engine.settings
    # --repo로 지정한 과거 엔진에는 검색 설정이 없고 BM25만 지원한다.
    configured = getattr(settings, "retrieval_mode", "bm25")
    effective = getattr(getattr(engine, "workspace", None), "retrieval_mode", None)
    effective = effective if isinstance(effective, str) else configured
    return dict(retrieval_mode=effective, configured_retrieval_mode=configured,
                reranker_mode=getattr(settings, "reranker_mode", "none"),
                embed_model=getattr(settings, "embed_model", None), dense_fallback_count=0)


def _startup_fallback(meta: dict) -> bool:
    return meta["configured_retrieval_mode"] != "bm25" and meta["retrieval_mode"] == "bm25"


def _record_dense_fallback(run_dir: Path, run_index: int) -> None:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    meta["runs"][run_index]["dense_fallback_count"] += 1
    _write_meta(run_dir, meta)


def _name(args) -> str:
    """결과 파일 이름의 비교군 이름. 다른 커밋(--repo)으로 돌릴 때는 --tag로 구분한다(예: pre1210)."""
    return args.tag or args.arm


def _run_dir(args) -> Path:
    if args.run_id:
        return EVAL_DIR / "runs" / args.run_id
    from harness.engine import git_commit
    commit = (git_commit(Path(args.repo)) or "nogit")[:7]
    suffix = f"_{Path(args.pack).resolve().name}" if args.pack else ""
    return EVAL_DIR / "runs" / f"{dt.date.today():%Y%m%d}_{commit}{suffix}"


def _start_run(args) -> Path:
    run_dir = _run_dir(args)
    check_run_identity(run_dir, args.pack, args.docs, start=True)
    if args.pack:
        required = {"agent": "questions", "retrieval": "questions", "claims": "claims", "oracle": "claims"}
        label = required.get(args.command)
        if label and not Path(getattr(args, label)).is_file():
            sys.exit(f"{args.command} 실행에는 {LABEL_FILES[label]} 또는 --{label} 경로가 필요합니다.")
    return run_dir


def _engine(args, *, extractor=None, need_model=False):
    from harness.engine import Engine
    if need_model and not args.model:
        sys.exit("--model이 필요합니다(예: --provider cloud --model deepseek-v4.1-flash).")
    effective = extractor or args.extractor or os.environ.get("REPORTANCHOR_PDF_EXTRACTOR", "auto").strip().lower()
    library = Path(args.library or EVAL_DIR / ".library" / effective)
    return Engine(Path(args.repo).resolve(), library, provider=args.provider, model=args.model,
                  retrieval_mode=args.retrieval_mode, reranker_mode=args.reranker_mode,
                  base_url=args.base_url, extractor=extractor or args.extractor, transport=getattr(args, "transport", None))


def _questions(args, docs) -> list[dict]:
    rows = read_jsonl(args.questions)
    problems = validate_questions(rows)
    if args.only:
        wanted = set(args.only.split(","))
        rows = [r for r in rows if r["qid"] in wanted or r["task"] in wanted or r.get("split") in wanted
                or wanted & set(r.get("doc_ids") or [])]
    problems += [p for p in validate_questions(rows, docs) if "PDF" in p]
    if problems:
        sys.exit("라벨 파일 오류:\n  " + "\n  ".join(problems))
    return rows


# ---------------------------------------------------------------- 명령
def cmd_check(args) -> int:
    docs = load_manifest(args.docs)
    manifest = json.loads(Path(args.docs).read_text(encoding="utf-8"))
    missing = [key for key in docs if not manifest[key].get("sha256")]
    if missing:  # 처음 확인할 때 PDF 해시를 docs.json에 고정한다. 이후 다른 파일이면 실행을 멈춘다.
        for key in missing:
            manifest[key]["sha256"] = docs[key]["sha256"]
        Path(args.docs).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"docs.json에 해시를 고정했습니다: {', '.join(missing)}")
    print(f"문서 {len(docs)}개 확인: " + ", ".join(f"{k}({v['split']})" for k, v in docs.items()))
    figures = []
    for name in LABEL_FILES:
        path = getattr(args, name)
        if not Path(path).exists():
            if not args.pack and name != "figures":
                print(f"- {name}: 파일 없음 ({path})")
            continue
        rows = read_jsonl(path)
        if name == "figures":
            figures = rows
        problems = validate_questions(rows, docs) if name == "questions" else [
            f"{r.get('pid') or r.get('cid')}: doc {r.get('doc')} 없음" for r in rows if r.get("doc") not in docs]
        by = {}
        for row in rows:
            kind = row.get("task") or row.get("label") or row.get("table_kind") or row.get("visual_type")
            by[kind] = by.get(kind, 0) + 1
        print(f"- {name}: {len(rows)}건 {by}" + ("" if not problems else "\n  " + "\n  ".join(problems)))
    targets = visual_targets(manifest_entries(args.docs), figures)
    if args.pack or targets:
        print(f"- 시각 요소 평가 대상: {len(targets)}쪽")
    return 0


def cmd_retrieval(args) -> int:
    from harness.tracing import retrieval_trace
    run_dir = _start_run(args)
    docs = load_manifest(args.docs)
    questions = [q for q in _questions(args, docs) if q.get("evidence") and q.get("doc_ids")]
    out = run_dir / f"exp02_retrieval__{_name(args)}.jsonl"
    done = _done(out, ("qid",))
    with _engine(args) as engine:
        mapping = engine.ensure_documents({k: docs[k] for k in {d for q in questions for d in q["doc_ids"]}})
        retrieval = _retrieval_meta(engine)
        run_index = _meta(args, run_dir, "exp02_retrieval", dict(
            top_k=args.top_k, extractor=engine.settings.pdf_extractor, documents=mapping, **retrieval))
        for number, question in enumerate(questions, 1):
            if (question["qid"],) in done:
                continue
            trace = retrieval_trace(engine.workspace, [mapping[d] for d in question["doc_ids"]], question["question"],
                                    top_k=args.top_k)
            row = dict(qid=question["qid"], top_k=args.top_k, trace=trace)
            if args.pack:
                row["doc_ids"] = question["doc_ids"]
            append_jsonl(out, row)
            if trace.get("dense_fallback") or _startup_fallback(retrieval):
                _record_dense_fallback(run_dir, run_index)
            print(f"  [{number}/{len(questions)}] {question['qid']}", file=sys.stderr)
    print(out)
    return 0


def cmd_agent(args) -> int:
    from harness.arms import arm
    from harness.tracing import agent_dense_fallback
    run_dir = _start_run(args)
    docs = load_manifest(args.docs)
    questions = _questions(args, docs)
    out = run_dir / f"exp04_agent__{_name(args)}.jsonl"
    done = _done(out, ("qid", "repeat"))
    with _engine(args, need_model=True) as engine, arm(args.arm):
        needed = {d for q in questions for d in q.get("doc_ids") or []}
        mapping = engine.ensure_documents({k: docs[k] for k in needed})
        retrieval = _retrieval_meta(engine)
        run_index = _meta(args, run_dir, "exp04_agent", dict(
            repeat=args.repeat, top_k=args.top_k, model=engine.model_info(),
            extractor=engine.settings.pdf_extractor, documents=mapping, **retrieval))
        for repeat in range(args.repeat):
            for number, question in enumerate(questions, 1):
                if (question["qid"], repeat) in done:
                    continue
                run = engine.ask(question["question"], [mapping[d] for d in question.get("doc_ids") or []],
                                 top_k=args.top_k, history=question.get("history"))
                append_jsonl(out, dict(qid=question["qid"], repeat=repeat, arm=args.arm,
                                       documents={mapping[d]: d for d in question.get("doc_ids") or []}, **run))
                if agent_dense_fallback(run) or (_startup_fallback(retrieval) and run.get("result")):
                    _record_dense_fallback(run_dir, run_index)
                print(f"  r{repeat} [{number}/{len(questions)}] {question['qid']} → "
                      f"{(run.get('result') or {}).get('route')} {(run.get('result') or {}).get('thread_status')} "
                      f"{run['wall_ms'] / 1000:.1f}s", file=sys.stderr)
    print(out)
    return 0


def cmd_claims(args) -> int:
    from harness.arms import arm
    run_dir = _start_run(args)
    docs = load_manifest(args.docs)
    pairs = read_jsonl(args.claims)
    if args.only:
        pairs = [p for p in pairs if p["pid"] in set(args.only.split(","))]
    out = run_dir / f"exp03_claims__{_name(args)}.jsonl"
    done = _done(out, ("pid", "repeat"))
    with _engine(args, need_model=True) as engine, arm(args.arm):
        mapping = engine.ensure_documents({k: docs[k] for k in {p["doc"] for p in pairs}})
        _meta(args, run_dir, "exp03_claims", dict(repeat=args.repeat, model=engine.model_info(), documents=mapping,
                                                  template=args.template))
        for repeat in range(args.repeat):
            for number, pair in enumerate(pairs, 1):
                if (pair["pid"], repeat) in done:
                    continue
                run = engine.ask(args.template.format(claim=pair["claim"]), [mapping[pair["doc"]]], top_k=args.top_k)
                row = dict(pid=pair["pid"], repeat=repeat, arm=args.arm, **run)
                if args.pack:
                    row["doc"] = pair["doc"]
                append_jsonl(out, row)
                print(f"  r{repeat} [{number}/{len(pairs)}] {pair['pid']}", file=sys.stderr)
    print(out)
    return 0


def cmd_oracle(args) -> int:
    from harness.engine import use_repo
    from harness.oracle import run_oracle

    if args.provider != "local" or not args.model or args.base_url:
        sys.exit("Oracle evaluation requires a named local model on 127.0.0.1:11434.")
    run_dir = _start_run(args)
    use_repo(Path(args.repo).resolve())
    docs = load_manifest(args.docs)
    wanted = set(args.only.split(",")) if args.only else None
    pairs = [p for p in read_jsonl(args.claims) if wanted is None or p["pid"] in wanted]
    if not pairs:
        sys.exit("No matching claim cases.")
    dest = run_dir / f"oracle__{_name(args)}.jsonl"
    extra = dict(provider=args.provider, model=args.model, input="hash-pinned original PDF page text")
    if args.pack:
        extra["doc_ids"] = sorted({p["doc"] for p in pairs})
    _meta(args, run_dir, "oracle", extra)
    run_oracle(args, docs, pairs, dest, _done(dest, ("pid",)), append_jsonl)
    return 0


def cmd_tables(args) -> int:
    from harness.tracing import engine_table_dump, pymupdf_dump
    run_dir = _start_run(args)
    docs = load_manifest(args.docs)
    figures = read_jsonl(args.figures) if Path(args.figures).exists() else []
    targets = visual_targets(manifest_entries(args.docs), figures)
    if args.pack or not Path(args.cells).exists():
        wanted = sorted(docs)
    else:
        wanted = sorted({row["doc"] for row in read_jsonl(args.cells)} | {doc for doc, page in targets})
    if args.pack and args.only:
        selected = set(args.only.split(","))
        wanted = [key for key in wanted if key in selected]
    if args.pack and not wanted:
        sys.exit("팩의 PDF가 없습니다. docs.json의 file 경로를 확인하세요.")
    out = run_dir / f"exp01_tables__{_name(args)}.jsonl"
    if out.exists():
        out.unlink()
    if args.arm == "b1":
        extra = dict(method="pymupdf.find_tables")
        if args.pack:
            extra["doc_ids"] = wanted
        _meta(args, run_dir, "exp01_tables", extra)
        for key in wanted:
            append_jsonl(out, dict(doc=key, **pymupdf_dump(docs[key]["path"], tables=True)))
    else:
        extractor = "pymupdf" if args.arm == "b0" else args.extractor
        with _engine(args, extractor=extractor) as engine:
            mapping = engine.ensure_documents({k: docs[k] for k in wanted})
            _meta(args, run_dir, "exp01_tables", dict(extractor=engine.settings.pdf_extractor, documents=mapping))
            for key in wanted:
                demo = engine.demo(mapping[key])
                dump = engine_table_dump(demo)
                if args.pack or targets:
                    dump["visual_blocks"] = visual_blocks(demo)
                    dump["result_pages"] = sorted({block["pdf_page"] for block in getattr(demo, "blocks", {}).values()
                                                   if block.get("pdf_page")})
                if args.arm == "b0":  # 평문 기준선: 셀 없음, 쪽 텍스트는 PyMuPDF 원문 그대로
                    dump = dict(dump, cells=[], page_text=pymupdf_dump(docs[key]["path"], tables=False)["page_text"])
                append_jsonl(out, dict(doc=key, **dump))
    print(out)
    return 0


def cmd_import_rubric(args) -> int:
    """기존 임베딩 평가 rubric(원본 PDF 육안 확인, 실행 전 고정)을 질문 라벨 형식으로 옮긴다."""
    manifest = json.loads(Path(args.docs).read_text(encoding="utf-8"))
    by_prefix = {entry["sha256"][:16]: key for key, entry in manifest.items()
                 if not key.startswith("_") and entry.get("sha256")}
    rubric = json.loads(Path(args.rubric).read_text(encoding="utf-8"))
    rows, skipped = [], set()
    for item in rubric["questions"]:
        doc = by_prefix.get(item["doc_id"].removeprefix("doc_"))
        if doc is None:
            skipped.add(item["doc_id"])
            continue
        evidence = [dict(pages=c.get("pdf_pages") or item.get("pdf_pages"), terms=c["terms"], label=c["label"])
                    for c in item["criteria"]]
        rows.append(dict(qid=f"{doc}-R-{item['query_id']}", doc_ids=[doc], split=manifest[doc].get("split"),
                         task="T-01", evidence_type="text", answerable="yes", question=item["query"],
                         gold=dict(key_facts=[c["terms"] for c in item["criteria"]], answer_reference=item.get("answer_reference")),
                         evidence=evidence, labeler=f"rubric:{Path(args.rubric).name}",
                         known_extraction_error=item.get("known_extraction_error", False)))
    out = Path(args.out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{out}: {len(rows)}문항" + (f" (docs.json에 해시가 없어 건너뜀: {', '.join(sorted(skipped))})" if skipped else ""))
    return 0


def parser() -> argparse.ArgumentParser:
    p = EvalParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=str(REPO_DIR), help="평가할 엔진 체크아웃(기본: 이 저장소). 12-10 이전 정책은 그 커밋의 worktree")
    p.add_inputs()
    p.add_argument("--library", help="자료함 폴더(기본: eval/.library/<추출기>). 추출 결과를 실행 사이에 재사용")
    p.add_argument("--extractor", choices=("pymupdf", "auto", "vlm", "table-figure"),
                   help="PDF 추출기(기본: REPORTANCHOR_PDF_EXTRACTOR 또는 auto)")
    p.add_argument("--retrieval-mode", choices=("bm25", "dense", "hybrid"),
                   help="검색 방식(기본: REPORTANCHOR_RETRIEVAL_MODE 또는 bm25)")
    p.add_argument("--reranker-mode", choices=("none", "lexical", "ollama", "cross_encoder"),
                   help="재정렬 방식(기본: REPORTANCHOR_RERANKER_MODE 또는 lexical)")
    p.add_argument("--run-id", help="결과 폴더 이름(기본: 날짜_엔진커밋). 비교군끼리 같은 폴더를 쓰려면 지정")
    p.add_argument("--tag", help="결과 파일의 비교군 이름(기본: --arm 값). 예: --repo <12-10 이전 체크아웃> --tag pre1210")
    p.add_argument("--only", help="qid·task·split·문서(D1 등) 쉼표 목록으로 일부만 실행")
    p.add_argument("--provider", choices=("local", "cloud"))
    p.add_argument("--model")
    p.add_argument("--base-url")
    p.add_argument("--top-k", type=int, default=5)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="문서 해시·라벨 형식 확인").set_defaults(func=cmd_check)
    i = sub.add_parser("import-rubric", help="기존 임베딩 rubric 문항을 질문 라벨로 옮기기(D-key는 PDF 해시로 찾음)")
    i.add_argument("--rubric", default=str(REPO_DIR / "vlm" / "chunk_embedding" / "embedding_rubric_v19.json"))
    i.add_argument("--out", default=str(EVAL_DIR / "labels" / "questions.rubric_v19.jsonl"))
    i.set_defaults(func=cmd_import_rubric)
    r = sub.add_parser("retrieval", help="실험 02: 검색·문맥·재검색 추적(기본 BM25는 모델 불필요)")
    r.add_argument("--arm", default="trace")
    r.set_defaults(func=cmd_retrieval)
    oracle = sub.add_parser("oracle", help="paired N-03 evaluation with fixed PDF evidence")
    oracle.add_argument("--arm", choices=("full", "no-n03"), required=True)
    oracle.set_defaults(func=cmd_oracle)
    t = sub.add_parser("tables", help="실험 01: 표 셀과 시각 요소 저장")
    t.add_argument("--arm", choices=("b0", "b1", "ours"), required=True)
    t.set_defaults(func=cmd_tables)
    for name, func, help_text in (("agent", cmd_agent, "실험 04(+03 실제 답변 층): 전체 앱 경로 실행"),
                                  ("claims", cmd_claims, "실험 03 통제 주장 쌍: T-04로 검증")):
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--arm", choices=("full", "no-n03"), default="full")
        s.add_argument("--repeat", type=int, default=1)
        if name == "claims":
            s.add_argument("--template", default="다음 주장이 원문과 맞는지 검증해 줘: \"{claim}\"")
        s.set_defaults(func=func)
    for command in sub.choices.values():
        command.add_inputs(subcommand=True)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
