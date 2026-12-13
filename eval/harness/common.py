"""평가 하니스 공통: 파일 입출력, 문자열 정규화, 근거 용어 묶음 판정, 문서 목록.

판정 규칙은 `vlm/chunk_embedding/evaluate_search.py`의 rubric 방식을 따른다. 근거 하나는 (쪽, 용어 묶음)이고,
각 묶음의 대안 중 하나라도 텍스트에 있으면 그 묶음을 만족한다. 모든 묶음을 만족하면 그 근거를 찾은 것으로 본다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable

EVAL_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = EVAL_DIR.parent
TASKS = ("T-01", "T-02", "T-03", "T-04", "T-05", "multi", "chat", "ambiguous", "unsupported")
ANSWERABLE = ("yes", "no", "mismatch")
LABEL_FILES = {"questions": "questions.jsonl", "claims": "claims.jsonl",
               "cells": "table_cells.jsonl", "figures": "figures.jsonl"}


class EvalParser(argparse.ArgumentParser):
    """개별 경로를 먼저 읽고, 생략한 경로만 선택한 팩에서 채운다."""

    def add_inputs(self, *, subcommand=False):
        # 하위 명령 뒤에 옵션을 생략해도 앞에서 받은 경로를 유지한다.
        default = argparse.SUPPRESS if subcommand else None
        self.add_argument("--pack", default=default, help="docs.json과 선택 사항인 labels/가 있는 문서 팩 폴더")
        self.add_argument("--docs", default=default)
        for name in LABEL_FILES:
            self.add_argument(f"--{name}", default=default)

    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        base = Path(parsed.pack) if parsed.pack else EVAL_DIR
        if parsed.docs is None:
            parsed.docs = str(base / "docs.json")
        for name, filename in LABEL_FILES.items():
            if getattr(parsed, name) is None:
                setattr(parsed, name, str(base / "labels" / filename))
        return parsed


def display_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    return resolved.relative_to(REPO_DIR).as_posix() if resolved.is_relative_to(REPO_DIR) else resolved.name


def manifest_entries(path: str | Path) -> dict[str, dict]:
    """채점할 때는 PDF 없이 문서 키와 메타데이터만 읽는다."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {key: entry for key, entry in data.items() if not key.startswith("_")}


def _meta_pack_names(run_dir: Path) -> list[str]:
    """meta.json에 기록된 팩 이름. 읽을 수 없거나 팩 기록이 없으면 빈 목록."""
    try:
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    runs = meta.get("runs", []) if isinstance(meta, dict) else []
    return sorted({run["pack_name"] for run in runs if isinstance(run, dict) and run.get("pack_name")})


def check_run_identity(run_dir: Path, pack: str | None, docs_path: str, *, start=False) -> dict:
    """팩 실행은 전체 목록을 고정한다. 팩을 쓰지 않은 실행의 목록은 참고용이다."""
    path = run_dir / "pack_identity.json"
    base = Path(pack).resolve() if pack else Path(docs_path).resolve().parent
    docs = manifest_entries(docs_path)
    hashes = {key: entry.get("sha256") for key, entry in docs.items()}
    identity = dict(pack_name=base.name, pack_dir=display_path(base), uses_pack=bool(pack),
                    doc_ids=sorted(docs), doc_sha256=hashes)
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            if pack:
                sys.exit("pack_identity.json을 읽을 수 없습니다. 실행 폴더를 확인하세요.")
            print("경고: pack_identity.json을 읽을 수 없습니다.", file=sys.stderr)
            return identity
        saved_pack = isinstance(saved, dict) and saved.get("uses_pack")
        if (pack or saved_pack) and saved != identity:
            previous = saved.get("pack_name") if isinstance(saved, dict) else "?"
            sys.exit(f"실행 기록과 요청한 팩이 다릅니다 (기록: {previous}, 요청: {base.name}). "
                     "--pack, --docs의 문서 키와 SHA-256을 확인하거나 새 실행 폴더를 쓰세요.")
    elif start and not (run_dir / "meta.json").exists() and not any(run_dir.glob("*__*.jsonl")):
        if pack and any(not digest for digest in hashes.values()):
            sys.exit("팩의 문서별 SHA-256이 필요합니다. 먼저 run_eval.py check로 해시를 고정하세요.")
        run_dir.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(identity, handle, ensure_ascii=False, indent=2)
    else:
        if pack:
            sys.exit("pack_identity.json이 없어 팩과 SHA-256을 확인할 수 없습니다. 새 실행 폴더를 쓰세요.")
        recorded_packs = _meta_pack_names(run_dir)
        if recorded_packs:
            # 팩으로 만든 실행 폴더를 팩 없이 이어 쓰면 기존 결과를 다른 문서 결과로 덮어쓸 수 있다.
            sys.exit(f"이 실행 폴더는 팩({', '.join(recorded_packs)})으로 만든 기록이 있습니다. "
                     "같은 --pack을 지정하거나 새 실행 폴더를 쓰세요.")
        print("경고: pack_identity.json이 없는 이전 실행입니다. 문서 목록과 SHA-256을 확인할 수 없습니다.",
              file=sys.stderr)
    return identity


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip() and not line.lstrip().startswith("//"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: JSON 형식 오류 ({error.msg})") from None
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


YEAR_SHORT = re.compile(r"[’'‘`](\d{2})(?=\s*년|\b)")


def norm(text: Any, *, keep_spaces: bool = False) -> str:
    """비교용 정규화: NFKC, `’24`→`2024`, 공백·천 단위 쉼표 제거, 소문자.
    keep_spaces: 공백을 한 칸으로 남긴다. 숫자 경계를 볼 때 쓴다(`2,607 2,638`이 한 숫자로 붙지 않게)."""
    text = unicodedata.normalize("NFKC", str(text or "")).replace("\\n", " ")
    text = YEAR_SHORT.sub(lambda m: "20" + m.group(1), text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return re.sub(r"\s+", " " if keep_spaces else "", text).casefold()


def term_groups(spec: Any) -> list[list[str]]:
    """`[["주관기관"], ["중소", "중견"]]` 또는 `["주관기관", "중소"]`를 묶음 목록으로 맞춘다."""
    groups = []
    for item in spec or []:
        options = [item] if isinstance(item, str) else list(item)
        options = [option for option in options if isinstance(option, str) and option.strip()]
        if options:
            groups.append(options)
    return groups


def groups_satisfied(groups: list[list[str]], text: str) -> bool:
    body = norm(text)
    return bool(groups) and all(any(norm(option) in body for option in options) for options in groups)


def doc_versions(path: str | Path = EVAL_DIR / "docs.json") -> dict[str, str]:
    """docs.json의 PDF sha256 앞 16자 → 문서 키. 검색 후보의 청크 ID로 문서를 가린다."""
    if not Path(path).exists():
        return {}
    return {entry["sha256"][:16]: key for key, entry in manifest_entries(path).items() if entry.get("sha256")}


def evidence_matches(evidence: dict, pages: Iterable[int], text: str, doc: str | None = None,
                     docs: Iterable[str] = ()) -> bool:
    """근거 하나(쪽+용어 묶음)를 후보(쪽 목록, 텍스트)가 만족하는가. 쪽을 적지 않은 근거는 쪽을 보지 않는다.
    doc: 후보의 문서 키. 근거의 doc, 근거에 doc이 없으면 질문 문서 docs와 같아야 한다. 둘 다 없으면 문서를 보지 않는다."""
    expected = [evidence["doc"]] if evidence.get("doc") else list(docs)
    if doc is not None and expected and doc not in expected:
        return False
    wanted = evidence.get("pages") or ([evidence["page"]] if evidence.get("page") else [])
    if wanted and not set(wanted) & set(pages or []):
        return False
    return groups_satisfied(term_groups(evidence.get("terms")), text)


def load_manifest(path: str | Path) -> dict[str, dict]:
    """`docs.json`: {"D1": {"file": "pdfs/x.pdf", "split": "dev", "sha256": "..."}}. 해시가 다르면 멈춘다."""
    path = Path(path)
    data = manifest_entries(path)
    docs, missing = {}, []
    for key, entry in data.items():
        file = (path.parent / entry["file"]).resolve()
        if not file.exists():
            missing.append(f"{key}({entry['file']})")
            continue
        actual = sha256_file(file)
        if entry.get("sha256") and entry["sha256"] != actual:
            raise ValueError(f"{key}: PDF 해시가 docs.json과 다릅니다. 라벨을 만든 파일과 같은지 확인하세요.")
        docs[key] = dict(entry, key=key, path=file, sha256=actual)
    if missing:
        print(f"경고: PDF가 없어 제외한 문서: {', '.join(missing)}", file=sys.stderr)
    return docs


def validate_questions(rows: list[dict], docs: dict[str, dict] | None = None) -> list[str]:
    """라벨 파일을 실행 전에 검사한다. 문제 목록을 돌려준다(비어 있으면 통과)."""
    problems, seen = [], set()
    for row in rows:
        qid = row.get("qid")
        where = f"{qid or '(qid 없음)'}"
        if not qid or qid in seen:
            problems.append(f"{where}: qid가 없거나 중복입니다.")
        seen.add(qid)
        if row.get("task") not in TASKS:
            problems.append(f"{where}: task는 {TASKS} 중 하나여야 합니다.")
        if row.get("answerable", "yes") not in ANSWERABLE:
            problems.append(f"{where}: answerable은 {ANSWERABLE} 중 하나여야 합니다.")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            problems.append(f"{where}: question이 비어 있습니다.")
        if docs is not None:
            for doc in row.get("doc_ids") or []:
                if doc not in docs:
                    problems.append(f"{where}: 문서 {doc}의 PDF가 없거나 docs.json에 없습니다(--only로 제외 가능).")
        if row.get("task") == "multi" and not row.get("gold", {}).get("tasks"):
            problems.append(f"{where}: multi 질문은 gold.tasks(실행 순서)가 필요합니다.")
        if row.get("paraphrase_of") and row["paraphrase_of"] not in {r.get("qid") for r in rows}:
            problems.append(f"{where}: paraphrase_of가 가리키는 질문이 없습니다.")
    return problems
