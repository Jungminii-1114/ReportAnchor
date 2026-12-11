"""평가 하니스 공통: 파일 입출력, 문자열 정규화, 근거 용어 묶음 판정, 문서 목록.

판정 규칙은 `vlm/chunk_embedding/evaluate_search.py`의 rubric 방식을 따른다. 근거 하나는 (쪽, 용어 묶음)이고,
각 묶음의 대안 중 하나라도 텍스트에 있으면 그 묶음을 만족한다. 모든 묶음을 만족하면 그 근거를 찾은 것으로 본다.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

EVAL_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = EVAL_DIR.parent
TASKS = ("T-01", "T-02", "T-03", "T-04", "T-05", "multi", "chat", "ambiguous", "unsupported")
ANSWERABLE = ("yes", "no", "mismatch")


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


def doc_versions() -> dict[str, str]:
    """docs.json의 PDF sha256 앞 16자 → 문서 키. 검색 후보의 청크 ID로 문서를 가린다."""
    path = EVAL_DIR / "docs.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {entry["sha256"][:16]: key for key, entry in data.items()
            if not key.startswith("_") and entry.get("sha256")}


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
    data = json.loads(path.read_text(encoding="utf-8"))
    docs, missing = {}, []
    for key, entry in data.items():
        if key.startswith("_"):
            continue
        file = (path.parent / entry["file"]).resolve()
        if not file.exists():
            missing.append(f"{key}({entry['file']})")
            continue
        actual = sha256_file(file)
        if entry.get("sha256") and entry["sha256"] != actual:
            raise ValueError(f"{key}: PDF 해시가 docs.json과 다릅니다. 라벨을 만든 파일과 같은지 확인하세요.")
        docs[key] = dict(entry, key=key, path=file, sha256=actual)
    if missing:
        import sys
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
