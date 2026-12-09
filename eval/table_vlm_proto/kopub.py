"""SDS KoPub VDR — 3계층(그림 메타데이터의 검색 효과) 문서 내 검색 실험.

설계(공정성):
- ReportAnchor는 "보고서 한 권에 대한 질문"이 기본이라, 질문마다 **그 질문의 원본 문서 안에서** 쪽을 찾는다.
- (가) 쪽 글자(pypdf로 뽑은 `text` 열)로 BM25 점수가 양수인 쪽 중 최대 K쪽을 후보로 고른다.
- 쪽별 VLM 메타데이터(관찰값, 설명)를 캐시에 공유하고, (나) 글자+관찰값과 (다) 글자+관찰값+설명으로
  문서 전체를 다시 검색할 때 해당 질문의 후보에만 메타데이터를 적용한다.
- 지표를 계산할 때는 각 조건의 양수 점수 쪽 뒤에 0점 쪽을 문서 순서대로 붙인다.
- 지표는 Recall@1·@3·@5, MRR, 후보 재현율(양수 점수의 글자 상위 K쪽에 포함된 정답 쪽의 비율)이다.
  전체와 질문 유형(text/visual/cross)별로 집계한다.

자료:
- QA·annotations parquet(작음)은 fetch_corpus가 받는다.
- 쪽 글자·이미지는 22GB corpus parquet을 HfFileSystem으로 **열 단위·row group 단위로 원격에서 읽어** 필요한 것만 저장한다.
  쪽 글자와 이미지는 배치로 읽고 row group 및 쪽 단위로 캐시한다.
"""
from __future__ import annotations

import json
from bisect import bisect_left
from contextlib import ExitStack
from inspect import Parameter, signature
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

from .common import BENCH_DIR

REPO = "SamsungSDS-Research/SDS-KoPub-VDR-Benchmark"
REVISION = "759fcae092aef58436d125e72f74a2b53cdd5640"
BASE = BENCH_DIR / "datasets" / "sds_kopub_vdr"
_ROW_GROUP_ATTEMPTS = 3
_BATCH_SIZE = 32
_PAGE_RESULT_VERSION = 2
METRICS_VERSION = 3
RECALL_CUTOFFS = (1, 3, 5)
RANKING_METRICS = tuple(f"recall{k}" for k in RECALL_CUTOFFS) + ("mrr",)
QUERY_METRICS = ("candidate_recall",) + tuple(
    f"{metric}_{condition}"
    for condition in ("text", "obs", "obs_desc")
    for metric in RANKING_METRICS
)


def _corpus_file():
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    return fs.open(f"datasets/{REPO}@{REVISION}/SDS-KoPub-corpus.parquet", "rb", block_size=2 ** 22)


def load_qa(base: Path = BASE):
    import pyarrow.parquet as pq
    qa = pq.read_table(base / "SDS-KoPub-QA.parquet").to_pylist()
    an = pq.read_table(base / "SDS-KoPub-annotations.parquet").to_pylist()
    return qa, an


def page_map(annotations: list[dict]) -> tuple[dict[int, tuple[str, int]], dict[str, list[int]]]:
    """corpus 행 번호 → (file_id, 문서 안 쪽 순번 1부터), file_id → 정렬된 행 번호 목록."""
    by_row, by_doc = {}, {}
    for a in annotations:
        rows = sorted(int(x) for x in a["page_indices"])
        by_doc[a["file_id"]] = rows
        for k, r in enumerate(rows, 1):
            by_row[r] = (a["file_id"], k)
    return by_row, by_doc


def _query_documents(annotations: list[dict]) -> dict[int, str | None]:
    """질문을 annotation의 문서에 연결하고 중복 연결은 불일치로 표시한다."""
    documents = {}
    for annotation in annotations:
        doc = annotation["file_id"]
        for index in annotation.get("query_indices") or ():
            qid = int(index)
            if qid not in documents:
                documents[qid] = doc
            elif documents[qid] != doc:
                documents[qid] = None
    return documents


def select_queries(qa: list[dict], per_domain: int | None) -> list[dict]:
    """도메인별 앞에서부터 per_domain개(None이면 600개 전부). 결정적."""
    rows = [dict(q, qid=i) for i, q in enumerate(qa)]
    if per_domain is None:
        return rows
    out, seen = [], {}
    for q in rows:
        if seen.get(q["domain"], 0) < per_domain:
            out.append(q)
            seen[q["domain"]] = seen.get(q["domain"], 0) + 1
    return out


def _write_cache(path: Path, data: bytes) -> None:
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


class _CorpusReader:
    """정상 핸들은 재사용하고 parquet 읽기 실패마다 파일을 다시 연다."""

    def __init__(self, stack: ExitStack, corpus_file) -> None:
        from httpx import HTTPError
        from pyarrow import ArrowException
        from pyarrow.parquet import ParquetFile

        self.stack = stack.enter_context(ExitStack())
        self.open_file = corpus_file
        self.parquet_file = ParquetFile
        self.read_errors = (OSError, EOFError, ValueError, ArrowException, HTTPError)
        self.file = None

    def read(self, load):
        """최대 세 번 시도하고 마지막 읽기 예외를 호출자에게 전달한다."""
        for attempt in range(_ROW_GROUP_ATTEMPTS):
            try:
                if self.file is None:
                    self.file = self.parquet_file(self.stack.enter_context(self.open_file()))
                return load(self.file)
            except self.read_errors:
                self.stack.close()
                self.file = None
                if attempt == _ROW_GROUP_ATTEMPTS - 1:
                    raise
                sleep(2 ** attempt)

    def read_group(self, index, column, load, failures, log):
        """최종 실패한 row group을 기록하고 다음 그룹 처리를 허용한다."""
        try:
            return self.read(lambda file: load(file.iter_batches(
                row_groups=[index], columns=[column], batch_size=_BATCH_SIZE,
            )))
        except self.read_errors as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]
            failures.append({"row_group": index, "column": column, "attempts": _ROW_GROUP_ATTEMPTS, "error": error})
            log(f"kopub {column} row group {index}: {error}")
            return None


def _corpus_groups(base: Path, reader: _CorpusReader, *, read_only: bool) -> list[int]:
    """로컬 메타데이터에서 그룹별 행 수를 읽거나 parquet footer에서 구한다."""
    path = base / "corpus_rowgroups.json"
    try:
        groups = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(groups, list) or not all(type(n) is int and n >= 0 for n in groups):
            raise ValueError("row group 행 수 형식 오류")
        return groups
    except (OSError, ValueError) as exc:
        if read_only:
            if isinstance(exc, OSError):
                raise
            raise OSError(f"KoPub row group 메타데이터 읽기 실패: {path}") from exc

    def read_sizes(file):
        """footer의 row group 행 수를 가져온다."""
        metadata = file.metadata
        return [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]

    groups = reader.read(read_sizes)
    _write_cache(path, json.dumps(groups).encode("utf-8"))
    return groups


def _group_ranges(groups: list[int]):
    """그룹 번호와 corpus의 시작·끝 행 번호를 순서대로 돌려준다."""
    start = 0
    for index, count in enumerate(groups):
        end = start + count
        yield index, start, end
        start = end


def _load_text_group(batches, count: int) -> list:
    """텍스트 배치를 합치고 끝까지 읽혔는지 확인한다."""
    values = []
    for batch in batches:
        values.extend(batch.column(0).to_pylist())
    if len(values) != count:
        raise ValueError(f"텍스트 행 수 불일치: {len(values)} / {count}")
    return values


def _ensure_text(groups, reader, base, log, failures, *, read_only) -> dict[int, str]:
    """글자를 그룹별 캐시에서 읽고 누락 그룹은 작은 배치로 가져온다."""
    out_dir = base / "text_rg"
    if not read_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    texts = {}
    for index, start, end in _group_ranges(groups):
        path = out_dir / f"{index:03d}.json"
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            if (not isinstance(values, list) or len(values) != end - start
                    or any(value is not None and not isinstance(value, str) for value in values)):
                raise ValueError("텍스트 캐시의 행 수 또는 형식 불일치")
        except (OSError, ValueError) as exc:
            if read_only:
                failures.append({"row_group": index, "column": "text", "attempts": 0,
                                 "error": f"{type(exc).__name__}: {exc}"[:300]})
                continue
            values = reader.read_group(index, "text", lambda batches: _load_text_group(batches, end - start),
                                       failures, log)
            if values is None:
                continue
            _write_cache(path, json.dumps(values, ensure_ascii=False).encode("utf-8"))
            log(f"kopub text row group {index + 1}/{len(groups)}")
        texts.update((row, value or "") for row, value in enumerate(values, start))
    return texts


def ensure_text(base: Path = BASE, log=print, *, corpus_file=None, read_only=False) -> dict[int, str]:
    """corpus 행 번호를 키로 가용한 쪽 글자를 돌려준다."""
    with ExitStack() as stack:
        reader = _CorpusReader(stack, corpus_file or _corpus_file)
        groups = _corpus_groups(base, reader, read_only=read_only)
        return _ensure_text(groups, reader, base, log, [], read_only=read_only)


def _cache_image_group(batches, paths: dict[int, Path], start: int) -> None:
    """이미지 배치에서 필요한 행만 변환해 저장한다."""
    pending = iter(row for row, path in paths.items() if not path.is_file())
    row = next(pending, None)
    if row is None:
        return
    for batch in batches:
        end = start + batch.num_rows
        column = batch.column(0)
        while row is not None and row < end:
            record = column[row - start].as_py() or {}
            data = record.get("bytes")
            if data:
                _write_cache(paths[row], data)
            row = next(pending, None)
        if row is None:
            return
        start = end
    raise ValueError(f"이미지 행 {row}에서 배치가 끝남")


def _image_groups(rows, groups, reader, base, log, failures, *, read_only):
    """후보 이미지를 한 그룹씩 확보하고 분석할 쪽과 경로를 넘긴다."""
    ordered = sorted(rows)
    directory = base / "images"
    if not read_only:
        directory.mkdir(parents=True, exist_ok=True)
    offset = 0
    for index, start, end in _group_ranges(groups):
        stop = bisect_left(ordered, end, lo=offset)
        paths = {row: directory / f"{row}.img" for row in ordered[offset:stop]}
        offset = stop
        if not paths:
            continue
        if not read_only and any(not path.is_file() for path in paths.values()):
            reader.read_group(index, "image", lambda batches: _cache_image_group(batches, paths, start),
                              failures, log)
            log(f"kopub images row group {index + 1}/{len(groups)}: {len(paths)}장 대상")
        yield {row: path if path.is_file() else None for row, path in paths.items()}
    if offset < len(ordered):
        yield dict.fromkeys(ordered[offset:])


def ensure_images(rows: set[int], base: Path = BASE, log=print, *, corpus_file=None) -> dict[int, Path]:
    """가용한 후보 이미지의 캐시 경로를 돌려준다."""
    with ExitStack() as stack:
        reader = _CorpusReader(stack, corpus_file or _corpus_file)
        groups = _corpus_groups(base, reader, read_only=False)
        return {
            row: path
            for images in _image_groups(rows, groups, reader, base, log, [], read_only=False)
            for row, path in images.items() if path is not None
        }


def _figure_failure(review: dict) -> str | None:
    """관찰값 판독 실패를 쪽 단위 실패 사유로 돌려준다."""
    reasons = review.get("reasons") or []
    if "figure_model_failed" in reasons:
        return "figure_model_failed"
    if review.get("status") == "repair_rejected":
        return ", ".join(reasons) or "repair_rejected"
    return None


def _sequential_results(fn, items):
    """병렬 실행기가 없을 때도 항목별 결과와 예외를 분리한다."""
    for item in items:
        try:
            result = fn(item)
        except Exception as exc:
            result = exc
        yield item, result


def _analyze_candidates(ctx, image_groups, by_row, total, log, *, read_only):
    """확보한 한 그룹의 후보부터 분석하고 쪽별로 체크포인트를 남긴다."""
    analyzer = ctx["figure_analyzer"]
    checkpoint = ctx["checkpoint"]
    accepts_inputs = any(
        param.kind == Parameter.VAR_KEYWORD
        or (param.name == "inputs" and param.kind != Parameter.POSITIONAL_ONLY)
        for param in signature(checkpoint).parameters.values()
    )
    checkpoint_options = ({"inputs": {"corpus_revision": REVISION, "version": _PAGE_RESULT_VERSION}}
                          if accepts_inputs else {})
    pmap = ctx.get("pmap") or _sequential_results
    metadata = {}
    missing_images = set()
    failed_pages = set()

    def analyze(item):
        """후보 하나를 분석하거나 기존 체크포인트에서 읽는다."""
        row, path = item
        if path is None and not read_only:
            return {"status": "no_image"}

        def compute():
            """유효한 관찰값만 성공 결과로 저장한다."""
            if read_only:
                return {"status": "missing_checkpoint"}
            fig = analyzer.analyze(path.read_bytes(), figure_id=f"kp{row:05d}", page=by_row[row][1],
                                   bbox=[0, 0, 1, 1], kind_hint=None)
            review = fig["review"]
            error = _figure_failure(review)
            if error is not None:
                return {"status": "error", "error": error, "review": review}
            return {"status": "ok", "observations": [o["text"] for o in fig["observations"]],
                    "description": (fig.get("description") or {}).get("text") or "", "review": review}

        result = checkpoint(f"l3_kopub_page/{row:05d}", compute, **checkpoint_options)
        error = _figure_failure(result.get("review") or {})
        if result.get("status") == "ok" and error is not None:
            return {**result, "status": "error", "error": error}
        return result

    for images in image_groups:
        for (row, path), result in pmap(analyze, list(images.items())):
            if isinstance(result, Exception):
                result = {"status": "error", "error": f"{type(result).__name__}: {result}"[:300]}
            metadata[row] = result
            status = result.get("status") or ""
            if status != "ok":
                missing = status.startswith(("missing_", "no_image"))
                if missing or path is None:
                    missing_images.add(row)
                if not missing:
                    failed_pages.add(row)
            if len(metadata) % 50 == 0:
                log(f"kopub 메타데이터 {len(metadata)}/{total}")
    return metadata, missing_images, failed_pages


def run(ctx: dict, *, per_domain: int | None, top_k: int, out_dir: Path, log=print,
        base: Path = BASE, corpus_file=None, read_only=False) -> dict:
    """KoPub 문서 내 검색을 실행하고 가용한 쪽으로 평가한다."""
    from .scorers.e2e_layer import Bm25Index, recall_at_k, reciprocal_rank

    qa, annotations = load_qa(base)
    by_row, by_doc = page_map(annotations)
    query_documents = _query_documents(annotations)
    queries = select_queries(qa, per_domain)
    failed_row_groups = []
    with ExitStack() as stack:
        reader = _CorpusReader(stack, corpus_file or _corpus_file)
        groups = _corpus_groups(base, reader, read_only=read_only)
        texts = _ensure_text(groups, reader, base, log, failed_row_groups, read_only=read_only)

        # 본문과 annotation으로 문서 내 후보를 선택한다.
        plans = []
        for query in queries:
            gold = {int(row) for row in (query.get("ground_truth") or [])}
            doc = query_documents.get(query["qid"])
            pages = by_doc.get(doc, [])
            mismatch = not gold or not gold.issubset(pages)
            index = Bm25Index({str(row): texts.get(row, "") for row in pages})
            ranked = [int(row) for row, _ in index.search(query["query"], k=len(pages))]
            plans.append({"q": query, "gold": gold, "doc": doc, "pages": pages, "ranked_text": ranked,
                          "candidates": ranked[:top_k], "data_mismatch": mismatch})
        candidate_rows = {row for plan in plans for row in plan["candidates"]}
        log(f"kopub: 질문 {len(plans)}개, 후보 쪽 {len(candidate_rows)}개(쪽당 VLM 요청 최대 2회)")

        # 각 그룹의 후보를 확보한 뒤 바로 메타데이터를 만든다.
        images = _image_groups(candidate_rows, groups, reader, base, log, failed_row_groups, read_only=read_only)
        meta, missing_images, failed_pages = _analyze_candidates(
            ctx, images, by_row, len(candidate_rows), log, read_only=read_only,
        )

    missing_text = set(by_row).difference(texts)
    rows = []
    for plan in plans:
        query = plan["q"]
        mismatch = plan["data_mismatch"]
        # 일치하지 않는 문항도 같은 문서에서 검색하되 분모에 0점으로 남긴다.
        gold = set() if mismatch else plan["gold"]
        candidates = plan["candidates"]
        query_metadata = {row: meta[row] for row in candidates}
        pages = plan["pages"]
        res = {"qid": query["qid"], "type": query["type"], "domain": query["domain"], "file_id": plan["doc"],
               "data_mismatch": mismatch, "candidate_recall": recall_at_k(candidates, gold, top_k),
               "missing_text_pages": sum(row in missing_text for row in pages),
               "missing_candidate_images": sum(row in missing_images for row in candidates),
               "failed_candidate_pages": sum(row in failed_pages for row in candidates)}
        rankings = {"text": plan["ranked_text"]}
        for cond, use_desc in (("obs", False), ("obs_desc", True)):
            corpus = {}
            for row in pages:
                text = texts.get(row, "")
                observation = query_metadata.get(row)
                if observation and observation.get("status") == "ok":
                    text = " ".join([text] + observation["observations"] + ([observation["description"]] if use_desc else []))
                corpus[str(row)] = text
            rankings[cond] = [int(row) for row, _ in Bm25Index(corpus).search(query["query"], k=len(pages))]
        for cond, ranked in rankings.items():
            hits = set(ranked)
            ranked = ranked + [row for row in pages if row not in hits]
            for k in RECALL_CUTOFFS:
                res[f"recall{k}_{cond}"] = recall_at_k(ranked, gold, k)
            res[f"mrr_{cond}"] = reciprocal_rank(ranked, gold)
        rows.append(res)

    (out_dir / "layer3_kopub_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    missing_candidates = (candidate_rows & missing_text) | missing_images
    result = summarize(rows, top_k, len(candidate_rows), sum(m.get("status") == "ok" for m in meta.values()),
                       failed_row_groups=failed_row_groups, missing_candidate_pages=len(missing_candidates))
    result["unit_errors"] = [
        {"unit": f"l3_kopub_page/{row:05d}", "status": m.get("status"), "error": m.get("error")}
        for row, m in meta.items() if m.get("status") != "ok"
    ]
    return result


def summarize(rows: list[dict], top_k: int, cand_pages: int, analyzed: int, *,
              failed_row_groups=(), missing_candidate_pages: int = 0) -> dict:
    """전체 질문과 누락 범위를 함께 보고한다. 데이터 불일치 점수는 0이다."""
    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 4) if xs and None not in xs else None

    failures = list(failed_row_groups)
    out = {"queries": len(rows), "top_k_candidates": top_k, "recall5_tautology": top_k <= 5,
           "candidate_pages": cand_pages, "analyzed_pages": analyzed,
           "data_mismatch": sum(bool(r.get("data_mismatch")) for r in rows),
           "data_mismatch_policy": "included_as_zero",
           "failed_row_groups": failures, "missing_row_groups": len({r["row_group"] for r in failures}),
           "missing_candidate_pages": missing_candidate_pages,
           "affected_queries": sum(bool(r.get("missing_text_pages") or r.get("missing_candidate_images")) for r in rows),
           "overall": {}, "by_type": {}}
    out["overall"] = {k: mean(r.get(k) for r in rows) for k in QUERY_METRICS}
    for t in sorted({r["type"] for r in rows}):
        rs = [r for r in rows if r["type"] == t]
        out["by_type"][t] = dict({k: mean(r.get(k) for r in rs) for k in QUERY_METRICS}, queries=len(rs))
    return out
