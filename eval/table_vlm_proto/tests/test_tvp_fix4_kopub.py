"""KoPub·K-DTC의 문서 귀속, parquet 복구, 체크포인트를 검증한다."""

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eval.table_vlm_proto import kdtc, kopub
from eval.table_vlm_proto.runner import Checkpoints, _kopub_query_scores
from eval.table_vlm_proto.vlm_client import MockVlmClient, VlmResponseError


def _write_corpus(directory, texts, *, group_size=2):
    """본문과 쪽별 모의 이미지가 있는 로컬 parquet을 만든다."""
    path = directory / "corpus.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"text": text, "image": {"bytes": str(row).encode()}}
        for row, text in enumerate(texts)
    ]), path, row_group_size=group_size)
    return path


def _write_queries(directory, queries, annotations):
    """질문과 조회 번호를 포함한 annotation을 로컬에 쓴다."""
    pq.write_table(pa.Table.from_pylist([
        {"query": text, "ground_truth": gold, "type": "text", "domain": "sample"}
        for text, gold in queries
    ]), directory / "SDS-KoPub-QA.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"file_id": file_id, "page_indices": pages, "query_indices": qids}
        for file_id, pages, qids in annotations
    ]), directory / "SDS-KoPub-annotations.parquet")


def _run(base, corpus_file, analyze, *, retry=False, read_only=False, pmap=None, top_k=1):
    """실제 Checkpoints와 모의 이미지 분석기를 연결한다."""
    checkpoint = Checkpoints(base / "units", retry_errors=retry, read_only=read_only, log=lambda _: None)
    ctx = {"figure_analyzer": SimpleNamespace(analyze=analyze), "checkpoint": checkpoint, "pmap": pmap}
    result = kopub.run(ctx, per_domain=None, top_k=top_k, out_dir=base, base=base, corpus_file=corpus_file,
                       read_only=read_only, log=lambda _: None)
    return result, checkpoint


def _figure():
    """성공한 모의 관찰 결과를 만든다."""
    return {"observations": [], "description": None, "review": {"status": "ok", "reasons": []}}


def test_queries_use_annotation_and_score_cross_document_gold_as_zero(tmp_path):
    """정답이 다른 문서에 있더라도 지정 문서에서 검색하고 분모에 넣는다."""
    corpus = _write_corpus(tmp_path, ["shared", "xyz", "shared", "omega"])
    _write_queries(tmp_path, [("omega", [3]), ("shared", [0, 2])],
                   [("a", [1, 0], [1]), ("b", [2, 3], [0])])
    seen = []

    def analyze(image, **kwargs):
        seen.append((int(image), kwargs["page"]))
        return _figure()

    result, _ = _run(tmp_path, lambda: corpus.open("rb"), analyze, top_k=2)
    rows = json.loads((tmp_path / "layer3_kopub_rows.json").read_text(encoding="utf-8"))
    assert seen == [(0, 1), (3, 2)]
    assert [(row["file_id"], row["data_mismatch"], row["recall5_obs"]) for row in rows] == [
        ("b", False, 1), ("a", True, 0),
    ]
    assert result["queries"] == 2
    assert result["overall"] == {
        "candidate_recall": 0.5,
        "recall1_text": 0.5, "recall3_text": 0.5, "recall5_text": 0.5, "mrr_text": 0.5,
        "recall1_obs": 0.5, "recall3_obs": 0.5, "recall5_obs": 0.5, "mrr_obs": 0.5,
        "recall1_obs_desc": 0.5, "recall3_obs_desc": 0.5, "recall5_obs_desc": 0.5, "mrr_obs_desc": 0.5,
    }
    assert all(rows[1][metric] == 0.0 for metric in result["overall"])
    assert result["data_mismatch"] == 1 and result["data_mismatch_policy"] == "included_as_zero"


def test_reopens_failed_groups_and_analyzes_available_images_in_order(tmp_path, monkeypatch):
    """영구 실패한 그룹 뒤도 계속 처리하고 앞 그룹 분석을 먼저 시작한다."""
    corpus = _write_corpus(tmp_path, ["alpha", "", "beta", "", "gamma", "", "delta", ""])
    _write_queries(tmp_path, [("alpha", [0]), ("beta", [2]), ("gamma", [4]), ("delta", [6])],
                   [(f"d{i}", [2 * i, 2 * i + 1], [i]) for i in range(4)])
    events, handles, waits = [], [], []
    original_parquet = pq.ParquetFile

    def open_corpus():
        if handles:
            assert handles[-1].closed
        handle = corpus.open("rb")
        handles.append(handle)
        return handle

    class InterruptedParquet(original_parquet):
        def iter_batches(self, *, row_groups, columns, batch_size):
            key = (columns[0], row_groups[0])
            previous = sum(event[:2] == key for event in events if isinstance(event, tuple))
            events.append((*key, len(handles)))
            assert batch_size == 32
            if key == ("text", 1):
                raise OSError("text read failed")
            if key == ("image", 2):
                raise ValueError("image parquet failed")
            if key == ("image", 3) and previous == 0:
                raise OSError("temporary image read failure")
            return super().iter_batches(row_groups=row_groups, columns=columns, batch_size=batch_size)

        def read_row_group(self, *args, **kwargs):
            pytest.fail("the whole row group was read")

    monkeypatch.setattr(pq, "ParquetFile", InterruptedParquet)
    monkeypatch.setattr(kopub, "sleep", waits.append)

    def analyze(image, **_):
        events.append(f"analyze-{image.decode()}")
        return _figure()

    result, _ = _run(tmp_path, open_corpus, analyze)
    assert result["queries"] == 4
    assert result["candidate_pages"] == 3
    assert result["analyzed_pages"] == 2
    assert result["missing_candidate_pages"] == 1
    assert result["affected_queries"] == result["missing_row_groups"] == 2
    assert {(f["column"], f["row_group"], f["attempts"]) for f in result["failed_row_groups"]} == {
        ("text", 1, 3), ("image", 2, 3),
    }
    assert result["unit_errors"] == [{"unit": "l3_kopub_page/00004", "status": "no_image", "error": None}]
    rows = json.loads((tmp_path / "layer3_kopub_rows.json").read_text(encoding="utf-8"))
    assert rows[2]["missing_candidate_images"] == 1
    assert rows[2]["failed_candidate_pages"] == 0
    assert waits == [1, 2, 1, 2, 1]
    for column, group, count in [("text", 1, 3), ("image", 2, 3), ("image", 3, 2)]:
        reads = [event[2] for event in events if isinstance(event, tuple) and event[:2] == (column, group)]
        assert len(reads) == len(set(reads)) == count
    assert events.index("analyze-0") < next(i for i, event in enumerate(events)
                                            if isinstance(event, tuple) and event[:2] == ("image", 2))
    assert events[-1] == "analyze-6"
    assert all(handle.closed for handle in handles)


def test_image_group_keeps_first_batch_when_later_batches_fail(tmp_path, monkeypatch):
    """큰 그룹의 앞에서 받은 이미지는 이후 배치가 실패해도 분석한다."""
    texts = [""] * 81
    for row, text in ((0, "alpha"), (65, "bravo"), (80, "charlie")):
        texts[row] = text
    corpus = _write_corpus(tmp_path, texts, group_size=80)
    _write_queries(tmp_path, [("alpha", [0]), ("bravo", [65]), ("charlie", [80])],
                   [("large", list(range(80)), [0, 1]), ("tail", [80], [2])])
    original_parquet = pq.ParquetFile
    yielded = []

    class InterruptedBatch(original_parquet):
        def iter_batches(self, *, row_groups, columns, batch_size):
            batches = super().iter_batches(row_groups=row_groups, columns=columns, batch_size=batch_size)
            for i, batch in enumerate(batches):
                assert batch.num_rows <= 32
                if columns == ["image"] and row_groups == [0]:
                    if i == 1:
                        raise ValueError("broken second image batch")
                    yielded.append(batch.num_rows)
                yield batch

    monkeypatch.setattr(pq, "ParquetFile", InterruptedBatch)
    monkeypatch.setattr(kopub, "sleep", lambda _: None)
    seen = []

    def analyze(image, **_):
        seen.append(int(image))
        return _figure()

    result, _ = _run(tmp_path, lambda: corpus.open("rb"), analyze)
    assert yielded == [32, 32, 32]
    assert seen == [0, 80]
    assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["0.img", "80.img"]
    assert result["missing_candidate_pages"] == result["affected_queries"] == 1


@pytest.mark.parametrize("review", [
    {"status": "repair_rejected", "reasons": ["broken"]},
    {"status": "needs_review", "reasons": ["figure_model_failed"]},
])
def test_observation_failure_is_an_error_and_only_failed_page_retries(tmp_path, review):
    """관찰값 실패를 체크포인트 오류로 남기고 성공한 쪽은 재사용한다."""
    corpus = _write_corpus(tmp_path, ["alpha", "bravo"])
    _write_queries(tmp_path, [("alpha", [0]), ("bravo", [1])], [("d", [0, 1], [0, 1])])
    seen = []

    def analyze(image, **_):
        seen.append(int(image))
        return {**_figure(), "review": review} if image == b"0" else _figure()

    result, checkpoint = _run(tmp_path, lambda: corpus.open("rb"), analyze)
    failed = json.loads(checkpoint.path("l3_kopub_page/00000").read_text(encoding="utf-8"))
    assert failed["status"] == "error"
    assert result["analyzed_pages"] == 1
    assert result["unit_errors"] == [{"unit": "l3_kopub_page/00000", "status": "error",
                                      "error": review["reasons"][0]}]
    rows = json.loads((tmp_path / "layer3_kopub_rows.json").read_text(encoding="utf-8"))
    assert [row["failed_candidate_pages"] for row in rows] == [1, 0]
    assert rows[0]["missing_candidate_images"] == 0 and rows[0]["mrr_obs"] == 1.0
    scores = _kopub_query_scores({"query_results": rows}, rows)
    assert scores["coverage"] == {"planned": 2, "completed": 1, "failed": 1, "missing": 0}
    assert scores["overall"]["mrr_obs"] == 1.0
    assert scores["overall_planned"]["mrr_obs"] == 0.5

    def no_source():
        pytest.fail("all parquet data should be cached")

    def retry(image, **_):
        seen.append(int(image))
        return _figure()

    repaired, _ = _run(tmp_path, no_source, retry, retry=True)
    assert repaired["analyzed_pages"] == 2 and repaired["unit_errors"] == []
    replayed, _ = _run(tmp_path, no_source, retry, read_only=True)
    assert replayed == repaired
    assert seen == [0, 1, 0]


def test_page_metadata_uses_shared_pmap(tmp_path):
    """같은 그룹의 두 후보가 병렬 실행기에 전달된다."""
    corpus = _write_corpus(tmp_path, ["alpha", "bravo"])
    _write_queries(tmp_path, [("alpha", [0]), ("bravo", [1])], [("d", [0, 1], [0, 1])])
    calls = []
    barrier = Barrier(2, timeout=3)

    def pmap(fn, items):
        entries = list(items)
        calls.append([row for row, _ in entries])
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(fn, item) for item in entries]
            return list(zip(entries, (future.result() for future in futures), strict=True))

    def analyze(_image, **_):
        barrier.wait()
        return _figure()

    result, _ = _run(tmp_path, lambda: corpus.open("rb"), analyze, pmap=pmap)
    assert calls == [[0, 1]] and result["analyzed_pages"] == 2


def test_pmap_exception_keeps_other_candidate_results_with_two_argument_checkpoint(tmp_path):
    """항목별 예외가 다른 쪽 결과에 영향을 주지 않는다."""
    corpus = _write_corpus(tmp_path, ["alpha", "bravo"])
    _write_queries(tmp_path, [("alpha", [0]), ("bravo", [1])], [("d", [0, 1], [0, 1])])

    def checkpoint(_key, compute):
        return compute()

    def pmap(fn, items):
        first, second = items
        return [(first, OSError("mock worker failure")), (second, fn(second))]

    ctx = {"figure_analyzer": SimpleNamespace(analyze=lambda *_args, **_kwargs: _figure()),
           "checkpoint": checkpoint, "pmap": pmap}
    result = kopub.run(ctx, per_domain=None, top_k=1, out_dir=tmp_path, base=tmp_path,
                       corpus_file=lambda: corpus.open("rb"), log=lambda _: None)
    assert result["candidate_pages"] == 2 and result["analyzed_pages"] == 1
    assert result["unit_errors"] == [{"unit": "l3_kopub_page/00000", "status": "error",
                                      "error": "OSError: mock worker failure"}]


def test_kdtc_invalid_answer_is_scored_but_request_error_reaches_checkpoint(tmp_path):
    """보기 밖 모델 응답과 호출 예외가 서로 다른 체크포인트 상태를 갖는다."""
    item = {"index": "1", "category": "표", "question": "선택", "A": "가", "B": "나", "C": "다", "D": "라",
            "answer": "A", "image": base64.b64encode(b"image").decode()}
    invalid_client = MockVlmClient({"chart_qa": lambda _: {"answer": "E"}})

    def fail(_request):
        raise VlmResponseError("response failed")

    failing_client = MockVlmClient({"chart_qa": fail})
    with pytest.raises(VlmResponseError, match="response failed"):
        kdtc.ask(failing_client, item)

    checkpoint = Checkpoints(tmp_path / "units", log=lambda _: None)
    invalid = checkpoint("invalid", lambda: kdtc.ask(invalid_client, item))
    failed = checkpoint("error", lambda: kdtc.ask(failing_client, item))
    assert invalid["status"] == "ok" and invalid["invalid"] and invalid["pred"] is None
    assert not invalid["correct"]
    assert kdtc.score([invalid])["accuracy"] == 0
    assert kdtc.score([invalid])["invalid_answers"] == 1
    assert failed["status"] == "error" and "VlmResponseError" in failed["error"]
