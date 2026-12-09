"""KoPub 검색 순위, 집계, 이전 체크포인트를 검증한다."""

import json

import pytest

from eval.table_vlm_proto import kopub, runner
from eval.table_vlm_proto.scorers.e2e_layer import reciprocal_rank
from eval.table_vlm_proto.vlm_client import CallStats

from test_tvp_fix4_kopub import _figure, _run, _write_corpus, _write_queries


@pytest.mark.parametrize(("ranking", "gold", "expected"), [
    (["a", "b"], ["a", "b"], 1.0),
    (["x", "y", "b", "a"], ["a", "b", "a"], 1 / 3),
    (["x", "y"], ["a"], 0.0),
    (["a"], [], 0.0),
    ([], ["a"], 0.0),
])
def test_reciprocal_rank(ranking, gold, expected):
    assert reciprocal_rank(iter(ranking), gold) == expected


def test_kopub_ranks_full_document_and_aggregates_planned_queries(tmp_path):
    corpus = _write_corpus(tmp_path, ["alpha"] * 7)
    _write_queries(tmp_path, [("alpha", [3]), ("alpha", [6])], [("doc", list(range(7)), [0, 1])])
    analyzed = []

    def analyze(image, **kwargs):
        page = int(image)
        analyzed.append(page)
        figure = _figure()
        if page == 3:
            figure["observations"] = [{"text": "alpha " * 4}]
        if page == 4:
            figure["description"] = {"text": "alpha " * 20}
        return figure

    summary, _ = _run(tmp_path, lambda: corpus.open("rb"), analyze, top_k=5)
    assert analyzed == [0, 1, 2, 3, 4]
    rows = json.loads((tmp_path / "layer3_kopub_rows.json").read_text(encoding="utf-8"))
    expected = {"text": (0, 0, 1, 1 / 4), "obs": (1, 1, 1, 1.0), "obs_desc": (0, 1, 1, 1 / 2)}
    for condition, values in expected.items():
        keys = [f"{metric}_{condition}" for metric in ("recall1", "recall3", "recall5", "mrr")]
        assert tuple(rows[0][key] for key in keys) == values
        assert tuple(rows[1][key] for key in keys) == (0, 0, 0, 1 / 7)
    assert [row["candidate_recall"] for row in rows] == [1, 0]
    assert summary["recall5_tautology"] is True
    assert summary["overall"]["mrr_text"] == 0.1964
    assert summary["by_type"]["text"]["mrr_obs_desc"] == 0.3214

    questions = [*rows, {"qid": 2, "type": "text"}, {"qid": 3, "type": "visual"}]
    failed = dict(rows[0], qid=3, type="visual", data_mismatch=True)
    scores = runner._kopub_query_scores({"query_results": [*rows, failed]}, questions)
    assert scores["coverage"] == {"planned": 4, "completed": 2, "failed": 1, "missing": 1}
    assert scores["coverage_by_type"]["text"] == {"planned": 3, "completed": 2, "failed": 0, "missing": 1}
    assert scores["overall"] == summary["overall"]
    assert scores["overall_planned"]["recall1_obs"] == 0.25
    assert scores["overall_planned"]["recall3_obs_desc"] == 0.25
    assert scores["overall_planned"]["recall5_text"] == 0.25
    assert scores["overall_planned"]["mrr_obs"] == 0.2857
    assert scores["by_type_planned"]["text"]["mrr_obs"] == 0.381
    assert scores["by_type"]["visual"]["mrr_obs"] is None
    assert scores["by_type_planned"]["visual"]["mrr_obs"] == 0.0


@pytest.mark.parametrize("gold_page", [1, 6])
def test_zero_score_gold_is_ranked_and_metadata_stays_with_its_candidates(tmp_path, gold_page):
    texts = [""] * 7
    texts[0] = "alpha"
    texts[gold_page] = "zulu"
    corpus = _write_corpus(tmp_path, texts)
    rows_file = tmp_path / "layer3_kopub_rows.json"
    pages = list(range(len(texts)))
    questions = [("alpha", [gold_page]), ("zulu", [gold_page])]
    analyzed = []

    def corpus_file():
        return corpus.open("rb")

    def analyze(image, **_):
        page = int(image)
        analyzed.append(page)
        if page == gold_page:
            return {**_figure(), "observations": [{"text": "alpha " * 5}], "description": {"text": "alpha"}}
        return _figure()

    _write_queries(tmp_path, questions[:1], [("doc", pages, [0])])
    summary, _ = _run(tmp_path, corpus_file, analyze, top_k=5)
    assert summary["candidate_pages"] == 1 and analyzed == [0]
    (first,) = json.loads(rows_file.read_text(encoding="utf-8"))
    assert first["candidate_recall"] == 0.0
    for condition in ("text", "obs", "obs_desc"):
        assert first[f"mrr_{condition}"] == 1 / (gold_page + 1)
        for k in (1, 3, 5):
            assert first[f"recall{k}_{condition}"] == float(gold_page < k)

    _write_queries(tmp_path, questions, [("doc", pages, [0, 1])])
    summary, _ = _run(tmp_path, corpus_file, analyze, top_k=5)
    assert summary["candidate_pages"] == 2 and analyzed == [0, gold_page]
    first_again, second = json.loads(rows_file.read_text(encoding="utf-8"))
    assert first_again == first
    assert second["candidate_recall"] == 1.0


@pytest.mark.parametrize("include_rows", [False, True])
def test_legacy_kopub_checkpoint_is_readable_and_rebuilt(tmp_path, monkeypatch, include_rows):
    def checkpoints(**kwargs):
        return runner.Checkpoints(tmp_path / "units", fingerprint_log=tmp_path / "unit_fingerprints.jsonl", **kwargs)

    hashes = ["qa hash", "annotations hash"]
    monkeypatch.setattr(runner, "_kopub_hashes", lambda _: hashes)
    question = {"qid": 0, "type": "cross"}
    mismatched = {"qid": 1, "type": "visual", "data_mismatch": True}
    old_scores = {"candidate_recall": 1.0, "recall5_text": 1.0, "recall5_obs": 1.0, "recall5_obs_desc": 1.0}
    legacy = {"queries": 1, "overall": old_scores, "by_type": {"cross": dict(old_scores, queries=1)}}
    if include_rows:
        legacy["query_results"] = [question | old_scores, mismatched | dict.fromkeys(old_scores, 0.0)]
    key = "l3_kopub_summary/run"
    old_record = checkpoints()(key, lambda: legacy, inputs=hashes)

    new_rows = [question | dict.fromkeys(kopub.QUERY_METRICS, 1.0),
                mismatched | dict.fromkeys(kopub.QUERY_METRICS, 0.0)]
    calls = []

    def rebuild(ctx, *, out_dir, top_k, **kwargs):
        calls.append(top_k)
        (out_dir / "layer3_kopub_rows.json").write_text(json.dumps(new_rows), encoding="utf-8")
        return kopub.summarize(new_rows, top_k, 1, 1)

    monkeypatch.setattr(kopub, "run", rebuild)
    plan = {"dir": tmp_path, "questions": [question, mismatched], "per_domain": 2, "top_k": 5, "source_hashes": hashes}
    errors = []
    ctx = {"kopub_plan": plan, "ck": checkpoints(read_only=True), "log": lambda _: None}
    legacy_summary = runner._layer3_kopub(ctx, tmp_path, errors)
    assert legacy_summary["overall"]["recall5_obs"] == 1.0
    assert legacy_summary["overall"].get("mrr_obs") is None
    assert legacy_summary["overall_planned"]["mrr_obs"] is None
    assert legacy_summary["by_type_planned"]["cross"]["recall3_obs"] is None
    assert legacy_summary["by_type_planned"]["visual"]["mrr_obs"] is None
    assert legacy_summary["by_type_planned"]["visual"]["recall5_obs"] == 0.0
    assert legacy_summary["coverage_by_type"]["visual"] == {"planned": 1, "completed": 0, "failed": 1, "missing": 0}
    assert not calls

    ctx["ck"] = checkpoints()
    fresh = runner._layer3_kopub(ctx, tmp_path, errors)
    assert fresh["overall"]["mrr_obs"] == fresh["by_type_planned"]["cross"]["recall3_obs"] == 1.0
    assert fresh["by_type_planned"]["visual"]["mrr_obs"] == 0.0
    assert runner._layer3_kopub(ctx, tmp_path, errors) == fresh
    saved = json.loads(ctx["ck"].path(key).read_text(encoding="utf-8"))
    assert saved["fingerprint"] != old_record["fingerprint"]
    assert ctx["ck"].stats == {"computed": 1, "reused": 1, "errors": 0}
    ctx["ck"] = checkpoints(read_only=True)
    assert runner._layer3_kopub(ctx, tmp_path, errors) == fresh
    assert calls == [5]
    assert errors == []


@pytest.mark.parametrize("top_k", [5, 10])
def test_kopub_report_shows_ranking_metrics_and_candidate_warning(tmp_path, top_k):
    rows = [dict.fromkeys(kopub.QUERY_METRICS, 0.5) | {"qid": qid, "type": kind}
            for qid, kind in enumerate(("cross", "text", "visual"))]
    summary = kopub.summarize(rows, top_k, 3, 3)
    assert summary["recall5_tautology"] == (top_k == 5)
    metrics = {
        "started": "test", "tier": "standard", "vlm_mode": "mock", "model": "fake",
        "docling": {"do_ocr": False, "table_former_mode": "test", "do_cell_matching": False},
        "vlm_calls": CallStats().as_dict(),
        "layer3": {"kopub": runner._kopub_query_scores(dict(summary, query_results=rows), rows)},
    }
    report = runner.write_report(tmp_path, metrics).read_text(encoding="utf-8")
    assert "| 후보 재현율(글자 상위 K) | Recall@1 | Recall@3 | Recall@5 | MRR |" in report
    for basis in ("성공 항목 기준", "예정 전체 기준"):
        for group in ("전체", "cross", "text", "visual"):
            for condition in ("글자만", "+관찰값", "+관찰값+설명"):
                assert f"| {basis} | {group} | {condition} | 50.0% | 50.0% | 50.0% | 50.0% | 0.5000 |" in report
    warning = "순위 개선은 Recall@1, Recall@3, MRR로 확인하세요."
    assert (warning in report) == (top_k == 5)
