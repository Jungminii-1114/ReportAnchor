"""Public T-01 projection for table checks and related figures."""

from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reportanchor.public_view import PublicAnswer
from reportanchor.rag_adapter import MAX_ENGINE_TOP_K, RagAdapter
from reportanchor.router import RouteDecision


DOCS = {"doc": {"document_id": "doc", "document_version": "v1", "title": "예산 보고서"}}
QUESTION = "운영비와 인건비는 얼마인가요?"
VERIFIED_TEXT = "운영비 예산이 보고서에 있습니다."
TABLE_CHECK_TEXT = "운영비는 56백만원입니다."


def source(chunk_id, page, text, **fields):
    return {"chunk_id": chunk_id, "document_key": "doc", "pages": [page], "text": text,
            "source_spans": [{"block_id": f"{chunk_id}-block"}], **fields}


def claim(claim_id, text, *refs):
    return {"claim_id": claim_id, "claim_text": text, "evidence_refs": list(refs)}


def workflow(*, status="success", verified=(), unconfirmed=(), sources=()):
    return {"kind": "workflow", "workflow_result": {"status": status, "verified_claims": list(verified),
                                                     "unconfirmed_items": list(unconfirmed)},
            "sources": list(sources)}


@pytest.fixture
def adapter():
    adapter = RagAdapter.__new__(RagAdapter)
    adapter.lock = Lock()
    adapter.captured = {}
    adapter.workspace = Mock()
    adapter.workspace.submit_task.return_value = {"job_id": "engine-job"}
    adapter.workspace.search.return_value = {"sources": []}
    adapter._wait_engine = Mock()
    return adapter


def run_t01(adapter, result):
    adapter._wait_engine.return_value = {"status": "completed", "kind": "qa", "result": result}
    decision = RouteDecision("T-01", None, "T-01", "T-01")
    review = adapter._run_tool("job", "ref", "qa", QUESTION, 5, ["doc"], DOCS, decision, None, [])
    return PublicAnswer.model_validate(review)


def test_table_checks_restore_only_the_labeled_text_and_link_table_evidence(adapter):
    table = source("table", 4, "운영비 34백만원, 인건비 56백만원")
    body = source("body", 1, VERIFIED_TEXT)
    figure = source("figure", 18, "그림 설명", search_only=True)
    item = {**claim("unchecked", None, "table", "body", "figure"), "reason_code": "table_check_needed",
            "reason": "비공개 검증 사유"}
    second = {**claim("second", None, "table"), "reason_code": "table_check_needed"}
    other = {**claim("other", None, "body"), "reason_code": "insufficient"}
    result = workflow(verified=[claim("verified", VERIFIED_TEXT, "body"),
                                claim("duplicate", f" {TABLE_CHECK_TEXT}  ", "table")],
                      unconfirmed=[item, second, other], sources=[body, table, figure])
    # Workspace removes all unconfirmed text from its own response after sending the workflow state to private_sink.
    adapter._capture("qjob", "qa", {
        "result": {"unconfirmed_items": [{**item, "claim_text": TABLE_CHECK_TEXT},
                                         {**second, "claim_text": "인건비는 34백만원입니다."},
                                         {**other, "claim_text": "비공개 초안"}]},
        "n02": {"data": {"evidence_items": [{"chunk_id": "table", "source_refs": [{"layer": "table_figure"}]},
                                            {"chunk_id": "body", "source_refs": [{}]},
                                            {"chunk_id": "figure", "source_refs": [{"layer": "table_figure"}],
                                             "search_only": True}]}},
    })

    review = run_t01(adapter, result)

    assert review.thread_status == "partial" and review.evidence_incomplete
    assert review.summary_text == VERIFIED_TEXT
    assert [item.claim_id for item in review.verified_claims] == ["verified"]
    items = {item.claim_id: item for item in review.unconfirmed_items}
    assert items["duplicate"].verdict == "contradicted"
    assert items["unchecked"].reason_code == "table_check_needed"
    assert items["unchecked"].verdict == "insufficient"
    assert all(item.claim_text is None for item in items.values())
    assert [block.segments[0].model_dump() for block in review.answer.blocks] == [
        {"text": VERIFIED_TEXT, "cite": [1]},
        {"text": f"[표 확인 필요] {TABLE_CHECK_TEXT}", "cite": [2]},
        {"text": "[표 확인 필요] 인건비는 34백만원입니다.", "cite": [2]},
    ]
    assert [(ref.chunk_id, ref.page, ref.highlight_block_ids) for ref in review.answer.citations] == [
        ("body", 1, ["body-block"]), ("table", 4, ["table-block"]),
    ]
    assert [notice.code for notice in review.answer.notices].count("table_check_needed") == 1
    assert "비공개" not in review.model_dump_json()


@pytest.mark.parametrize(
    ("claim_text", "display_text"),
    [
        ("운영비는 100~200백만원입니다.", "운영비는 100-200백만원입니다."),
        ("운영비는 100 ~ 200백만원입니다.", "운영비는 100 - 200백만원입니다."),
        ("운영비는 ~100백만원입니다.", "표 값을 확인하지 못한 문장이 있습니다."),
        ("운영비는 100~200백만원이고 인건비는 ~100백만원입니다.", "표 값을 확인하지 못한 문장이 있습니다."),
    ],
)
def test_table_check_rewrites_only_numeric_ranges(adapter, claim_text, display_text):
    table = source("table", 4, "운영비 100백만원", layer="table_figure")
    body = source("body", 1, VERIFIED_TEXT)
    item = {**claim("unchecked", claim_text, "table", "body"), "reason_code": "table_check_needed"}

    review = run_t01(adapter, workflow(unconfirmed=[item], sources=[table, body]))

    segment, = review.answer.blocks[-1].segments
    citation, = review.answer.citations
    assert segment.text == f"[표 확인 필요] {display_text}"
    assert segment.cite == [citation.n]
    assert (citation.chunk_id, citation.page) == ("table", 4)
    assert review.unconfirmed_items[0].claim_text is None


@pytest.mark.parametrize("has_verified", [True, False], ids=["complete", "insufficient"])
def test_related_figures_link_to_pages_and_leave_verified_content_unchanged(adapter, has_verified):
    body = source("body", 1, VERIFIED_TEXT)
    result = workflow(verified=[claim("verified", VERIFIED_TEXT, "body")] if has_verified else [],
                      sources=[body] if has_verified else [])
    baseline = run_t01(adapter, result)
    figure = source("figure", 18, "그림 설명", context_text="[검색 전용 · 미검증] 그림 설명", search_only=True)
    other_hit = source("other", 21, "다른 자료", search_only=True)
    adapter.workspace.search.return_value = {"sources": [body, figure, other_hit]}
    adapter.workspace.demo.return_value = SimpleNamespace(lookup={"figure": {"figure_context": {"kind": "chart"}},
                                                                 "other": {"search_only": True}})

    review = run_t01(adapter, result)

    adapter.workspace.search.assert_called_with(QUESTION, MAX_ENGINE_TOP_K, ["doc"], include_search_only=True)
    for field in ("thread_status", "summary_text", "verified_claims", "evidence_incomplete"):
        assert getattr(review, field) == getattr(baseline, field)
    assert review.answer.blocks[:-1] == baseline.answer.blocks
    assert review.answer.citations[:-1] == baseline.answer.citations
    assert review.sources[:-1] == baseline.sources
    assert review.sources[-1].model_dump()["search_only"] is True
    assert review.sources[-1].chunk_id == "figure"
    ref = review.answer.citations[-1]
    assert (ref.chunk_id, ref.document_id, ref.page) == ("figure", "doc", 18)
    assert ref.quote.startswith("[검색 전용 · 미검증]")
    assert review.answer.blocks[-1].segments[-1].model_dump() == {"text": "18쪽", "cite": [ref.n]}
    notice, = [notice for notice in review.answer.notices if notice.code == "related_figures"]
    assert "PDF 원본" in notice.text


def test_related_figures_after_three_higher_ranked_body_hits(adapter):
    body_hits = [source(f"body-{page}", page, VERIFIED_TEXT) for page in (1, 2, 3)]
    figures = [
        source(f"figure-{page}", page, "그림 설명", context_text="[검색 전용 · 미검증] 그림 설명", search_only=True)
        for page in (18, 21, 25, 30)
    ]
    ranked_hits = [*body_hits, *figures]

    def search(question, top_k, ids, *, include_search_only):
        return {"sources": ranked_hits[:top_k]}

    adapter.workspace.search.side_effect = search
    adapter.workspace.demo.return_value = SimpleNamespace(
        lookup={figure["chunk_id"]: {"figure_context": {"kind": "chart"}} for figure in figures}
    )

    review = run_t01(adapter, workflow())

    assert [source.chunk_id for source in review.sources] == ["figure-18", "figure-21", "figure-25"]
    assert [citation.page for citation in review.answer.citations] == [18, 21, 25]
    assert [segment.cite for segment in review.answer.blocks[-1].segments[1:]] == [[1], [2], [3]]


def test_verified_claim_never_cites_a_search_only_figure(adapter):
    body = source("body", 1, VERIFIED_TEXT)
    figure = source("figure", 18, "미검증 수치", context_text="[검색 전용 · 미검증] 미검증 수치", search_only=True)
    result = workflow(verified=[claim("mixed", VERIFIED_TEXT, "figure", "body"),
                                claim("figure-only", "그림에만 있는 미검증 수치", "figure")],
                      sources=[body, figure])
    baseline = run_t01(adapter, result)
    adapter.workspace.search.return_value = {"sources": [figure]}
    adapter.workspace.demo.return_value = SimpleNamespace(lookup={"figure": {"figure_context": {"kind": "chart"}}})

    review = run_t01(adapter, result)

    verified, = review.verified_claims
    assert verified.evidence_refs == ["body"]
    segment, = review.answer.blocks[0].segments
    citation, figure_citation = review.answer.citations
    assert segment.cite == [citation.n] and citation.chunk_id == "body"
    assert review.answer.blocks[-1].segments[-1].cite == [figure_citation.n]
    assert review.thread_status == baseline.thread_status
    assert review.summary_text == baseline.summary_text == VERIFIED_TEXT
    assert review.verified_claims == baseline.verified_claims


def test_related_figure_search_failure_leaves_t01_answer_unchanged(adapter):
    result = workflow()
    baseline = run_t01(adapter, result)
    adapter.workspace.search.side_effect = RuntimeError("검색 실패")

    assert run_t01(adapter, result) == baseline


def test_t01_workflow_error_skips_related_figure_search(adapter):
    review = run_t01(adapter, workflow(status="error"))

    assert review.thread_status == "error"
    adapter.workspace.search.assert_not_called()
