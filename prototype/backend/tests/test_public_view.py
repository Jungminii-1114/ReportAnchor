from reportanchor.public_view import (
    ComparisonFormula,
    compose_checklist,
    compose_comparison,
    compose_search,
    compose_t01,
)


def evidence(chunk_id, page):
    return {
        "chunk_id": chunk_id, "document_id": "doc", "document_version": "v1", "pages": [page, page + 1],
        "chunk_text": "원문 발췌. " * 60, "context_text": "확장 문맥",
        "source_refs": [{"block_id": "b2"}, {"block_id": "b1"}, {"block_id": "b2"}],
        "expanded_source_refs": [{"block_id": "b3"}],
    }


DOCS = {"doc": {"title": "문서 제목"}}


def test_t01_cites_only_referenced_evidence_in_segment_order():
    first, second = evidence("first", 1), evidence("second", 3)
    ev_by_id = {"first": first, "second": second, "alias": second, "unused": evidence("unused", 4)}
    verified = [
        {"claim_text": "첫 번째 주장.", "evidence_refs": ["second", "alias", "first"]},
        {"claim_text": "두 번째 주장.", "evidence_refs": ["first", "second"]},
    ]
    view = compose_t01(verified, ev_by_id, DOCS, excluded_count=2).model_dump()
    assert view["blocks"] == [{"type": "paragraph", "segments": [
        {"text": "첫 번째 주장.", "cite": [1, 2]}, {"text": "두 번째 주장.", "cite": [2, 1]},
    ]}]
    assert [(c["n"], c["chunk_id"], c["page"]) for c in view["citations"]] == [(1, "second", 3), (2, "first", 1)]
    assert view["citations"][0] == {
        "n": 1, "chunk_id": "second", "document_id": "doc", "document_version": "v1", "title": "문서 제목",
        "page": 3, "quote": second["chunk_text"][:300], "highlight_block_ids": ["b2", "b1"], "block_only": False,
    }
    assert view["notices"] == [
        {"code": "claims_excluded", "text": "일부 항목은 문서에서 충분한 근거를 확인하지 못해 제외했습니다."}
    ]


def test_t01_without_verified_claims_uses_fixed_paragraph():
    view = compose_t01([], {"unused": evidence("unused", 1)}, DOCS, excluded_count=1)
    assert view.blocks[0].segments[0].model_dump() == {"text": "근거로 확인된 답변이 없습니다.", "cite": []}
    assert view.citations == [] and len(view.notices) == 1


def test_search_cites_search_results_in_one_segment():
    view = compose_search([evidence("second", 2), evidence("first", 1)], DOCS)
    assert view.blocks[0].segments[0].model_dump() == {"text": "관련 원문 2건을 찾았습니다.", "cite": [1, 2]}
    assert [c.chunk_id for c in view.citations] == ["second", "first"]
    assert view.notices == []


def test_checklist_uses_verdict_contract_and_item_citations():
    items = [
        {"label": "항목 A", "verdict": "met", "detail": "확인했습니다.", "evidence_refs": ["second"]},
        {"label": "항목 B", "verdict": "not_met", "detail": None, "evidence_refs": ["first", "second"]},
        {"label": "항목 C", "verdict": "undetermined", "detail": None, "evidence_refs": []},
    ]
    ev_by_id = {"first": evidence("first", 1), "second": evidence("second", 2)}
    view = compose_checklist("검토 결과", items, ev_by_id, DOCS).model_dump()
    assert view["blocks"] == [{"type": "checklist", "summary": "검토 결과", "items": [
        {"label": "항목 A", "verdict": "met", "detail": "확인했습니다.", "cite": [1]},
        {"label": "항목 B", "verdict": "not_met", "detail": None, "cite": [2, 1]},
        {"label": "항목 C", "verdict": "undetermined", "detail": None, "cite": []},
    ]}]
    assert [c["chunk_id"] for c in view["citations"]] == ["second", "first"]


def test_comparison_uses_segment_citations_and_optional_formula():
    ev_by_id = {"first": evidence("first", 1), "second": evidence("second", 2)}
    parts = [("차이는 10입니다.", ["second", "first"]), ("첫 값은 20입니다.", ["second"])]
    formula = ComparisonFormula(display="20 - 10 = 10", detail=None, baseline_note="둘째 값이 기준입니다.")
    view = compose_comparison(parts, formula, ev_by_id, DOCS).model_dump()
    assert view["blocks"] == [{"type": "comparison", "sentence": [
        {"text": "차이는 10입니다.", "cite": [1, 2]}, {"text": "첫 값은 20입니다.", "cite": [1]},
    ], "formula": formula.model_dump()}]
    assert [c["chunk_id"] for c in view["citations"]] == ["second", "first"]
    assert compose_comparison(parts, None, ev_by_id, DOCS).blocks[0].formula is None
