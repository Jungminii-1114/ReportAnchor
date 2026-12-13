"""엔진 내부를 직접 불러 중간 산출물을 기록한다.

- 검색(실험 02): T-01과 같은 입력(`primary` 색인, 자료함 검색 프로필, `fixed-context-v1`)으로
  N-01 후보 → N-02 근거 문맥 → 후보가 0개일 때 재검색(#59)을 재현한다. 진단용으로 "항상 확장" 결과도 남긴다.
- 표(실험 01): 자료함의 청크·표 셀(`table_context.cells`)과 PyMuPDF 기준선(평문, `find_tables`)을 같은 형식으로 뽑는다.
"""
from __future__ import annotations

from uuid import uuid4


def _dense_fallback(diagnostics) -> bool:
    """N-01은 검색기의 dense_fallback을 dense_embedding 단계의 오류 코드로 변환한다."""
    if not isinstance(diagnostics, dict):
        return False
    if diagnostics.get("dense_fallback") is True:
        return True
    step = diagnostics.get("dense_embedding")
    code = step.get("error_code") if isinstance(step, dict) else getattr(step, "error_code", None)
    return code == "DENSE_FALLBACK"


def agent_dense_fallback(run: dict) -> bool:
    """H-02의 n01, 기준별 records, 비교 대상별 searches에서 한 번이라도 대체 검색했는지 확인한다."""
    def reported(value) -> bool:
        if isinstance(value, dict):
            # evidence_report의 dense_fallback 표시와 공개 답변의 dense_fallback 안내도 함께 센다(T-04 등).
            if value.get("dense_fallback") is True or value.get("code") == "dense_fallback":
                return True
            return _dense_fallback(value.get("diagnostics")) or any(reported(item) for item in value.values())
        if isinstance(value, list):
            return any(reported(item) for item in value)
        return False

    return reported(run.get("captured")) or reported(run.get("result"))


# ---------------------------------------------------------------- 실험 02
def _pages_of(item, chunks, blocks) -> list[int]:
    pages = set(chunks.get(item.chunk_id, {}).get("pdf_pages") or [])
    for ref in list(item.source_refs or []) + list(getattr(item, "expanded_source_refs", None) or []):
        if isinstance(ref, dict):
            page = ref.get("pdf_page") or blocks.get(ref.get("block_id"), {}).get("pdf_page")
            if isinstance(page, int):
                pages.add(page)
    return sorted(pages)


def retrieval_trace(workspace, document_ids: list[str], question: str, *, top_k: int = 5) -> dict:
    from rag.contracts import RetrievalRequest
    from rag.nodes.get_source_context import get_source_context
    from rag.nodes.retrieve_evidence import retrieve_evidence
    try:
        from rag.retrieval.query_expansion import expand_query
    except ImportError:  # #59 이전 커밋
        expand_query = None

    approvals: dict = {}
    _, retriever, chunks, blocks, scope = workspace._inputs(document_ids, "primary", approval_snapshot=approvals)
    profile = workspace._retrieval_profile() if hasattr(workspace, "_retrieval_profile") else "bm25-baseline-v1"

    def run(text: str) -> tuple[dict, bool]:
        result = retrieve_evidence(RetrievalRequest("eval_" + uuid4().hex[:12], text, scope, profile),
                                   retriever, top_k=top_k)
        candidates = list(result.data.candidates) if result.data else []
        out = dict(status=result.status, candidates=[
            dict(rank=c.rank, chunk_id=c.chunk_id, pages=list(chunks[c.chunk_id].get("pdf_pages") or []),
                 text=chunks[c.chunk_id].get("text", ""), review_required=bool(chunks[c.chunk_id].get("review_required")))
            for c in candidates], context=[], context_status=None, excluded=[])
        if candidates:
            context = get_source_context(result.data, chunks, blocks, document_scope=scope,
                                         config=workspace.context_config, context_profile_ref="fixed-context-v1",
                                         human_approvals=approvals)
            out["context_status"] = context.status
            if context.data:
                out["context"] = [dict(chunk_id=item.chunk_id, rank=item.retrieval_rank,
                                       pages=_pages_of(item, chunks, blocks), text=item.context_text,
                                       truncated=item.context_truncated)
                                  for item in context.data.evidence_items if not getattr(item, "search_only", False)]
            out["excluded"] = sorted({ref for diag in (context.diagnostics or {}).values()
                                      for ref in (getattr(diag, "excluded_refs", None) or [])})
        return out, _dense_fallback(getattr(result, "diagnostics", None))

    original, fallback = run(question)
    expanded_query = expand_query(question) if expand_query else None
    always, expanded_fallback = run(expanded_query) if expanded_query else (None, False)
    triggered = not original["candidates"] and expanded_query is not None
    retry = always if triggered else None
    used = retry if retry and retry["candidates"] else original
    return dict(original=original, expansion=dict(available=expand_query is not None, query=expanded_query,
                                                  triggered=triggered, used_retry=used is retry, result=used),
                expansion_always=always, dense_fallback=fallback or (triggered and expanded_fallback))


# ---------------------------------------------------------------- 실험 01
def _cell_page(fact: dict, chunk: dict) -> int | None:
    page = ((fact.get("source_cell") or {}).get("source_span") or {}).get("pdf_page")
    if isinstance(page, int):
        return page
    pages = chunk.get("pdf_pages") or []
    return pages[0] if pages else None


def engine_table_dump(demo) -> dict:
    """자료함 청크에서 셀·청크·쪽별 텍스트를 뽑는다(Ours, 그리고 pymupdf 자료함이면 B0의 청크)."""
    cells, chunk_rows, page_text = [], [], {}
    for chunk in demo.chunks:
        pages = list(chunk.get("pdf_pages") or [])
        text = chunk.get("text", "")
        chunk_rows.append(dict(chunk_id=chunk["chunk_id"], pages=pages, text=text,
                               table=bool(chunk.get("table_context")), review_required=bool(chunk.get("review_required"))))
        for page in pages:
            page_text.setdefault(page, []).append(text)
        context = chunk.get("table_context") or {}
        table_unit = context.get("unit") if isinstance(context.get("unit"), str) else None
        for fact in context.get("cells") or []:
            cells.append(dict(page=_cell_page(fact, chunk), chunk_id=chunk["chunk_id"],
                              value=fact.get("display_value") or fact.get("value"),
                              row=list(fact.get("display_row_header_path") or fact.get("row_header_path") or []),
                              col=list(fact.get("display_column_header_path") or fact.get("column_header_path") or []),
                              unit=fact.get("unit") if isinstance(fact.get("unit"), str) else table_unit,
                              unit_source="cell" if isinstance(fact.get("unit"), str) else ("table" if table_unit else None),
                              review_required=bool(chunk.get("review_required"))))
    return dict(cells=cells, chunks=chunk_rows, page_text={str(k): "\n".join(v) for k, v in page_text.items()})


def pymupdf_dump(pdf_path, *, tables: bool) -> dict:
    """B0: `page.get_text()` 평문. B1: 추가로 `page.find_tables()` 셀(첫 행=열 머리, 첫 열=행 머리)."""
    import pymupdf

    cells, page_text = [], {}
    with pymupdf.open(pdf_path) as document:
        for index, page in enumerate(document, 1):
            page_text[str(index)] = page.get_text()
            if not tables:
                continue
            try:
                found = page.find_tables()
            except Exception:  # noqa: BLE001 - 표 탐지 실패는 그 쪽의 셀 0개로 기록한다
                continue
            for table in found.tables:
                rows = [[(cell or "").strip() for cell in row] for row in table.extract()]
                if len(rows) < 2:
                    continue
                header = rows[0]
                for row in rows[1:]:
                    for column in range(1, len(row)):
                        if row[column]:
                            cells.append(dict(page=index, value=row[column], row=[row[0]] if row[0] else [],
                                              col=[header[column]] if column < len(header) and header[column] else [],
                                              unit=None, unit_source=None, review_required=False))
    return dict(cells=cells, chunks=None, page_text=page_text)
