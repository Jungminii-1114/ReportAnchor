"""
N-01, "retrieve_evidence" is a tool for searching relevant chunks of data.(json)

여기서는 검색 결과를 공통 형식으로 연결한다.

RetrievalRequest
   ↓ 요청·문서 범위·버전 확인
retriever.search()
   ↓ 검색 결과를 계약 객체로 변환
RetrievalCandidates
   ↓ 실행 기록과 함께 포장
NodeResult[RetrievalCandidates]

"""

from __future__ import annotations

import json
import hashlib
from dataclasses import asdict
import argparse
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from rag.contracts import (
    DocumentRef, NodeResult, RetrievalCandidate, RetrievalCandidates,
    RetrievalRequest, StepDiagnostic,
)
from rag.retrieval.bm25 import BM25Retriever, load_chunks

if TYPE_CHECKING:
    from rag.retrieval.dense import DenseRetriever
    from rag.retrieval.hybrid import HybridRetriever


def retrieve_evidence(
    request: RetrievalRequest,
    retriever: BM25Retriever | DenseRetriever | HybridRetriever,
    *,
    index_ref: str | None = None,
    top_k: int = 5,
    index_cache: dict | None = None,
) -> NodeResult[RetrievalCandidates]:
    def failed(step, code, reason):
        return NodeResult('error', None, {
            step: StepDiagnostic('failed', code, reason, False),
        }, None)

    if not isinstance(request, RetrievalRequest):
        return failed('validate_retrieval_input', 'INVALID_REQUEST', '검색 요청의 형식이 올바르지 않습니다.')
    if not isinstance(request.search_text, str) or not request.search_text.strip():
        return failed('validate_retrieval_input', 'INVALID_SEARCH_TEXT', '검색 문구는 비어 있지 않아야 합니다.')
    if (not isinstance(request.request_ref, str) or not request.request_ref.strip()
            or not isinstance(request.retrieval_profile, str) or not request.retrieval_profile.strip()
            or type(top_k) is not int or top_k < 1
            or not isinstance(request.document_scope, list)):
        return failed('validate_retrieval_input', 'INVALID_REQUEST', '요청 ID·범위·프로필·Top-k를 확인하세요.')
    try:
        for ref in request.document_scope:
            if not isinstance(ref, DocumentRef):
                raise ValueError('잘못된 문서 범위입니다.')
            ref.__post_init__()
        known_pairs = {chunk_identity(chunk) for chunk in retriever.chunks}
        allowed_pairs = {(ref.document_id, ref.document_version) for ref in request.document_scope}
        indexed_scope = getattr(retriever, "indexed_scope", None)
        if indexed_scope is not None:
            if not known_pairs <= indexed_scope:
                raise ValueError('검색 청크가 색인에 등록된 범위를 벗어났습니다.')
            known_pairs = indexed_scope
        if not allowed_pairs <= known_pairs:
            raise ValueError('요청한 문서·버전을 현재 색인에서 확인할 수 없습니다.')
        if index_ref is not None and (not isinstance(index_ref, str) or not index_ref.strip()):
            raise ValueError('잘못된 색인 참조입니다.')
        retriever_index_refs = getattr(retriever, 'index_refs', None)
        is_bm25 = retriever_index_refs is None
        if is_bm25 and index_ref is None and index_cache is not None:
            cache_key = (id(retriever), id(retriever.chunks), frozenset(known_pairs))
            index_ref = index_cache.get(cache_key)
        if is_bm25 and index_ref is None:
            snapshot = dict(chunks=retriever.chunks, tokenizer=retriever.tokenizer_version,
                            k1=getattr(retriever.index, "k1", None), b=getattr(retriever.index, "b", None),
                            epsilon=getattr(retriever.index, "epsilon", None))
            if indexed_scope is not None:
                snapshot["indexed_scope"] = sorted(indexed_scope)
            digest = hashlib.sha256(json.dumps(snapshot, ensure_ascii=False, sort_keys=True,
                                               allow_nan=False).encode()).hexdigest()
            index_ref = 'bm25-runtime-sha256:' + digest
            if index_cache is not None:
                index_cache[cache_key] = index_ref
        if is_bm25:
            index_refs = _checked_index_refs({'bm25': index_ref})
    except (ValueError, TypeError, KeyError, AttributeError):
        return failed('validate_retrieval_input', 'INVALID_INDEX_OR_SCOPE', '문서 범위와 색인 내용을 확인하세요.')

    search_step = 'bm25_search'
    diagnostics = {'validate_retrieval_input': StepDiagnostic('success')}
    try:
        if is_bm25:
            hits = search_for_request(request, retriever, top_k)
        else:
            search_diagnostics = {}
            search_with_diagnostics = getattr(retriever, 'search_with_diagnostics', None)
            mode = getattr(retriever, 'mode', 'hybrid' if search_with_diagnostics else 'dense')
            search_step = 'dense_search' if mode == 'dense' else 'hybrid_search'
            if search_with_diagnostics is None:
                hits = retriever.search(request.search_text, top_k, allowed=allowed_pairs)
            else:
                hits, search_diagnostics = search_with_diagnostics(request.search_text, top_k, allowed=allowed_pairs)
                if search_diagnostics.get('retrieval_mode') == 'dense':
                    search_step = 'dense_search'
                if search_diagnostics.get('dense_fallback'):
                    diagnostics['dense_embedding'] = StepDiagnostic(
                        'skipped', 'DENSE_FALLBACK', search_diagnostics.get('dense_fallback_reason'), True)
            refs = search_diagnostics['index_refs'] if 'index_refs' in search_diagnostics else retriever_index_refs()
            index_refs = _checked_index_refs(refs)
        candidates = []
        for rank, hit in enumerate(hits, 1):
            document_id, version = chunk_identity(hit['chunk'])
            if (document_id, version) not in allowed_pairs:
                raise ValueError('검색 결과가 요청한 문서 범위를 벗어났습니다.')
            if is_bm25:
                score_metadata = {'bm25_rank': hit['rank'], 'bm25_score': hit['score']}
            else:
                score_metadata = {
                    key: value for key, value in hit['score_metadata'].items()
                    if isinstance(key, str) and (value is None or isinstance(value, (str, int, float, bool)))
                    and (not isinstance(value, float) or isfinite(value))
                }
            candidates.append(RetrievalCandidate(hit['chunk_id'], document_id, version, rank, score_metadata))
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        reason = 'BM25 검색 결과를 구성하지 못했습니다.' if is_bm25 else '검색 결과를 구성하지 못했습니다.'
        return failed(search_step, search_step.upper() + '_FAILED', reason)
    except RuntimeError:
        if is_bm25:
            raise
        return failed(search_step, search_step.upper() + '_FAILED', '검색 결과를 구성하지 못했습니다.')
    diagnostics[search_step] = StepDiagnostic('success', count=len(candidates))
    return NodeResult('success', RetrievalCandidates(
        request.request_ref, candidates, index_refs, request.retrieval_profile),
        diagnostics, None if candidates else 'no_candidates')


def _checked_index_refs(index_refs):
    if not isinstance(index_refs, dict) or not index_refs or any(
        not isinstance(key, str) or not key.strip() or not isinstance(ref, str) or not ref.strip()
        for key, ref in index_refs.items()
    ):
        raise ValueError('잘못된 색인 참조입니다.')
    return dict(index_refs)


def chunk_identity(chunk):
    """Accept the current demo names at the input boundary, not in the contract."""
    document_id = chunk.get('document_id', chunk.get('doc_id'))
    version = chunk.get('document_version', chunk.get('version_sha256'))
    if (not isinstance(document_id, str) or not document_id.strip()
            or not isinstance(version, str) or not version.strip()):
        raise ValueError('문서 ID·버전이 없는 청크입니다.')
    if (chunk.get('doc_id', document_id) != document_id
            or chunk.get('version_sha256', version) != version):
        raise ValueError('공통 필드와 데모 필드의 문서·버전이 다릅니다.')
    return document_id, version


def search_for_request(request, retriever, top_k):
    allowed = {(d.document_id, d.document_version) for d in request.document_scope}
    if not allowed or not retriever.chunks:
        return []
    # Development baseline: rank the whole valid index, filter, then apply top_k.
    # Filtering only an already-truncated global top_k would miss allowed hits.
    hits = retriever.search(request.search_text, top_k=len(retriever.chunks))
    return [hit for hit in hits if chunk_identity(hit['chunk']) in allowed][:top_k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunks", type=Path, required=True)

    args = parser.parse_args()

    path = args.chunks.expanduser().resolve()
    chunks=load_chunks(path)
    retriever = BM25Retriever(chunks)

    document_scope=[]

    for chunk in chunks:
        document = DocumentRef(
            document_id = chunk["doc_id"],
            document_version=chunk["version_sha256"],
        )

        if document not in document_scope:
            document_scope.append(document)

    request = RetrievalRequest(
        request_ref="cli_demo",
        search_text=args.query,
        document_scope=document_scope,
        retrieval_profile="bm25-only-development-v1",
    )

    result = retrieve_evidence(
        request=request,
        retriever=retriever,
        top_k=args.top_k,
    )
    print(
        json.dumps(
            asdict(result),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
