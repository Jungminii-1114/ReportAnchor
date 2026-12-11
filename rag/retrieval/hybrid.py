"""Fuse BM25 and dense rankings and report the retrieval path used."""

from functools import cached_property
import hashlib
import json

import httpx

from .bm25 import BM25Retriever
from .dense import DenseRetriever, EmbeddingError, OllamaEmbeddingClient, _chunk_identity
from .reranker import NoneReranker, Reranker, build_reranker


class HybridRetriever:
    def __init__(
        self, bm25: BM25Retriever, dense: DenseRetriever | None, *,
        reranker: Reranker | None = None, mode: str = "hybrid", rrf_k: int = 60,
        bm25_weight: float = 1.0, dense_weight: float = 1.0, rerank_top_n: int | None = None,
    ):
        if mode not in ("hybrid", "dense"):
            raise ValueError(f"지원하지 않는 검색 모드: {mode}")
        if type(rrf_k) is not int or rrf_k < 0:
            raise ValueError("rrf_k는 0 이상의 정수여야 합니다.")
        if rerank_top_n is not None and (type(rerank_top_n) is not int or rerank_top_n < 1):
            raise ValueError("rerank_top_n은 1 이상의 정수여야 합니다.")
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker if reranker is not None else NoneReranker()
        self.mode = mode
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.rerank_top_n = rerank_top_n
        self.chunks = bm25.chunks
        self.indexed_scope = bm25.indexed_scope
        self.tokenizer_version = bm25.tokenizer_version

    def _bm25_hits(self, question, allowed):
        if not self.chunks or (allowed is not None and not allowed):
            return {}
        hits = {}
        for hit in self.bm25.search(question, top_k=len(self.chunks)):
            if allowed is None or _chunk_identity(hit["chunk"]) in allowed:
                hit["rank"] = len(hits) + 1
                hit["score_metadata"] = {"bm25_rank": hit["rank"], "bm25_score": hit["score"]}
                hits[hit["chunk_id"]] = hit
        return hits

    def _fuse(self, bm25_hits, dense_hits):
        candidates = []
        # In an RRF tie, keep the order of first appearance in the two rankings.
        for chunk_id in dict.fromkeys((*bm25_hits, *dense_hits)):
            bm25_hit = bm25_hits.get(chunk_id)
            dense_hit = dense_hits.get(chunk_id)
            metadata = {}
            score = 0.0
            if bm25_hit is not None:
                metadata.update(bm25_hit["score_metadata"])
                score += self.bm25_weight / (self.rrf_k + bm25_hit["rank"])
            if dense_hit is not None:
                metadata.update(dense_hit["score_metadata"])
                score += self.dense_weight / (self.rrf_k + dense_hit["rank"])
            hit = dict(bm25_hit or dense_hit)
            hit["score"] = score
            hit["score_metadata"] = dict(metadata, rrf_score=score)
            candidates.append(hit)
        candidates.sort(key=lambda hit: -hit["score"])
        return candidates

    def search_with_diagnostics(self, question, top_k=5, *, allowed=None) -> tuple[list[dict], dict]:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k는 1 이상의 정수여야 합니다.")
        rerank_top_n = self.rerank_top_n if self.rerank_top_n is not None else max(top_k * 4, 20)
        bm25_hits = self._bm25_hits(question, allowed)
        mode = self.mode
        fallback_reason = None
        dense_refs = {}
        try:
            if self.dense is None:
                raise EmbeddingError("밀집 검색기가 설정되지 않았습니다.")
            dense_results, dense_diagnostics = self.dense.search_with_diagnostics(
                question, top_k=max(1, len(self.dense.chunks)), allowed=allowed,
            )
            dense_hits = {hit["chunk_id"]: hit for hit in dense_results}
            dense_refs = dense_diagnostics["index_refs"]
        except (EmbeddingError, OSError, httpx.HTTPError, ValueError) as error:
            mode = "bm25"
            detail = " ".join(str(error).split())[:160]
            fallback_reason = f"{type(error).__name__}: {detail}" if detail else type(error).__name__
            if self.dense is not None:
                dense_refs = self.dense.index_refs()

        if mode == "bm25":
            candidates = list(bm25_hits.values())
        elif mode == "dense":
            candidates = list(dense_hits.values())
            for hit in candidates:
                bm25_hit = bm25_hits.get(hit["chunk_id"])
                if bm25_hit is not None:
                    hit["score_metadata"].update(bm25_hit["score_metadata"])
                    hit["matched_tokens"] = bm25_hit["matched_tokens"]
        else:
            candidates = self._fuse(bm25_hits, dense_hits)

        shortlist = candidates[:rerank_top_n]
        for rank, hit in enumerate(shortlist, start=1):
            hit["rank"] = rank
            hit["score_metadata"]["retrieval_mode"] = mode
        hits = self.reranker.rerank(question, shortlist, top_k)
        diagnostics = {
            "retrieval_mode": mode,
            "reranker_mode": hits[0]["score_metadata"]["reranker_mode"] if hits else self.reranker.mode,
            "dense_fallback": fallback_reason is not None,
            "dense_fallback_reason": fallback_reason,
            "rerank_top_n": rerank_top_n,
            "index_refs": self._index_refs(dense_refs),
        }
        return hits, diagnostics

    def search(self, question, top_k=5, *, allowed=None) -> list[dict]:
        return self.search_with_diagnostics(question, top_k, allowed=allowed)[0]

    @cached_property
    def _bm25_ref(self):
        index = self.bm25.index
        snapshot = dict(chunks=self.chunks, tokenizer=self.tokenizer_version,
                        k1=getattr(index, "k1", None), b=getattr(index, "b", None),
                        epsilon=getattr(index, "epsilon", None))
        if self.indexed_scope is not None:
            snapshot["indexed_scope"] = sorted(self.indexed_scope)
        digest = hashlib.sha256(json.dumps(snapshot, ensure_ascii=False, sort_keys=True,
                                           allow_nan=False).encode()).hexdigest()
        return f"bm25-runtime-sha256:{digest}"

    def index_refs(self) -> dict[str, str]:
        dense_refs = self.dense.index_refs() if self.dense is not None else {}
        return self._index_refs(dense_refs)

    def _index_refs(self, dense_refs: dict[str, str]) -> dict[str, str]:
        model = getattr(self.reranker, "model", None)
        reranker_ref = f"{self.reranker.mode}-v1"
        if model:
            reranker_ref = f"{reranker_ref}:{model}"
        return {"bm25": self._bm25_ref, **dense_refs, "reranker": reranker_ref}


def build_retriever(
    chunks, *, mode: str = "bm25", embedder=None, cache=None, reranker=None, indexed_scope=None, rrf_k=60,
) -> BM25Retriever | HybridRetriever:
    if mode not in ("bm25", "dense", "hybrid"):
        raise ValueError(f"지원하지 않는 검색 모드: {mode}")
    bm25 = BM25Retriever(chunks, indexed_scope=indexed_scope)
    if mode == "bm25":
        return bm25
    if embedder is None:
        embedder = OllamaEmbeddingClient()
    dense = DenseRetriever(chunks, embedder, cache=cache, indexed_scope=indexed_scope)
    if reranker is None:
        reranker = build_reranker()
    return HybridRetriever(bm25, dense, reranker=reranker, mode=mode, rrf_k=rrf_k)
