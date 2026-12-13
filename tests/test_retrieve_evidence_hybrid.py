from dataclasses import asdict
import hashlib
import json
import unittest
from unittest.mock import patch

from rag.contracts import DocumentRef, RetrievalRequest, StepDiagnostic
from rag.nodes.retrieve_evidence import retrieve_evidence
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.hybrid import build_retriever
from rag.retrieval.reranker import NoneReranker
from rag.web.conversation import summarize_searches

from test_dense_retrieval import FakeEmbedder


class FakeDenseRetriever:
    def __init__(self, chunks, *, indexed_scope=None, metadata=None):
        self.chunks = chunks
        self.indexed_scope = indexed_scope
        self.calls = []
        self.metadata = metadata if metadata is not None else {
            "dense_rank": 1, "dense_score": 0.8, "retrieval_mode": "dense",
        }

    def search(self, question, top_k=5, *, allowed=None):
        self.calls.append((question, top_k, allowed))
        return self._hits(top_k, allowed)

    def _hits(self, top_k, allowed):
        chunks = [chunk for chunk in self.chunks if allowed is None
                  or (chunk["doc_id"], chunk["version_sha256"]) in allowed]
        return [dict(chunk_id=chunk["chunk_id"], rank=rank, score=0.8, matched_tokens=[],
                     chunk=chunk, score_metadata=self.metadata)
                for rank, chunk in enumerate(chunks[:top_k], 1)]

    def index_refs(self):
        return {"dense": "dense:fake:sha256:digest"}


class FakeHybridRetriever(FakeDenseRetriever):
    def __init__(self, chunks, *, indexed_scope=None, metadata=None, mode="hybrid", fallback_reason=None):
        super().__init__(chunks, indexed_scope=indexed_scope, metadata=metadata)
        self.mode = mode
        self.fallback_reason = fallback_reason
        self.diagnostic_calls = []
        if metadata is None:
            self.metadata = dict(bm25_rank=1, bm25_score=0.1, rerank_score=0.8, reranker_mode="lexical",
                                 retrieval_mode="bm25" if fallback_reason else mode)

    def search_with_diagnostics(self, question, top_k=5, *, allowed=None):
        self.diagnostic_calls.append((question, top_k, allowed))
        return self._hits(top_k, allowed), dict(retrieval_mode=self.metadata["retrieval_mode"],
            reranker_mode="lexical", dense_fallback=self.fallback_reason is not None,
            dense_fallback_reason=self.fallback_reason, rerank_top_n=20)

    def index_refs(self):
        return {"bm25": "bm25:fake", **super().index_refs(), "reranker": "lexical-v1"}


class RetrieveEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [dict(chunk_id=name, doc_id=name, version_sha256="v1", pdf_pages=[1],
                            search_text="사업 예산") for name in ("outside", "inside")]
        self.allowed = {("inside", "v1")}
        self.request = RetrievalRequest("request", "예산", [DocumentRef("inside", "v1")], "hybrid-rrf-v1")

    def test_plain_bm25_matches_legacy_output(self):
        scope = frozenset({("outside", "v1"), ("inside", "v1")})
        retriever = BM25Retriever(self.chunks, indexed_scope=scope)
        self.request.retrieval_profile = "bm25-baseline-v1"
        snapshot = dict(chunks=retriever.chunks, tokenizer=retriever.tokenizer_version,
                        k1=retriever.index.k1, b=retriever.index.b, epsilon=retriever.index.epsilon,
                        indexed_scope=sorted(scope))
        digest = hashlib.sha256(json.dumps(snapshot, ensure_ascii=False, sort_keys=True,
                                           allow_nan=False).encode()).hexdigest()
        _, hit = retriever.search("예산", top_k=len(retriever.chunks))
        expected = dict(status="success", outcome=None, data=dict(request_ref="request",
            strategy_version="bm25-baseline-v1", index_refs={"bm25": "bm25-runtime-sha256:" + digest},
            candidates=[dict(chunk_id="inside", document_id="inside", document_version="v1", rank=1,
                             score_metadata=dict(bm25_rank=2, bm25_score=hit["score"]))]),
            diagnostics=dict(validate_retrieval_input=asdict(StepDiagnostic("success")),
                             bm25_search=asdict(StepDiagnostic("success", count=1))))
        result = retrieve_evidence(self.request, retriever, top_k=1)
        self.assertEqual(asdict(result), expected)
        report = summarize_searches([(None, result)], {"inside": self.chunks[1]}, {("inside", "v1"): ("key", "문서")})
        self.assertEqual(report, dict(search_status="success", candidates=[
            dict(chunk_id="inside", document_key="key", title="문서", pages=[1], rank=1, score=hit["score"])]))
        explicit = retrieve_evidence(self.request, retriever, index_ref="bm25:explicit", top_k=1)
        self.assertEqual(explicit.data.index_refs, {"bm25": "bm25:explicit"})

    def test_dense_and_hybrid_retrieve_document_with_no_bm25_tokens(self):
        selected = dict(self.chunks[1], search_text="...")
        chunks = [self.chunks[0], selected]
        embedder = FakeEmbedder(vectors={"예산": [1, 0], "사업 예산": [0, 1], "...": [1, 0]})
        scope_without_selected = frozenset({("outside", "v1")})
        for corpus, indexed_scope in ((chunks, None), (chunks, scope_without_selected),
                                      ([selected], frozenset()), ([selected], None)):
            for mode in ("dense", "hybrid"):
                with self.subTest(mode=mode, indexed_scope=indexed_scope):
                    retriever = build_retriever(corpus, mode=mode, indexed_scope=indexed_scope,
                                                embedder=embedder, reranker=NoneReranker())
                    self.assertEqual(retriever.bm25.skipped_chunk_ids, ["inside"])
                    result = retrieve_evidence(self.request, retriever, top_k=1)
                    self.assertEqual(result.status, "success", result.diagnostics)
                    self.assertEqual([hit.chunk_id for hit in result.data.candidates], ["inside"])
                    self.assertEqual(result.data.candidates[0].score_metadata["dense_rank"], 1)
                    self.assertEqual(result.diagnostics[f"{mode}_search"].count, 1)

        for indexed_scope in (None, scope_without_selected):
            with self.subTest(mode="bm25", indexed_scope=indexed_scope):
                retriever = build_retriever(chunks, mode="bm25", indexed_scope=indexed_scope)
                result = retrieve_evidence(self.request, retriever, top_k=1)
                self.assertEqual(result.status, "error")
                self.assertEqual(result.diagnostics["validate_retrieval_input"].error_code, "INVALID_INDEX_OR_SCOPE")

    def test_hybrid_passes_scope_once_and_keeps_scalar_metadata_and_index_refs(self):
        metadata = dict(bm25_rank=1, bm25_score=0.1, dense_rank=2, dense_score=0.7, rrf_score=0.03,
                        rerank_score=0.8, rerank_rank=1, retrieval_mode="hybrid", reranker_mode="lexical",
                        optional=None, matched=True)
        retriever = FakeHybridRetriever(self.chunks, metadata={**metadata, "details": {}, "tokens": [],
                                                             "invalid": float("nan"), 123: "invalid key"})
        result = retrieve_evidence(self.request, retriever, top_k=1)
        self.assertEqual(retriever.diagnostic_calls, [("예산", 1, self.allowed)])
        self.assertEqual(retriever.calls, [])
        self.assertEqual(result.data.index_refs, retriever.index_refs())
        self.assertEqual(result.data.candidates[0].score_metadata, metadata)
        self.assertEqual(result.data.candidates[0].chunk_id, "inside")
        self.assertEqual(result.diagnostics["hybrid_search"], StepDiagnostic("success", count=1))

    def test_dense_uses_scoped_search_without_diagnostics(self):
        retriever = FakeDenseRetriever(self.chunks)
        result = retrieve_evidence(self.request, retriever, top_k=1)
        self.assertEqual(retriever.calls, [("예산", 1, self.allowed)])
        self.assertEqual(result.data.index_refs, retriever.index_refs())
        self.assertEqual(result.data.candidates[0].score_metadata, retriever.metadata)
        self.assertEqual(result.diagnostics["dense_search"], StepDiagnostic("success", count=1))

    def test_dense_fallback_reports_reason_and_keeps_configured_search_step(self):
        for mode in ("hybrid", "dense"):
            with self.subTest(mode=mode):
                retriever = FakeHybridRetriever(self.chunks, mode=mode, fallback_reason="임베딩 연결 실패")
                result = retrieve_evidence(self.request, retriever)
                self.assertEqual(result.status, "success")
                self.assertEqual(result.data.candidates[0].score_metadata["retrieval_mode"], "bm25")
                self.assertEqual(result.diagnostics[f"{mode}_search"], StepDiagnostic("success", count=1))
                self.assertEqual(result.diagnostics["dense_embedding"],
                                 StepDiagnostic("skipped", "DENSE_FALLBACK", "임베딩 연결 실패", True))

    def test_index_refs_are_read_after_the_search_refreshes_the_dense_index(self):
        retriever = FakeHybridRetriever(self.chunks)
        search = retriever.search_with_diagnostics
        refs = {"bm25": "bm25:fake", "dense": "dense:fake:old"}
        retriever.index_refs = lambda: refs

        def search_and_refresh_index(*args, **kwargs):
            refs["dense"] = "dense:fake:new"
            return search(*args, **kwargs)

        retriever.search_with_diagnostics = search_and_refresh_index
        result = retrieve_evidence(self.request, retriever, top_k=1)

        self.assertEqual(result.data.index_refs["dense"], "dense:fake:new")

    def test_invalid_request_or_index_scope_prevents_search(self):
        for scope in (frozenset(self.allowed), frozenset({("outside", "v1"), ("inside", "v2")})):
            with self.subTest(scope=scope):
                retriever = FakeHybridRetriever(self.chunks, indexed_scope=scope)
                result = retrieve_evidence(self.request, retriever)
                self.assertEqual(result.status, "error")
                self.assertEqual(result.diagnostics["validate_retrieval_input"].error_code, "INVALID_INDEX_OR_SCOPE")
                self.assertEqual(retriever.diagnostic_calls, [])
        retriever = FakeHybridRetriever(self.chunks)
        self.request.document_scope = [DocumentRef("inside", "v2")]
        result = retrieve_evidence(self.request, retriever)
        self.assertEqual(result.diagnostics["validate_retrieval_input"].error_code, "INVALID_INDEX_OR_SCOPE")
        self.assertEqual(retriever.diagnostic_calls, [])

    def test_invalid_search_index_refs_fail_instead_of_using_current_refs(self):
        retriever = FakeHybridRetriever(self.chunks)
        search = retriever.search_with_diagnostics

        def search_with_invalid_refs(*args, **kwargs):
            hits, diagnostics = search(*args, **kwargs)
            return hits, dict(diagnostics, index_refs={"dense": ""})

        retriever.search_with_diagnostics = search_with_invalid_refs
        result = retrieve_evidence(self.request, retriever, top_k=1)

        self.assertEqual(result.status, "error")
        self.assertEqual(result.diagnostics["hybrid_search"].error_code, "HYBRID_SEARCH_FAILED")

    def test_summarize_searches_prefers_scores_in_order_and_keeps_modes(self):
        scores = dict(rerank_score=0.0, rrf_score=0.03, dense_score=0.7, bm25_score=0.1)
        for key, score in list(scores.items()):
            with self.subTest(key=key):
                metadata = dict(scores, retrieval_mode="hybrid", reranker_mode="lexical")
                result = retrieve_evidence(self.request, FakeHybridRetriever(self.chunks, metadata=metadata), top_k=1)
                report = summarize_searches([("기준 1", result)], {"inside": self.chunks[1]},
                                            {("inside", "v1"): ("key", "문서")})
                self.assertEqual(report, dict(search_status="success", candidates=[dict(chunk_id="inside",
                    document_key="key", title="문서", pages=[1], rank=1, score=score, group="기준 1",
                    retrieval_mode="hybrid", reranker_mode="lexical")]))
                del scores[key]


class CriteriaConditionFallbackTests(unittest.TestCase):
    def test_condition_search_fallback_is_kept_on_the_merged_result(self):
        from types import SimpleNamespace
        from rag.contracts import NodeResult, RetrievalCandidate, RetrievalCandidates, StepDiagnostic
        from rag.workflows import criteria_review

        def result(chunk_id, diagnostics):
            candidate = RetrievalCandidate(chunk_id, "doc", "v1", 1, {"rrf_score": 0.1})
            return NodeResult("success", RetrievalCandidates("req", [candidate], {"bm25": "ref"}, "v"),
                              diagnostics, None)

        fallback = StepDiagnostic("skipped", "DENSE_FALLBACK", "offline", True)
        primary = result("a", {"hybrid_search": StepDiagnostic("success")})
        owner = SimpleNamespace(retriever=object(), CONDITION_HITS=3)
        task = SimpleNamespace(request_ref="req", document_scope=[], retrieval_profile="hybrid-rrf-v1")
        for extra_id in ("b", "a"):  # with and without new candidates from the condition search
            with self.subTest(extra=extra_id), patch.object(
                    criteria_review, "retrieve_evidence",
                    return_value=result(extra_id, {"dense_embedding": fallback})):
                merged = criteria_review.CriteriaReviewWorkflow._add_condition_hits(
                    owner, primary, task, SimpleNamespace(conditions=[SimpleNamespace(text="조건")]))
                self.assertIs(merged.diagnostics["dense_embedding"], fallback)
                self.assertNotIn("dense_embedding", primary.diagnostics)
