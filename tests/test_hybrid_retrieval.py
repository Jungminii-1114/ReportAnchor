from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event
import unittest
from unittest.mock import Mock

import httpx

from rag.contracts import DocumentRef, RetrievalRequest
from rag.nodes.retrieve_evidence import retrieve_evidence
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.dense import DenseRetriever, EmbeddingError, LocalOnlyError, OllamaEmbeddingClient
from rag.retrieval.hybrid import HybridRetriever, build_retriever
from rag.retrieval.reranker import LexicalReranker, NoneReranker, OllamaReranker

from test_dense_retrieval import FakeEmbedder, chunk, local_model_metadata


class HybridRetrieverTests(unittest.TestCase):
    def test_weighted_rrf_uses_both_scoped_ranks(self):
        chunks = [chunk("a", "grid"), chunk("b", "grid grid"),
                  chunk("c", "circuit"), chunk("d", "dog")]
        bm25 = BM25Retriever(chunks)
        embedder = FakeEmbedder(vectors={
            "grid": [2, 0], "grid grid": [1, 1], "circuit": [2, 0], "dog": [0, 1],
        })
        dense = DenseRetriever(chunks, embedder)
        hybrid = HybridRetriever(bm25, dense, rrf_k=10, bm25_weight=2.0, dense_weight=0.5)
        hits, diagnostics = hybrid.search_with_diagnostics("grid", 4)
        expected = {hit["chunk_id"]: 0.5 / (10 + hit["rank"]) for hit in dense.search("grid", 4)}
        for hit in bm25.search("grid"):
            expected[hit["chunk_id"]] += 2.0 / (10 + hit["rank"])
        self.assertEqual([hit["chunk_id"] for hit in hits], sorted(expected, key=expected.get, reverse=True))
        for rank, hit in enumerate(hits, start=1):
            self.assertEqual(hit["rank"], rank)
            self.assertAlmostEqual(hit["score"], expected[hit["chunk_id"]])
            metadata = hit["score_metadata"]
            self.assertAlmostEqual(metadata["rrf_score"], expected[hit["chunk_id"]])
            self.assertEqual(metadata["retrieval_mode"], "hybrid")
            self.assertEqual(metadata["rerank_rank"], rank)
        by_id = {hit["chunk_id"]: hit["score_metadata"] for hit in hits}
        self.assertEqual(by_id["a"]["dense_rank"], 1)
        self.assertNotIn("bm25_rank", by_id["c"])
        self.assertEqual(diagnostics, {
            "retrieval_mode": "hybrid", "reranker_mode": "none", "dense_fallback": False,
            "dense_fallback_reason": None, "rerank_top_n": 20,
            "index_refs": hybrid.index_refs(),
        })

    def test_equal_rrf_scores_keep_bm25_first_appearance_order(self):
        chunks = [chunk("a", "grid"), chunk("b", "grid grid"), chunk("c", "other"), chunk("d", "extra")]
        bm25 = BM25Retriever(chunks)
        first, second = bm25.search("grid")
        dense = Mock(spec=DenseRetriever)
        dense.chunks = chunks
        dense_results = [
            dict(second, rank=1, score=1.0, score_metadata={"dense_rank": 1, "dense_score": 1.0}),
            dict(first, rank=2, score=0.5, score_metadata={"dense_rank": 2, "dense_score": 0.5}),
        ]
        dense.search_with_diagnostics.return_value = dense_results, {"index_refs": {"dense": "dense:fake"}}
        hits = HybridRetriever(bm25, dense).search("grid", 2)
        self.assertEqual([hit["chunk_id"] for hit in hits], [first["chunk_id"], second["chunk_id"]])
        self.assertEqual(hits[0]["score"], hits[1]["score"])

    def test_paraphrase_missed_by_bm25_is_retrieved_by_dense_and_hybrid(self):
        query = "자금 조달"
        chunks = [chunk("target", "재원 확보"), chunk("other", "전력 공급")]
        embedder = FakeEmbedder(vectors={query: [1, 0], "재원 확보": [1, 0], "전력 공급": [0, 1]})
        bm25 = BM25Retriever(chunks)
        self.assertEqual(bm25.search(query), [])
        dense = DenseRetriever(chunks, embedder)
        self.assertEqual(dense.search(query, 1)[0]["chunk_id"], "target")
        hit = HybridRetriever(bm25, dense, reranker=LexicalReranker()).search(query, 1)[0]
        self.assertEqual(hit["chunk_id"], "target")
        self.assertEqual(hit["score_metadata"]["reranker_mode"], "lexical")

    def test_dense_mode_ranks_by_cosine_with_bm25_metadata_when_available(self):
        chunks = [chunk("bm25-first", "grid"), chunk("dense-first", "circuit")]
        embedder = FakeEmbedder(vectors={"grid": [1, 0], "circuit": [0, 1], "query grid": [0, 1]})
        retriever = build_retriever(chunks, mode="dense", embedder=embedder, reranker=NoneReranker())
        hits, diagnostics = retriever.search_with_diagnostics("query grid", 2)
        self.assertEqual([hit["chunk_id"] for hit in hits], ["dense-first", "bm25-first"])
        self.assertEqual([hit["score"] for hit in hits], [1.0, 0.0])
        self.assertEqual(hits[1]["score_metadata"]["bm25_rank"], 1)
        self.assertNotIn("rrf_score", hits[0]["score_metadata"])
        self.assertEqual(diagnostics["retrieval_mode"], "dense")
        self.assertFalse(diagnostics["dense_fallback"])

    def test_reranker_receives_default_or_custom_shortlist(self):
        chunks = [chunk(str(i), f"grid {i}") for i in range(35)]
        bm25 = BM25Retriever(chunks)
        dense = DenseRetriever(chunks, FakeEmbedder())
        reranker = Mock(wraps=NoneReranker())
        for top_k, explicit, expected in ((2, None, 20), (7, None, 28), (2, 4, 4)):
            with self.subTest(top_k=top_k, explicit=explicit):
                hybrid = HybridRetriever(bm25, dense, reranker=reranker, rerank_top_n=explicit)
                hits, diagnostics = hybrid.search_with_diagnostics("grid", top_k)
                self.assertEqual(len(hits), top_k)
                self.assertEqual(diagnostics["rerank_top_n"], expected)
                self.assertEqual(len(reranker.rerank.call_args.args[1]), expected)
                self.assertEqual(reranker.rerank.call_args.args[2], top_k)

    def test_dense_failures_fall_back_to_bm25_and_keep_reranking(self):
        chunks = [chunk("a", "grid circuit"), chunk("b", "circuit")]
        bm25 = BM25Retriever(chunks)
        for failure in (EmbeddingError("model missing"), LocalOnlyError("endpoint rejected"),
                        OSError("cache failure"), httpx.ConnectError("connection refused"), ValueError("bad model")):
            with self.subTest(failure=failure):
                embedder = FakeEmbedder()
                embedder.embed = Mock(side_effect=failure)
                retriever = HybridRetriever(bm25, DenseRetriever(chunks, embedder),
                                            mode="dense", reranker=LexicalReranker())
                hits, diagnostics = retriever.search_with_diagnostics("grid")
                self.assertEqual([hit["chunk_id"] for hit in hits], ["a"])
                self.assertTrue(diagnostics["dense_fallback"])
                self.assertIn(str(failure), diagnostics["dense_fallback_reason"])
                self.assertEqual(diagnostics["retrieval_mode"], "bm25")
                self.assertEqual(diagnostics["reranker_mode"], "lexical")
                self.assertEqual(hits[0]["score_metadata"]["retrieval_mode"], "bm25")
                self.assertEqual(hits[0]["score_metadata"]["bm25_rank"], 1)
                self.assertNotIn("dense_rank", hits[0]["score_metadata"])

    def test_allowed_filters_both_rankings_before_truncation(self):
        chunks = [chunk("excluded", "grid", document_id="other-doc"), chunk("included", "grid grid")]
        scope = frozenset({("doc-a", "v1"), ("other-doc", "v1")})
        embedder = FakeEmbedder(vectors={"grid": [1, 0], "grid grid": [0, 1]})
        retriever = build_retriever(chunks, mode="hybrid", embedder=embedder,
                                    indexed_scope=scope, reranker=NoneReranker())
        hits = retriever.search("grid", 1, allowed={("doc-a", "v1")})
        self.assertEqual([hit["chunk_id"] for hit in hits], ["included"])
        self.assertEqual(hits[0]["score_metadata"]["bm25_rank"], 1)
        self.assertEqual(hits[0]["score_metadata"]["dense_rank"], 1)
        self.assertIs(retriever.chunks, retriever.bm25.chunks)
        self.assertEqual(retriever.indexed_scope, scope)
        self.assertEqual(retriever.tokenizer_version, retriever.bm25.tokenizer_version)
        self.assertEqual(retriever.search("grid", 1, allowed=set()), [])

    def test_cloud_aliases_fall_back_to_bm25_and_lexical_without_sending_text(self):
        chunks = [chunk("a", "grid circuit"), chunk("b", "circuit")]
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(200, json={"remote_host": "https://ollama.com"})

        transport = httpx.MockTransport(respond)
        hybrid = build_retriever(
            chunks, mode="hybrid", embedder=OllamaEmbeddingClient(model="alias", transport=transport),
            reranker=OllamaReranker("alias", transport=transport),
        )
        hits, diagnostics = hybrid.search_with_diagnostics("grid")
        self.assertEqual([hit["chunk_id"] for hit in hits], ["a"])
        self.assertTrue(diagnostics["dense_fallback"])
        self.assertEqual(diagnostics["retrieval_mode"], "bm25")
        self.assertEqual(diagnostics["reranker_mode"], "lexical")
        self.assertEqual([request.url.path for request in requests], ["/api/show", "/api/show"])

    def test_temporary_show_failure_falls_back_for_one_search(self):
        chunks = [chunk("a", "grid circuit")]
        requests = []

        def respond(request):
            requests.append(request.url.path)
            if request.url.path == "/api/show":
                if requests.count("/api/show") <= 2:
                    raise httpx.ConnectError("daemon restarting", request=request)
                return httpx.Response(200, json={})
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "alias:latest", "digest": "a" * 64}]})
            if request.url.path == "/api/embed":
                return httpx.Response(200, json={"embeddings": [[1, 0]]})
            return httpx.Response(200, json={"message": {"content": '{"scores":[{"id":0,"score":5}]}'}})

        transport = httpx.MockTransport(respond)
        hybrid = build_retriever(
            chunks, mode="hybrid", embedder=OllamaEmbeddingClient(model="alias", transport=transport),
            reranker=OllamaReranker("alias", transport=transport),
        )
        _, first = hybrid.search_with_diagnostics("grid")
        self.assertTrue(first["dense_fallback"])
        self.assertEqual(first["reranker_mode"], "lexical")
        self.assertEqual(requests, ["/api/show", "/api/show"])
        _, second = hybrid.search_with_diagnostics("grid")
        self.assertFalse(second["dense_fallback"])
        self.assertEqual(second["reranker_mode"], "ollama")

    def test_index_refs_and_actual_reranker_mode_after_fallback(self):
        chunks = [chunk("a", "grid")]
        transport = httpx.MockTransport(lambda request: (
            httpx.Response(200, text="invalid") if request.url.path == "/api/chat"
            else local_model_metadata(request.url.path)
        ))
        reranker = OllamaReranker("local", transport=transport)
        hybrid = build_retriever(chunks, mode="hybrid", embedder=FakeEmbedder(), reranker=reranker)
        refs = hybrid.index_refs()
        self.assertEqual(set(refs), {"bm25", "dense", "reranker"})
        self.assertEqual(refs["dense"], hybrid.dense.index_refs()["dense"])
        self.assertRegex(refs["bm25"], r"^bm25-runtime-sha256:[0-9a-f]{64}$")
        self.assertIn("ollama", refs["reranker"])
        hits, diagnostics = hybrid.search_with_diagnostics("grid")
        self.assertEqual(hits[0]["score_metadata"]["reranker_mode"], "lexical")
        self.assertEqual(diagnostics["reranker_mode"], "lexical")
        self.assertEqual(diagnostics["index_refs"], refs)

    def test_concurrent_searches_report_the_dense_index_each_scored(self):
        digest = "a" * 64

        def respond(request):
            if request.url.path == "/api/show":
                return httpx.Response(200, json={"details": {"family": "bert"}})
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "alias", "digest": digest}]})
            texts = json.loads(request.content)["input"]
            first, second = ([1, 0], [0, 1]) if digest.startswith("a") else ([0, 1], [1, 0])
            vectors = {"apple": first, "banana": second, "first query": [1, 0], "second query": [1, 0]}
            return httpx.Response(200, json={"embeddings": [vectors[text] for text in texts]})

        first_scored = Event()
        finish_first = Event()
        reranker = NoneReranker()
        rank = reranker.rerank

        def pause_first(query, candidates, top_k):
            if query == "first query":
                first_scored.set()
                self.assertTrue(finish_first.wait(timeout=5))
            return rank(query, candidates, top_k)

        reranker.rerank = pause_first
        retriever = build_retriever(
            [chunk("a", "apple"), chunk("b", "banana")], mode="dense", reranker=reranker,
            embedder=OllamaEmbeddingClient(model="alias", transport=httpx.MockTransport(respond)),
        )
        scope = [DocumentRef("doc-a", "v1")]
        first_request = RetrievalRequest("first", "first query", scope, "dense")
        second_request = RetrievalRequest("second", "second query", scope, "dense")
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(retrieve_evidence, first_request, retriever, top_k=1)
            try:
                self.assertTrue(first_scored.wait(timeout=5))
                first_refs = retriever.index_refs()
                digest = "b" * 64
                second_result = retrieve_evidence(second_request, retriever, top_k=1)
                second_refs = retriever.index_refs()
            finally:
                finish_first.set()
            first_result = first.result(timeout=5)

        self.assertNotEqual(first_refs["dense"], second_refs["dense"])
        self.assertEqual(first_result.data.candidates[0].chunk_id, "a")
        self.assertEqual(second_result.data.candidates[0].chunk_id, "b")
        self.assertEqual(first_result.data.index_refs, first_refs)
        self.assertEqual(second_result.data.index_refs, second_refs)

    def test_bm25_factory_preserves_plain_retriever(self):
        chunks = [chunk("a", "grid")]
        retriever = build_retriever(chunks, mode="bm25", embedder=object(), reranker=object())
        self.assertIs(type(retriever), BM25Retriever)
        self.assertEqual(retriever.search("grid"), BM25Retriever(chunks).search("grid"))
