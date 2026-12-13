from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.dense import DenseRetriever, EmbeddingCache
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.reranker import LexicalReranker
from rag.retrieval.vector_store import SqliteVecStore, VectorIdentity
from rag.storage.session_store import SessionStore


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


class HashEmbedder:
    """Deterministic embedder: the same text always gets the same unit vector."""

    def __init__(self, dim=8, model="hash", embed_config=(("max_chars", 1800), ("window_overlap", 200))):
        self.dim = dim
        self.model = model
        self.embed_config = embed_config
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(f"{self.model}:{text}".encode("utf-8")).digest()[:8], "little")
            rows.append(unit(np.random.default_rng(seed).normal(size=self.dim)))
        return np.stack(rows)


class FixedEmbedder(HashEmbedder):
    """Maps chosen texts to chosen vectors so tests control the ranking."""

    def __init__(self, vectors, dim=4, **kwargs):
        super().__init__(dim=dim, **kwargs)
        self.vectors = {text: unit(vector) for text, vector in vectors.items()}

    def embed(self, texts):
        self.calls.append(list(texts))
        return np.stack([self.vectors[text] for text in texts])


def chunk(chunk_id, doc_id, version, text, page=1):
    return dict(chunk_id=chunk_id, doc_id=doc_id, version_sha256=version, search_text=text, pdf_pages=[page])


def corpus(count, documents=4):
    words = ["예산", "사업", "전력", "평가", "기준", "연구", "개발", "지원", "계획", "성과"]
    rows = []
    for index in range(count):
        text = " ".join(words[(index * 7 + offset) % len(words)] for offset in range(index % 5 + 2)) + f" 항목{index}"
        rows.append(chunk(f"c{index:04d}", f"doc{index % documents}", "v1", text, page=index // 10 + 1))
    return rows


def store_counts(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM vector_rows").fetchone()[0]


class VectorStoreTestCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "vectors" / "vectors.db"
        self.store = SqliteVecStore(self.path)


class ExactParityTests(VectorStoreTestCase):
    def test_sqlite_vec_matches_exact_numpy_cosine_ranking(self):
        for dim in (8, 1024):
            with self.subTest(dim=dim):
                rows = corpus(240)
                embedder = HashEmbedder(dim=dim)
                memory = DenseRetriever(rows, embedder)
                stored = DenseRetriever(rows, embedder, store=SqliteVecStore(self.root / f"d{dim}.db"))
                allowed = {("doc0", "v1"), ("doc2", "v1"), ("doc3", "v1")}
                for question in ("예산 사업 계획", "전력 평가 기준", "연구 개발 성과 지원"):
                    for scope in (None, allowed):
                        expected = memory.search(question, 20, allowed=scope)
                        actual = stored.search(question, 20, allowed=scope)
                        self.assertEqual({hit["chunk_id"] for hit in actual}, {hit["chunk_id"] for hit in expected})
                        expected_scores = {hit["chunk_id"]: hit["score"] for hit in expected}
                        for hit in actual:
                            self.assertLessEqual(abs(hit["score"] - expected_scores[hit["chunk_id"]]), 1e-5)
                        scores = [hit["score"] for hit in actual]
                        self.assertEqual(scores, sorted(scores, reverse=True))
                        # Rank parity, ignoring order inside groups of equal scores.
                        for got, want in zip(actual, expected):
                            self.assertLessEqual(abs(got["score"] - want["score"]), 1e-5)

    def test_hybrid_top_five_and_reranker_input_match_exact_numpy(self):
        rows = corpus(300)
        embedder = HashEmbedder(dim=16)

        class Recording(LexicalReranker):
            def __init__(self):
                super().__init__()
                self.inputs = []

            def rerank(self, query, candidates, top_k):
                self.inputs.append([hit["chunk_id"] for hit in candidates])
                return super().rerank(query, candidates, top_k)

        results = []
        for store in (None, self.store):
            reranker = Recording()
            hybrid = HybridRetriever(BM25Retriever(rows), DenseRetriever(rows, embedder, store=store),
                                     reranker=reranker)
            hits = hybrid.search("예산 사업 계획 성과", 5)
            results.append(([hit["chunk_id"] for hit in hits], reranker.inputs))
        self.assertEqual(results[0], results[1])

    def test_scope_larger_than_knn_limit_uses_exact_numpy_scoring(self):
        rows = [chunk(f"c{index}", "big", "v1", f"문서 {index}") for index in range(4200)]
        embedder = HashEmbedder(dim=4)
        memory = DenseRetriever(rows, embedder)
        stored = DenseRetriever(rows, embedder, store=self.store)
        # Exclude rows from one retriever so the store must look past the 4096 KNN limit.
        subset = DenseRetriever(rows[:100], embedder, store=self.store)
        expected = memory.search("문서 7", 10)
        self.assertEqual([hit["chunk_id"] for hit in stored.search("문서 7", 10)],
                         [hit["chunk_id"] for hit in expected])
        sub_expected = DenseRetriever(rows[:100], embedder).search("문서 7", 10)
        self.assertEqual([hit["chunk_id"] for hit in subset.search("문서 7", 10)],
                         [hit["chunk_id"] for hit in sub_expected])


class StorageSizeTests(VectorStoreTestCase):
    def test_many_small_documents_do_not_reserve_large_blocks(self):
        identity = VectorIdentity("m", None, ())
        rng = np.random.default_rng(3)
        for doc in range(20):
            self.store.upsert(f"doc{doc}", "v1", identity,
                              [(f"c{index}", f"h{index}", unit(rng.normal(size=1024))) for index in range(5)])
        # The vec0 default block (1024 vectors) would reserve about 80 MiB for these 100 vectors.
        size = sum(path.stat().st_size for path in self.path.parent.iterdir())
        self.assertLess(size, 16 * 2**20)


class PreFilterTests(VectorStoreTestCase):
    def setUp(self):
        super().setUp()
        self.rows = [
            chunk("a1-1", "A", "v1", "에이 하나"), chunk("a1-2", "A", "v1", "에이 둘"),
            chunk("a2-1", "A", "v2", "에이 셋"), chunk("a2-2", "A", "v2", "에이 넷"),
            chunk("a2-3", "A", "v2", "에이 다섯"), chunk("b-1", "B", "v1", "비 하나"),
            chunk("b-2", "B", "v1", "비 둘"), chunk("b-3", "B", "v1", "비 셋"),
        ]
        vectors = {
            "질문": [1, 0, 0, 0], "비 하나": [1, 0.01, 0, 0], "비 둘": [1, 0.02, 0, 0], "비 셋": [1, 0.03, 0, 0],
            "에이 하나": [1, 0.05, 0, 0], "에이 둘": [0.9, 0.5, 0, 0],
            "에이 셋": [0.5, 1, 0, 0], "에이 넷": [0.2, 1, 0, 0], "에이 다섯": [0, 1, 0.2, 0],
        }
        self.embedder = FixedEmbedder(vectors)
        self.retriever = DenseRetriever(self.rows, self.embedder, store=self.store)

    def test_version_scope_returns_exact_k_hits_even_when_other_documents_score_higher(self):
        hits = self.retriever.search("질문", 2, allowed={("A", "v2")})
        self.assertEqual([hit["chunk_id"] for hit in hits], ["a2-1", "a2-2"])
        self.assertTrue(all(hit["chunk"]["version_sha256"] == "v2" for hit in hits))
        self.assertEqual(len(self.retriever.search("질문", 3, allowed={("A", "v2")})), 3)

    def test_out_of_scope_request_is_empty_and_never_padded(self):
        self.assertEqual(self.retriever.search("질문", 5, allowed={("C", "v1")}), [])
        self.assertEqual(self.retriever.search("질문", 5, allowed={("A", "v3")}), [])
        self.assertEqual(self.retriever.search("질문", 5, allowed=set()), [])

    def test_retriever_subset_is_enforced_before_top_k(self):
        # A retriever that excludes the best B rows must still return k of its own rows.
        subset = DenseRetriever([row for row in self.rows if row["chunk_id"] != "b-1"], self.embedder,
                                store=self.store)
        self.retriever.search("질문", 3)
        hits = subset.search("질문", 2, allowed={("B", "v1")})
        self.assertEqual([hit["chunk_id"] for hit in hits], ["b-2", "b-3"])


class LifecycleTests(VectorStoreTestCase):
    def test_identity_changes_replace_stale_vectors_for_the_scope(self):
        rows = corpus(12, documents=1)
        first = HashEmbedder(dim=8, model="m")
        DenseRetriever(rows, first, store=self.store).search("예산", 3)
        old = VectorIdentity("m", None, first.embed_config)
        self.assertEqual(len(self.store.known_rows("doc0", "v1", old, 8)), 12)

        changes = {
            "embed_config": HashEmbedder(dim=8, model="m", embed_config=(("max_chars", 900),
                                                                       ("window_overlap", 200))),
            "model": HashEmbedder(dim=8, model="m2"),
            "dimension": HashEmbedder(dim=6, model="m"),
        }
        for name, embedder in changes.items():
            with self.subTest(change=name):
                expected = DenseRetriever(rows, embedder).search("예산 사업", 4)
                actual = DenseRetriever(rows, embedder, store=self.store).search("예산 사업", 4)
                self.assertEqual([hit["chunk_id"] for hit in actual], [hit["chunk_id"] for hit in expected])
                for a, e in zip(actual, expected):
                    self.assertLessEqual(abs(a["score"] - e["score"]), 1e-5)
                # Only the current identity's rows remain for the document version.
                self.assertEqual(store_counts(self.path), 12)
                identity = VectorIdentity(embedder.model, None, embedder.embed_config)
                self.assertEqual(len(self.store.known_rows("doc0", "v1", identity, embedder.dim)), 12)

    def test_model_digest_change_between_searches_recomputes_vectors(self):
        rows = corpus(10, documents=1)
        embedder = HashEmbedder(dim=8)
        retriever = DenseRetriever(rows, embedder, store=self.store)
        identity_a = retriever._store_identity("digest:a")
        identity_b = retriever._store_identity("digest:b")
        query = embedder.embed(["예산"])[0]
        retriever._store_search(query, 3, [("doc0", "v1")], "digest:a")
        self.assertEqual(len(self.store.known_rows("doc0", "v1", identity_a, 8)), 10)
        retriever._store_search(query, 3, [("doc0", "v1")], "digest:b")
        self.assertEqual(self.store.known_rows("doc0", "v1", identity_a, 8), set())
        self.assertEqual(len(self.store.known_rows("doc0", "v1", identity_b, 8)), 10)
        self.assertNotEqual(retriever._index_ref("digest:a"), retriever._index_ref("digest:b"))

    def test_reingested_text_and_deleted_versions_never_return_stale_vectors(self):
        embedder = HashEmbedder(dim=8)
        old = [chunk("c1", "A", "v1", "옛 문장 예산"), chunk("c2", "A", "v1", "다른 문장")]
        DenseRetriever(old, embedder, store=self.store).search("예산", 2)
        new = [chunk("c1", "A", "v2", "새 문장 예산"), chunk("c2", "A", "v2", "다른 문장")]
        DenseRetriever(new, embedder, store=self.store).search("예산", 2)
        self.assertEqual(self.store.delete_stale({("A", "v2")}), 2)
        retriever = DenseRetriever(new, embedder, store=self.store)
        self.assertEqual({hit["chunk"]["search_text"] for hit in retriever.search("예산", 5)},
                         {"새 문장 예산", "다른 문장"})
        self.assertEqual(self.store.delete_scope("A", "v2"), 2)
        self.assertEqual(store_counts(self.path), 0)
        # The next search rebuilds the deleted scope from the chunks.
        self.assertEqual(len(retriever.search("예산", 5)), 2)
        self.assertEqual(store_counts(self.path), 2)

    def test_snapshot_ref_tracks_stored_rows(self):
        rows = corpus(6, documents=1)
        embedder = HashEmbedder(dim=8)
        identity = VectorIdentity(embedder.model, None, embedder.embed_config)
        empty = self.store.snapshot_ref({("doc0", "v1")}, identity, 8)
        DenseRetriever(rows, embedder, store=self.store).search("예산", 2)
        filled = self.store.snapshot_ref({("doc0", "v1")}, identity, 8)
        self.assertNotEqual(empty, filled)
        self.assertTrue(filled.startswith("sqlite-vec:sha256:"))
        self.assertEqual(filled, self.store.snapshot_ref({("doc0", "v1")}, identity, 8))

    def test_legacy_npy_cache_keys_embed_config(self):
        rows = corpus(4, documents=1)
        directory = self.root / "npy"
        first = HashEmbedder(dim=8)
        EmbeddingCache(directory).vectors(rows, first)
        changed = HashEmbedder(dim=8, embed_config=(("max_chars", 900), ("window_overlap", 200)))
        EmbeddingCache(directory).vectors(rows, changed)
        self.assertEqual(len(changed.calls), 1)
        self.assertEqual(len(changed.calls[0]), 4)


class RecoveryTests(VectorStoreTestCase):
    def test_deleting_vector_db_rebuilds_it_and_leaves_session_db_untouched(self):
        sessions = SessionStore(self.root / "reportanchor.db")
        sessions.init()
        session = sessions.create_session(title="대화")
        turn = sessions.append_turn(session["session_id"], question="예산은?", mode="qa", status="queued")
        sessions.finish_turn(turn["turn_id"], status="completed", answer_text="답", route="T-01")
        sessions.add_compaction(session["session_id"], through_seq=turn["seq"], trigger_reason="manual",
                                context_limit_tokens=256000, buffer_ratio=0.15, threshold_tokens=217600,
                                tokens_before=10, tokens_after=5, summary_text="요약", handoff_items={})
        sessions.add_checkpoint(job_id="job", workflow_name="T-01", step_name="N-01", step_index=1,
                                status="success", state={"count": 1}, session_id=session["session_id"])

        def snapshot():
            with closing(sqlite3.connect(self.root / "reportanchor.db")) as conn:
                return {table: conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
                        for table in ("sessions", "conversation_turns", "session_compactions",
                                      "workflow_checkpoints")}

        before = snapshot()
        rows = corpus(30, documents=2)
        retriever = DenseRetriever(rows, HashEmbedder(dim=8), store=self.store)
        expected = [hit["chunk_id"] for hit in retriever.search("예산 사업", 5)]
        for suffix in ("", "-wal", "-shm"):
            Path(f"{self.path}{suffix}").unlink(missing_ok=True)
        self.assertFalse(self.path.exists())
        self.assertEqual([hit["chunk_id"] for hit in retriever.search("예산 사업", 5)], expected)
        self.assertTrue(self.path.exists())
        self.assertEqual(store_counts(self.path), 30)
        self.assertEqual(snapshot(), before)

    def test_concurrent_readers_and_writers_stay_consistent(self):
        embedder = HashEmbedder(dim=8)
        groups = [[chunk(f"d{doc}-{index}", f"doc{doc}", "v1", f"문서 {doc} 항목 {index}") for index in range(25)]
                  for doc in range(6)]

        def work(doc):
            retriever = DenseRetriever(groups[doc], embedder, store=self.store)
            results = [retriever.search("항목 3", 3) for _ in range(5)]
            if doc % 2:
                self.store.delete_scope(f"doc{doc}", "v1")
                results.append(retriever.search("항목 3", 3))
            return [len(hits) for hits in results]

        with ThreadPoolExecutor(max_workers=6) as pool:
            counts = list(pool.map(work, range(6)))
        self.assertTrue(all(all(count == 3 for count in group) for group in counts))
        with closing(sqlite3.connect(self.path)) as conn:
            conn.enable_load_extension(True)
            import sqlite_vec
            sqlite_vec.load(conn)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM vector_rows").fetchone()[0],
                             conn.execute("SELECT COUNT(*) FROM vec_d8").fetchone()[0])

    def test_unusable_store_falls_back_to_bm25_with_reason(self):
        blocked = self.root / "blocked"
        blocked.mkdir()
        rows = corpus(20)
        hybrid = HybridRetriever(BM25Retriever(rows),
                                 DenseRetriever(rows, HashEmbedder(dim=8), store=SqliteVecStore(blocked)))
        hits, diagnostics = hybrid.search_with_diagnostics("예산 사업", 3)
        self.assertEqual(len(hits), 3)
        self.assertTrue(diagnostics["dense_fallback"])
        self.assertEqual(diagnostics["retrieval_mode"], "bm25")
        self.assertIn("벡터 저장소", diagnostics["dense_fallback_reason"])


class AuditRegressionTests(VectorStoreTestCase):
    identity = VectorIdentity("m", None, ())

    def test_excluded_row_cannot_take_the_only_knn_slot(self):
        # Two stored rows and two eligible keys, but one eligible key is missing from the store.
        self.store.upsert("A", "v1", self.identity, [("x", "hx", unit([1, 0, 0, 0])), ("y", "hy", unit([0.5, 1, 0, 0]))])
        hits = self.store.search(unit([1, 0, 0, 0]), [("A", "v1")], 1, self.identity,
                                 {("A", "v1"): {("y", "hy"), ("z", "hz")}})
        self.assertEqual([hit.chunk_id for hit in hits], ["y"])

    def test_knn_cutoff_ties_are_broken_by_chunk_id_not_insertion_order(self):
        vector = unit([1, 1, 0, 0])
        for order in (["z", "a", "m"], ["m", "a", "z"]):
            store = SqliteVecStore(self.root / f"{''.join(order)}.db")
            store.upsert("A", "v1", self.identity, [(name, "h" + name, vector) for name in order])
            for eligible in (None, {("A", "v1"): {("a", "ha"), ("m", "hm"), ("z", "hz")}}):
                with self.subTest(order=order, eligible=eligible is not None):
                    hits = store.search(vector, [("A", "v1")], 1, self.identity, eligible)
                    self.assertEqual([hit.chunk_id for hit in hits], ["a"])

    def test_rows_lost_without_generation_change_are_rebuilt_before_returning(self):
        rows = corpus(12, documents=2)
        retriever = DenseRetriever(rows, HashEmbedder(dim=8), store=self.store)
        retriever.search("예산", 3)
        original, calls = self.store.search, []

        def lossy(*args, **kwargs):
            # Another writer replaced doc0 after this retriever recorded the generation.
            if not calls:
                generation = self.store.generation()
                self.store.delete_scope("doc0", "v1")
                with closing(sqlite3.connect(self.path)) as conn:
                    conn.execute("UPDATE store_meta SET value = ? WHERE key = 'generation'", (generation,))
                    conn.commit()
            calls.append(1)
            return original(*args, **kwargs)

        with patch.object(self.store, "search", side_effect=lossy):
            hits = retriever.search("예산", 12)
        self.assertEqual(len(hits), 12)
        self.assertEqual(len(calls), 2)

    def test_renamed_embedder_model_never_reuses_old_vectors(self):
        rows = corpus(6, documents=1)
        for store in (None, self.store):
            with self.subTest(backend="memory" if store is None else "sqlite-vec"):
                embedder = HashEmbedder(dim=8, model="old")
                retriever = DenseRetriever(rows, embedder, store=store)
                retriever.search(rows[0]["search_text"], 1)
                embedder.model = "new"
                hit = retriever.search(rows[0]["search_text"], 1)[0]
                self.assertEqual(hit["chunk_id"], rows[0]["chunk_id"])
                self.assertAlmostEqual(hit["score"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
