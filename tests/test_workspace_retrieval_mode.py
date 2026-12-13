from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.vector_store import SqliteVecStore, VectorIdentity
from rag.web.workspace import Workspace
from scripts.run_rag_demo import Demo
from test_retrieve_evidence_hybrid import FakeHybridRetriever
from test_web_workspace import fixture


class FakeEmbedder:
    model = "fake"

    def embed(self, texts):
        return np.ones((len(texts), 1), dtype=np.float32)


class FakeEmbeddingCache:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)


class WorkspaceRetrievalModeTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temporary)
        self.seed = fixture(self.root)

    def workspace(self, **kwargs):
        workspace = Workspace(self.root / "library", Demo, seed=self.seed, **kwargs)
        self.addCleanup(workspace.close)
        return workspace

    def test_hybrid_builds_and_reuses_retriever_with_default_sqlite_vec_store(self):
        embedder = FakeEmbedder()
        reranker = object()
        workspace = self.workspace(retrieval_mode="hybrid", embedder=embedder, reranker=reranker, rrf_k=30)

        def build(chunks, *, mode, indexed_scope, **kwargs):
            return FakeHybridRetriever(chunks, mode=mode, indexed_scope=indexed_scope)

        builder = Mock(side_effect=build)
        with patch.dict(sys.modules, {
            "rag.retrieval.dense": SimpleNamespace(EmbeddingCache=FakeEmbeddingCache),
            "rag.retrieval.hybrid": SimpleNamespace(build_retriever=builder),
        }):
            ids = [workspace.seed_key]
            _, retriever, _, _, _ = workspace._inputs(ids, "evidence")
            report = workspace.search("사업비", 1, ids, include_search_only=False)

        self.assertIsInstance(retriever, FakeHybridRetriever)
        self.assertEqual(builder.call_count, 1)
        self.assertEqual(builder.call_args.args, (self.seed.chunks,))
        arguments = builder.call_args.kwargs
        self.assertEqual(arguments["mode"], "hybrid")
        self.assertIs(arguments["embedder"], embedder)
        self.assertIs(arguments["reranker"], reranker)
        self.assertEqual(arguments["rrf_k"], 30)
        self.assertEqual(arguments["indexed_scope"], frozenset({(self.seed.doc_id, self.seed.version)}))
        self.assertIsInstance(arguments["cache"], SqliteVecStore)
        self.assertEqual(arguments["cache"].path, workspace.directory / "vectors" / "vectors.db")
        self.assertFalse((workspace.directory / "embeddings").exists())
        self.assertEqual(report["retrieval"]["data"]["strategy_version"], "hybrid-rrf-v1")
        self.assertEqual(report["evidence_report"]["candidates"][0]["score"], 0.8)

    def test_default_builds_bm25_without_importing_dense_or_hybrid(self):
        workspace = self.workspace(embedder=FakeEmbedder())
        ids = [workspace.seed_key]
        with patch.dict(sys.modules, {"rag.retrieval.dense": None, "rag.retrieval.hybrid": None}):
            _, retriever, _, _, _ = workspace._inputs(ids)
            report = workspace.search("사업비", 1, ids)
        self.assertIs(type(retriever), BM25Retriever)
        self.assertEqual(report["retrieval"]["data"]["strategy_version"], "bm25-baseline-v1")
        self.assertFalse((workspace.directory / "embeddings").exists())

    def test_dense_uses_its_own_index_cache_entry_and_profile(self):
        cache_dir = self.root / "custom-embeddings"
        workspace = self.workspace(embedder=FakeEmbedder(), embed_cache_dir=cache_dir)
        ids = [workspace.seed_key]
        workspace._inputs(ids)
        workspace.retrieval_mode = "dense"

        builder = Mock(return_value=FakeHybridRetriever(self.seed.chunks, mode="dense"))
        with patch.dict(sys.modules, {
            "rag.retrieval.dense": SimpleNamespace(EmbeddingCache=FakeEmbeddingCache),
            "rag.retrieval.hybrid": SimpleNamespace(build_retriever=builder),
        }):
            report = workspace.search("사업비", 1, ids)

        builder.assert_called_once()
        self.assertEqual(builder.call_args.kwargs["mode"], "dense")
        self.assertEqual(builder.call_args.kwargs["cache"].directory, cache_dir)
        self.assertEqual(report["retrieval"]["data"]["strategy_version"], "dense-v1")
        self.assertEqual(report["retrieval"]["diagnostics"]["dense_search"]["status"], "success")

    def test_dense_and_hybrid_without_embedder_fall_back_to_plain_bm25(self):
        with patch.dict(sys.modules, {"rag.retrieval.dense": None, "rag.retrieval.hybrid": None}):
            for mode in ("dense", "hybrid"):
                with self.subTest(mode=mode):
                    workspace = self.workspace(retrieval_mode=mode)
                    ids = [workspace.seed_key]
                    _, retriever, _, _, _ = workspace._inputs(ids)
                    report = workspace.search("사업비", 1, ids)
                    self.assertIs(type(retriever), BM25Retriever)
                    self.assertEqual(report["retrieval"]["data"]["strategy_version"], "bm25-baseline-v1")

    def test_dense_workspace_stores_vectors_and_archive_removes_them(self):
        embedder = FakeEmbedder()
        workspace = self.workspace(retrieval_mode="dense", embedder=embedder)
        ids = [workspace.seed_key]
        report = workspace.search("사업비", 1, ids)
        self.assertEqual(report["retrieval"]["diagnostics"]["dense_search"]["status"], "success")
        store = workspace._vector_store
        self.assertEqual(store.path, workspace.directory / "vectors" / "vectors.db")
        identity = VectorIdentity(embedder.model, None, ())
        scope = (self.seed.doc_id, self.seed.version)
        self.assertTrue(store.known_rows(*scope, identity, 1))
        workspace.update_document(workspace.seed_key, active=False)
        self.assertEqual(store.known_rows(*scope, identity, 1), set())

    def test_archive_after_restart_removes_vectors_before_any_query(self):
        embedder = FakeEmbedder()
        first = self.workspace(retrieval_mode="dense", embedder=embedder)
        first.search("사업비", 1, [first.seed_key])
        first.close()
        restarted = self.workspace(retrieval_mode="dense", embedder=embedder)
        restarted.update_document(restarted.seed_key, active=False)
        store = SqliteVecStore(restarted.directory / "vectors" / "vectors.db")
        self.assertEqual(store.known_rows(self.seed.doc_id, self.seed.version, VectorIdentity("fake", None, ()), 1), set())

    def seed_copy(self, name, version="v1", search_text=None):
        directory = self.root / name
        directory.mkdir()
        fixture(directory)
        for file_name in ("chunks.jsonl", "blocks.jsonl"):
            row = json.loads((directory / file_name).read_text(encoding="utf-8"))
            row["version_sha256"] = version
            if search_text is not None and file_name == "chunks.jsonl":
                row["search_text"] = search_text
            (directory / file_name).write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        return Demo(directory / "chunks.jsonl", directory / "blocks.jsonl", None)

    def test_replaced_seed_version_vectors_are_removed(self):
        embedder = FakeEmbedder()
        first = self.workspace(retrieval_mode="dense", embedder=embedder)
        first.search("사업비", 1, [first.seed_key])
        first.close()
        replacement = self.seed_copy("replacement", version="v2")
        workspace = Workspace(self.root / "library", Demo, seed=replacement, retrieval_mode="dense", embedder=embedder)
        self.addCleanup(workspace.close)
        workspace.search("사업비", 1, [workspace.seed_key])
        identity = VectorIdentity("fake", None, ())
        store = workspace._vector_store
        self.assertEqual(store.known_rows("seed", "v1", identity, 1), set())
        self.assertTrue(store.known_rows("seed", "v2", identity, 1))

    def test_seed_without_bm25_tokens_loads_and_dense_search_finds_it(self):
        seed = self.seed_copy("tokenless", search_text="...")
        self.assertEqual(seed.retriever.chunks, [])
        workspace = Workspace(self.root / "library", Demo, seed=seed, retrieval_mode="dense", embedder=FakeEmbedder())
        self.addCleanup(workspace.close)
        report = workspace.search("사업비", 1, [workspace.seed_key])
        self.assertEqual(report["retrieval"]["diagnostics"]["dense_search"]["status"], "success")

    def test_explicit_vector_db_path_is_used(self):
        path = self.root / "data" / "vectors" / "vectors.db"
        workspace = self.workspace(retrieval_mode="dense", embedder=FakeEmbedder(), vector_db_path=path)
        workspace.search("사업비", 1, [workspace.seed_key])
        self.assertTrue(path.exists())
        self.assertFalse((workspace.directory / "vectors").exists())

    def test_rejects_unknown_retrieval_mode(self):
        with self.assertRaisesRegex(ValueError, "검색 모드"):
            self.workspace(retrieval_mode="invalid")
