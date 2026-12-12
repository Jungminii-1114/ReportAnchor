import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(EVAL.parent / "prototype" / "backend"))

import run_eval  # noqa: E402
from harness.tracing import retrieval_trace  # noqa: E402


class RetrievalMetadataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.common = ["--library", str(self.root / "lib"), "--run-id", "test"]
        self.engine = mock.MagicMock()
        self.engine.settings = SimpleNamespace(pdf_extractor="auto", retrieval_mode="hybrid",
                                               reranker_mode="none", embed_model="fake-embed")
        self.engine.ensure_documents.return_value = {"D1": "doc1"}
        self.engine.model_info.return_value = {"model": "mock"}
        questions = [dict(qid=qid, question=qid, doc_ids=["D1"], evidence=[{"page": 1}])
                     for qid in ("q1", "q2", "q3")]
        for patcher in (mock.patch.object(run_eval, "EVAL_DIR", self.root),
                        mock.patch.object(run_eval, "load_manifest", return_value={"D1": {}}),
                        mock.patch.object(run_eval, "_questions", return_value=questions),
                        mock.patch("harness.engine.git_commit", return_value="test")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def runs(self):
        path = self.root / "runs" / "test" / "meta.json"
        return json.loads(path.read_text(encoding="utf-8"))["runs"]

    def assert_run(self, entry, experiment, count):
        self.assertEqual(entry["experiment"], experiment)
        self.assertEqual(entry["retrieval_mode"], "hybrid")
        self.assertEqual(entry["reranker_mode"], "none")
        self.assertEqual(entry["embed_model"], "fake-embed")
        self.assertEqual(entry["dense_fallback_count"], count)

    def test_retrieval_counts_original_and_retry_once_per_question(self):
        # Use the real N-01 conversion from retriever diagnostics to StepDiagnostic.
        search = mock.Mock(side_effect=[
            ([], {"dense_fallback": True}), ([], {"dense_fallback": True}),
            ([], {}), ([], {"dense_fallback": True}),
            ([], {}), ([], {"dense_fallback": False}),
        ])
        retriever = SimpleNamespace(chunks=[], mode="hybrid", index_refs=lambda: {"bm25": "fake"},
                                    search_with_diagnostics=search)
        self.engine.workspace._inputs.return_value = ([], retriever, {}, {}, [])
        self.engine.workspace._retrieval_profile.return_value = "hybrid-rrf-v1"
        with mock.patch.object(run_eval, "_engine") as factory, \
                mock.patch("rag.retrieval.query_expansion.expand_query", return_value="expanded"):
            factory.return_value.__enter__.return_value = self.engine
            self.assertEqual(run_eval.main(self.common + ["retrieval"]), 0)
        self.assertEqual(search.call_count, 6)
        self.assert_run(self.runs()[0], "exp02_retrieval", 2)

    def test_diagnostic_only_expansion_does_not_count(self):
        workspace = mock.Mock()
        workspace._inputs.return_value = ([], None, {"c": {}}, {}, [])
        hit = SimpleNamespace(rank=1, chunk_id="c")
        original = SimpleNamespace(status="success", data=SimpleNamespace(candidates=[hit]))
        expanded = SimpleNamespace(status="success", data=None, diagnostics={"dense_fallback": True})
        context = SimpleNamespace(status="success", data=None, diagnostics={})
        with mock.patch("rag.nodes.retrieve_evidence.retrieve_evidence", side_effect=[original, expanded]), \
                mock.patch("rag.nodes.get_source_context.get_source_context", return_value=context), \
                mock.patch("rag.retrieval.query_expansion.expand_query", return_value="expanded"):
            trace = retrieval_trace(workspace, [], "q")
        self.assertFalse(trace["dense_fallback"])

    def test_agent_counts_per_repeat_and_skips_completed_rows(self):
        n01 = {"diagnostics": {"dense_embedding": {"status": "skipped", "error_code": "DENSE_FALLBACK"}}}
        captured = [{"state": {"records": [{"n01": n01}, {"n01": n01}]}},
                    {"state": {"searches": [n01]}}]
        self.engine.ask.side_effect = [
            dict(wall_ms=10, captured=captured),
            dict(wall_ms=10, result={"retrieval": {"diagnostics": {"dense_fallback": True}}}),
            dict(wall_ms=10, status="timeout"),
        ] * 2
        args = self.common + ["--model", "mock", "agent", "--repeat", "2"]
        with mock.patch.object(run_eval, "_engine") as factory:
            factory.return_value.__enter__.return_value = self.engine
            self.assertEqual(run_eval.main(args), 0)
            self.assertEqual(run_eval.main(args), 0)
        self.assertEqual(self.engine.ask.call_count, 6)
        first, resumed = self.runs()
        self.assert_run(first, "exp04_agent", 4)
        self.assert_run(resumed, "exp04_agent", 0)

    def test_agent_counts_public_notice_and_evidence_report_flags(self):
        self.engine.ask.side_effect = [
            dict(wall_ms=10, result={"answer": {"notices": [{"code": "dense_fallback", "text": "t"}]}}),
            dict(wall_ms=10, result={"evidence_audit": None}, captured=[{"state": {"evidence_report": {
                "search_status": "success", "candidates": [], "dense_fallback": True}}}]),
            dict(wall_ms=10, result={"answer": {"notices": [{"code": "other", "text": "t"}]}}),
        ]
        with mock.patch.object(run_eval, "_engine") as factory:
            factory.return_value.__enter__.return_value = self.engine
            self.assertEqual(run_eval.main(self.common + ["--model", "mock", "agent"]), 0)
        self.assert_run(self.runs()[0], "exp04_agent", 2)

    def test_startup_fallback_records_effective_mode_and_counts_every_question(self):
        self.engine.workspace.retrieval_mode = "bm25"
        retriever = SimpleNamespace(chunks=[], tokenizer_version="t")
        self.engine.workspace._inputs.return_value = ([], retriever, {}, {}, [])
        self.engine.workspace._retrieval_profile.return_value = "bm25-baseline-v1"
        empty = SimpleNamespace(status="success", data=None, diagnostics={})
        with mock.patch.object(run_eval, "_engine") as factory, \
                mock.patch("rag.nodes.retrieve_evidence.retrieve_evidence", return_value=empty), \
                mock.patch("rag.retrieval.query_expansion.expand_query", return_value=None):
            factory.return_value.__enter__.return_value = self.engine
            self.assertEqual(run_eval.main(self.common + ["retrieval"]), 0)
        entry = self.runs()[0]
        self.assertEqual((entry["retrieval_mode"], entry["configured_retrieval_mode"]), ("bm25", "hybrid"))
        self.assertEqual(entry["dense_fallback_count"], 3)

    def test_cli_overrides_only_supplied_settings(self):
        env = {"REPORTANCHOR_RETRIEVAL_MODE": "dense", "REPORTANCHOR_RERANKER_MODE": "none",
               "REPORTANCHOR_EMBED_MODEL": "env-embed"}
        with mock.patch.dict(os.environ, env), mock.patch("reportanchor.app.create_app") as create_app, \
                mock.patch("fastapi.testclient.TestClient"):
            for flags, mode, reranker in [
                ([], "dense", "none"),
                (["--retrieval-mode", "bm25"], "bm25", "none"),
                (["--reranker-mode", "ollama"], "dense", "ollama"),
                (["--retrieval-mode", "hybrid", "--reranker-mode", "cross_encoder"], "hybrid", "cross_encoder"),
            ]:
                with self.subTest(flags=flags):
                    args = run_eval.parser().parse_args(self.common + flags + ["retrieval"])
                    settings = run_eval._engine(args).settings
                    self.assertIs(create_app.call_args.args[0], settings)
                    self.assertEqual(settings.retrieval_mode, mode)
                    self.assertEqual(settings.reranker_mode, reranker)
                    self.assertEqual(settings.embed_model, "env-embed")
