import ast
from copy import deepcopy
import json
from math import sqrt
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from rag.retrieval import reranker
from rag.retrieval.dense import LocalOnlyError
from test_dense_retrieval import local_model_metadata
from rag.retrieval.reranker import (
    CrossEncoderReranker, LexicalReranker, NoneReranker, OllamaReranker, _quantities, build_reranker,
)


def candidate(identifier, text, rank, **metadata):
    return {
        "chunk_id": identifier, "rank": rank, "score": 1 / rank, "matched_tokens": [],
        "chunk": {"chunk_id": identifier, "search_text": text, "pdf_pages": [rank], **metadata},
        "score_metadata": {"bm25_rank": rank, "bm25_score": 1 / rank},
    }


class RerankerImportTests(unittest.TestCase):
    def test_reranker_does_not_import_dense_or_vector_store(self):
        source = Path(reranker.__file__).read_text(encoding="utf-8")
        forbidden = {"dense", "vector_store"}
        imports = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imports.update(alias.name.rsplit(".", 1)[-1] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add((node.module or "").rsplit(".", 1)[-1])
                if node.module in (None, "rag.retrieval"):
                    imports.update(alias.name for alias in node.names)
        self.assertFalse(forbidden & imports)

    def test_reranker_import_does_not_load_dense_in_fresh_process(self):
        result = subprocess.run(
            [sys.executable, "-B", "-c",
             "import sys; import rag.retrieval.reranker; "
             "assert 'rag.retrieval.dense' not in sys.modules"],
            cwd=Path(reranker.__file__).resolve().parents[2], capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class LexicalRerankerTests(unittest.TestCase):
    def assert_higher_lexical_score(self, query, first, second, **metadata):
        reranker = LexicalReranker()
        first_hit = reranker.rerank(query, [candidate("a", first, 1)], 1)[0]
        second_hit = reranker.rerank(query, [candidate("b", second, 1, **metadata)], 1)[0]
        self.assertGreater(second_hit["score_metadata"]["rerank_score"],
                           first_hit["score_metadata"]["rerank_score"])

    def test_term_coverage(self):
        self.assert_higher_lexical_score("단계별 사업 예산", "단계별 사업", "사업 단계별 예산")

    def test_phrase_proximity(self):
        self.assert_higher_lexical_score("예산 집행 계획", "계획 집행 예산", "예산 집행 계획")

    def test_number_unit_overlap(self):
        self.assert_higher_lexical_score("10 MW", "10 GW  MW", "10 MW")
        self.assert_higher_lexical_score("10 MW", "12 MW 10 kW", "10 MW 12 kW")

    def test_spaced_korean_units_have_the_same_quantity_key(self):
        forms = ("4,566백만 원", "4,566 백만원", "4,566백만원", "4,566백만 원으로")
        for value in forms:
            with self.subTest(value=value):
                self.assertEqual(_quantities(value), {("4566", "백만원")})
                self.assert_higher_lexical_score("4,566백만원", "4,566", value)
        self.assertEqual(_quantities("4,566"), {("4566", "")})
        self.assertFalse(_quantities("4,566백만 원") & _quantities("4,566"))
        self.assertEqual(_quantities("3개월, 7천 원, 2%p"), {("3", "개월"), ("7", "천원"), ("2", "%p")})

    def test_table_header_overlap(self):
        self.assert_higher_lexical_score(
            "설비 용량", "설비 용량", "설비 용량",
            table_context={"cells": [{"row_header_path": ["설비"], "column_header_path": ["용량"]}]},
        )

    def test_fusion_leader_with_no_term_overlap_beats_rank_five_with_half_coverage(self):
        candidates = [
            candidate("paraphrase", "전력 제공", 1),
            candidate("industry", "산업 입지", 2),
            candidate("wildlife", "동물 이동", 3),
            candidate("education", "교육 사업", 4),
            candidate("half-coverage", "전기 단절", 5),
        ]
        hits = LexicalReranker().rerank("전기 공급", candidates, 5)
        self.assertEqual(hits[0]["chunk_id"], "paraphrase")
        self.assertAlmostEqual(hits[0]["score_metadata"]["rerank_score"], 0.5)
        half_coverage = next(hit for hit in hits if hit["chunk_id"] == "half-coverage")
        self.assertAlmostEqual(half_coverage["score_metadata"]["rerank_score"],
                               0.5 / sqrt(5) + 0.5 * (0.55 * 0.5) / 0.98)

    def test_full_coverage_and_phrase_at_rank_two_can_overtake_fusion_leader(self):
        candidates = [candidate("paraphrase", "전력 제공", 1), candidate("full-phrase", "전기 공급", 2)]
        hits = LexicalReranker().rerank("전기 공급", candidates, 2)
        self.assertEqual([hit["chunk_id"] for hit in hits], ["full-phrase", "paraphrase"])
        self.assertAlmostEqual(hits[0]["score_metadata"]["rerank_score"],
                               0.5 / sqrt(2) + 0.5 * (0.55 + 0.20) / 0.98)

    def test_stable_ties_and_new_hit_dicts_with_rank_metadata(self):
        candidates = [candidate("b", "같은 문장", 1), candidate("a", "같은 문장", 2)]
        original = deepcopy(candidates)
        hits = LexicalReranker().rerank("같은 문장", candidates, 2)
        self.assertEqual([hit["chunk_id"] for hit in hits], ["b", "a"])
        for rank, hit in enumerate(hits, start=1):
            self.assertEqual(hit["rank"], rank)
            self.assertEqual(hit["score_metadata"]["rerank_rank"], rank)
            self.assertEqual(hit["score_metadata"]["reranker_mode"], "lexical")
            self.assertIsInstance(hit["score_metadata"]["rerank_score"], float)
        hits[0]["chunk"]["pdf_pages"].append(3)
        hits[0]["score_metadata"]["bm25_rank"] = 9
        self.assertEqual(candidates, original)


class OllamaRerankerTests(unittest.TestCase):
    def test_valid_json_orders_candidates_and_preserves_retrieval_score(self):
        candidates = [candidate("a", "전력", 1), candidate("b", "설비 용량", 2)]
        requests = []

        def respond(request):
            requests.append(request)
            if request.url.path != "/api/chat":
                return local_model_metadata(request.url.path)
            return httpx.Response(200, json={"message": {"content": json.dumps({
                "scores": [{"id": 1, "score": 9.5}, {"id": 0, "score": 2}],
            })}})

        reranker = build_reranker("ollama", model="local-reranker", timeout=3.5,
                                  transport=httpx.MockTransport(respond))
        hits = reranker.rerank("설비", candidates, 1)
        reranker.rerank("전력", candidates, 1)
        model_check = ["/api/show", "/api/tags"]
        self.assertEqual([request.url.path for request in requests], (model_check + ["/api/chat"] + model_check) * 2)
        self.assertEqual(requests[0].method, "POST")
        self.assertEqual(json.loads(requests[0].content), {"model": "local-reranker"})
        request = requests[2]
        self.assertEqual(str(request.url), "http://127.0.0.1:11434/api/chat")
        self.assertEqual(request.method, "POST")
        self.assertEqual(set(request.extensions["timeout"].values()), {3.5})
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], "local-reranker")
        self.assertFalse(payload["stream"])
        self.assertEqual(json.loads(payload["messages"][1]["content"]), {
            "query": "설비", "candidates": [{"id": 0, "text": "전력"}, {"id": 1, "text": "설비 용량"}],
        })
        self.assertEqual(hits[0]["chunk_id"], "b")
        self.assertEqual(hits[0]["rank"], 1)
        self.assertEqual(hits[0]["score"], candidates[1]["score"])
        self.assertEqual(hits[0]["score_metadata"], {
            "bm25_rank": 2, "bm25_score": 0.5, "rerank_score": 9.5, "rerank_rank": 1, "reranker_mode": "ollama",
        })
        self.assertNotIn("rerank_score", candidates[1]["score_metadata"])

    def test_timeout_and_invalid_output_fall_back_to_lexical(self):
        candidates = [candidate("a", "전력", 1), candidate("b", "설비 용량", 2)]
        expected = LexicalReranker().rerank("설비 용량", candidates, 2)

        def timeout(request):
            raise httpx.ReadTimeout("timed out", request=request)

        invalid_outputs = [
            "not JSON",
            '{"scores":[{"id":0,"score":1}]}',
            '{"scores":[{"id":0,"score":2},{"id":0,"score":9}]}',
            '{"scores":[{"id":0,"score":-1},{"id":1,"score":9}]}',
            '{"scores":[{"id":0,"score":true},{"id":1,"score":9}]}',
            '{"scores":[{"id":0,"score":NaN},{"id":1,"score":9}]}',
        ]
        handlers = [timeout] + [
            lambda request, content=content: httpx.Response(200, json={"message": {"content": content}})
            for content in invalid_outputs
        ]
        for handler in handlers:
            with self.subTest(handler=handler):
                transport = httpx.MockTransport(lambda request: (
                    handler(request) if request.url.path == "/api/chat" else local_model_metadata(request.url.path)
                ))
                reranker = OllamaReranker("local", transport=transport)
                self.assertEqual(reranker.rerank("설비 용량", candidates, 2), expected)

    def test_model_show_refuses_cloud_aliases_and_failures_with_lexical_fallback(self):
        candidates = [candidate("a", "문서 본문", 1)]
        expected = LexicalReranker().rerank("문서", candidates, 1)
        for response in (
            httpx.Response(200, json={"remote_host": "https://ollama.com"}),
            httpx.Response(200, json={"model_info": {"remote_model": "cloud-model"}}),
            httpx.Response(200, json={"details": {"remote_host": "https://ollama.com"}}),
            httpx.Response(500, json={"error": "show failed"}),
        ):
            with self.subTest(response=response):
                requests = []

                def respond(request):
                    requests.append((request.url.path, json.loads(request.content)))
                    return response

                reranker = OllamaReranker("alias", transport=httpx.MockTransport(respond))
                for _ in range(2):
                    self.assertEqual(reranker.rerank("문서", candidates, 1), expected)
                self.assertEqual(requests, [("/api/show", {"model": "alias"})] * 2)

    def test_reranker_refuses_cloud_alias_then_recovers_when_local_again(self):
        candidates = [candidate("a", "문서 본문", 1)]
        requests = []
        local = {"modelfile": "FROM /models/sha256-test"}
        show_results = iter([local, local, {"remote_host": "https://ollama.com"}, local, local])

        def respond(request):
            requests.append(request.url.path)
            if request.url.path == "/api/show":
                return httpx.Response(200, json=next(show_results))
            if request.url.path == "/api/tags":
                return local_model_metadata(request.url.path)
            return httpx.Response(200, json={"message": {"content": '{"scores":[{"id":0,"score":5}]}'}})

        reranker = OllamaReranker("alias", transport=httpx.MockTransport(respond))
        modes = [reranker.rerank("문서", candidates, 1)[0]["score_metadata"]["reranker_mode"]
                 for _ in range(3)]
        self.assertEqual(modes, ["ollama", "lexical", "ollama"])
        verified_call = ["/api/show", "/api/tags", "/api/chat", "/api/show", "/api/tags"]
        self.assertEqual(requests, verified_call + ["/api/show"] + verified_call)

    def test_local_only_guard_is_shared_with_embedder(self):
        for url in ("https://ollama.com", "http://8.8.8.8"):
            with self.subTest(url=url), self.assertRaises(LocalOnlyError):
                build_reranker("ollama", model="local", base_url=url, allow_nonlocal=True)
        with self.assertRaises(LocalOnlyError):
            OllamaReranker("local", base_url="http://10.0.0.1")
        self.assertEqual(OllamaReranker("local", "http://10.0.0.1/", allow_nonlocal=True).base_url, "http://10.0.0.1")
        for model in ("remote:cloud", "remote:latest-cloud"):
            with self.subTest(model=model), self.assertRaises(LocalOnlyError):
                OllamaReranker(model)

    def test_reranker_discards_response_when_alias_changes_during_request(self):
        candidates = [candidate("a", "문서 본문", 1)]
        for remote in (False, True):
            with self.subTest(remote=remote):
                changed = False

                def respond(request):
                    nonlocal changed
                    if request.url.path == "/api/show":
                        if changed and remote:
                            return httpx.Response(200, json={"remote_host": "https://ollama.com"})
                        return httpx.Response(200, json={"details": {"family": "gemma"}})
                    if request.url.path == "/api/tags":
                        digest = ("b" if changed else "a") * 64
                        return httpx.Response(200, json={"models": [{"name": "alias", "digest": digest}]})
                    changed = True
                    return httpx.Response(200, json={"message": {"content": '{"scores":[{"id":0,"score":5}]}'}})

                reranker = OllamaReranker("alias", transport=httpx.MockTransport(respond))
                hits = reranker.rerank("문서", candidates, 1)
                self.assertTrue(changed)
                self.assertEqual(hits[0]["score_metadata"]["reranker_mode"], "lexical")

    def test_post_request_check_timeout_discards_scores_and_uses_lexical(self):
        candidates = [candidate("a", "문서 예산", 1), candidate("b", "기타", 2)]
        calls = {"show": 0}

        def respond(request):
            if request.url.path == "/api/show":
                calls["show"] += 1
                if calls["show"] > 1:
                    raise httpx.ReadTimeout("timeout", request=request)
            if request.url.path != "/api/chat":
                return local_model_metadata(request.url.path)
            return httpx.Response(200, json={"message": {"content": '{"scores":[{"id":0,"score":0},{"id":1,"score":10}]}'}})

        hits = OllamaReranker("alias", transport=httpx.MockTransport(respond)).rerank("예산", candidates, 2)

        self.assertEqual(calls["show"], 2)
        self.assertEqual([hit["score_metadata"]["reranker_mode"] for hit in hits], ["lexical", "lexical"])
        self.assertEqual(hits[0]["chunk_id"], "a")

    def test_candidate_count_is_bounded(self):
        candidates = [candidate(str(i), "문서", i + 1) for i in range(50)]

        def respond(request):
            if request.url.path != "/api/chat":
                return local_model_metadata(request.url.path)
            body = json.loads(request.content)
            sent = json.loads(body["messages"][1]["content"])["candidates"]
            self.assertGreater(len(sent), 3)
            self.assertLess(len(sent), len(candidates))
            scores = [{"id": row["id"], "score": 5} for row in sent]
            return httpx.Response(200, json={"message": {"content": json.dumps({"scores": scores})}})

        hits = OllamaReranker("local", transport=httpx.MockTransport(respond)).rerank("질문", candidates, 3)
        self.assertEqual([hit["chunk_id"] for hit in hits], ["0", "1", "2"])
        self.assertTrue(all(hit["score_metadata"]["reranker_mode"] == "ollama" for hit in hits))


class RerankerFactoryTests(unittest.TestCase):
    def test_environment_default_override_and_unknown_mode(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsInstance(build_reranker(), LexicalReranker)
        with patch.dict("os.environ", {"REPORTANCHOR_RERANKER_MODE": "none"}):
            self.assertIsInstance(build_reranker(), NoneReranker)
            self.assertIsInstance(build_reranker("lexical"), LexicalReranker)
        with self.assertRaises(ValueError):
            build_reranker("unknown")
        self.assertIsInstance(build_reranker("ollama"), LexicalReranker)

    def test_none_preserves_order_and_score(self):
        candidates = [candidate("a", "전력", 3), candidate("b", "설비", 1)]
        hits = NoneReranker().rerank("설비", candidates, 1)
        self.assertEqual([hit["chunk_id"] for hit in hits], ["a"])
        self.assertEqual(hits[0]["rank"], 1)
        self.assertEqual(hits[0]["score_metadata"]["rerank_score"], candidates[0]["score"])
        self.assertEqual(hits[0]["score_metadata"]["rerank_rank"], 1)
        self.assertEqual(hits[0]["score_metadata"]["reranker_mode"], "none")
        self.assertEqual(candidates[0]["rank"], 3)

    def test_cross_encoder_falls_back_when_package_is_missing(self):
        candidates = [candidate("a", "전력", 1), candidate("b", "설비 용량", 2)]
        with patch.dict(sys.modules, {"sentence_transformers": None}):
            reranker = build_reranker("cross_encoder")
            self.assertIsInstance(reranker, CrossEncoderReranker)
            self.assertEqual(reranker.rerank("설비 용량", candidates, 2),
                             LexicalReranker().rerank("설비 용량", candidates, 2))

    def test_cross_encoder_is_lazy_and_uses_local_model(self):
        candidates = [candidate("a", "전력", 1), candidate("b", "설비", 2)]
        encoder = Mock()
        encoder.predict.return_value = [0.1, 0.9]
        constructor = Mock(return_value=encoder)
        package = SimpleNamespace(CrossEncoder=constructor)
        with patch.dict(sys.modules, {"sentence_transformers": package}):
            reranker = build_reranker("cross_encoder", model="cached-model")
            constructor.assert_not_called()
            hits = reranker.rerank("설비", candidates, 1)
        constructor.assert_called_once_with("cached-model", local_files_only=True)
        encoder.predict.assert_called_once_with([("설비", "전력"), ("설비", "설비")], show_progress_bar=False)
        self.assertEqual(hits[0]["chunk_id"], "b")
        self.assertEqual(hits[0]["score_metadata"]["reranker_mode"], "cross_encoder")
