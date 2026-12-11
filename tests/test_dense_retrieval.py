import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from rag.retrieval.dense import (
    DEFAULT_EMBED_MODEL,
    DenseRetriever,
    EmbeddingCache,
    EmbeddingError,
    LocalOnlyError,
    OllamaEmbeddingClient,
    check_embedding_url,
    is_loopback_url,
)


def chunk(identifier, text, document_id="doc-a", version="v1"):
    return {
        "chunk_id": identifier, "search_text": text, "pdf_pages": [1],
        "document_id": document_id, "document_version": version,
    }


def local_model_metadata(path):
    if path == "/api/show":
        return httpx.Response(200, json={"modelfile": "FROM /models/sha256-test"})
    return httpx.Response(200, json={"models": []})


class FakeEmbedder:
    def __init__(self, model="fake-v1", vectors=None):
        self.model = model
        self.vectors = vectors
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts[:])
        rows = []
        for text in texts:
            if self.vectors is not None:
                vector = np.array(self.vectors[text], dtype=np.float32)
            else:
                vector = np.zeros(16, dtype=np.float32)
                for character in text:
                    bucket = hashlib.sha256(character.encode("utf-8")).digest()[0] % vector.size
                    vector[bucket] += 1
            rows.append(vector / np.linalg.norm(vector))
        return np.stack(rows)


class OllamaEmbeddingClientTests(unittest.TestCase):
    def test_request_url_body_batching_and_normalization(self):
        requests = []

        def respond(request):
            body = json.loads(request.content) if request.content else None
            requests.append((request.method, str(request.url), body))
            if request.url.path != "/api/embed":
                return local_model_metadata(request.url.path)
            return httpx.Response(200, json={"embeddings": [[3, 4]] * len(body["input"])})

        client = OllamaEmbeddingClient(
            "http://127.0.0.1:11434/", "test-model", batch_size=2, transport=httpx.MockTransport(respond),
        )
        vectors = client.embed(["첫 입력", "second", "third"])
        client.embed(["fourth"])
        model_check = [
            ("POST", "http://127.0.0.1:11434/api/show", {"model": "test-model"}),
            ("GET", "http://127.0.0.1:11434/api/tags", None),
        ]
        self.assertEqual(requests, model_check + [
            ("POST", "http://127.0.0.1:11434/api/embed",
             {"model": "test-model", "input": ["첫 입력", "second"], "truncate": False}),
        ] + model_check + [
            ("POST", "http://127.0.0.1:11434/api/embed",
             {"model": "test-model", "input": ["third"], "truncate": False}),
        ] + model_check * 2 + [
            ("POST", "http://127.0.0.1:11434/api/embed",
             {"model": "test-model", "input": ["fourth"], "truncate": False}),
        ] + model_check)
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(vectors, [[0.6, 0.8]] * 3)

    def test_overlapping_windows_are_pooled_and_renormalized_across_batches(self):
        windows = []
        embeddings = {"abcd": [1, 0], "defg": [0, 1], "ghi": [0, 1], "dog": [3, 0]}

        def respond(request):
            if request.url.path != "/api/embed":
                return local_model_metadata(request.url.path)
            batch = json.loads(request.content)["input"]
            windows.extend(batch)
            return httpx.Response(200, json={"embeddings": [embeddings[text] for text in batch]})

        client = OllamaEmbeddingClient(max_chars=4, window_overlap=1, batch_size=2,
                                       transport=httpx.MockTransport(respond))
        vectors = client.embed(["abcdefghi", "dog"])
        self.assertEqual(windows, ["abcd", "defg", "ghi", "dog"])
        np.testing.assert_allclose(vectors, [(1 / np.sqrt(5), 2 / np.sqrt(5)), (1, 0)])
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1])

    def test_context_errors_split_only_long_windows_and_pool_all_leaves(self):
        long_text = "가" * 300 + "나" * 260 + "다" * 210 + "끝" * 130
        for status in (400, 500):
            with self.subTest(status=status):
                accepted = []

                def respond(request):
                    if request.url.path != "/api/embed":
                        return local_model_metadata(request.url.path)
                    body = json.loads(request.content)
                    self.assertIs(body["truncate"], False)
                    if any(len(value) > 280 for value in body["input"]):
                        return httpx.Response(status, json={"error": "input exceeds maximum context length"})
                    accepted.extend(body["input"])
                    return httpx.Response(200, json={"embeddings": [
                        [0, 1] if value.endswith("끝") else [1, 0] for value in body["input"]
                    ]})

                client = OllamaEmbeddingClient(window_overlap=40, transport=httpx.MockTransport(respond))
                vectors = client.embed([long_text, "short input"])
                self.assertEqual(accepted[-1], "short input")
                leaves = accepted[:-1]
                self.assertEqual(len(leaves), 4)
                self.assertEqual(leaves[0] + "".join(value[40:] for value in leaves[1:]), long_text)
                np.testing.assert_allclose(vectors, [[3 / np.sqrt(10), 1 / np.sqrt(10)], [1, 0]])

    def test_unrecoverable_context_and_unrelated_errors(self):
        for error in ("input length exceeds the context limit", "model failed to load"):
            with self.subTest(error=error):
                lengths = []

                def respond(request):
                    if request.url.path != "/api/embed":
                        return local_model_metadata(request.url.path)
                    lengths.extend(map(len, json.loads(request.content)["input"]))
                    return httpx.Response(500, json={"error": error})

                client = OllamaEmbeddingClient(window_overlap=40, transport=httpx.MockTransport(respond))
                with self.assertRaises(EmbeddingError):
                    client.embed(["x" * 500])
                self.assertEqual(lengths[0], 500)
                if "context" in error:
                    self.assertEqual(sorted(set(lengths)), [155, 270, 500])
                else:
                    self.assertEqual(lengths, [500])

    def test_invalid_responses_and_http_errors_become_embedding_errors(self):
        responses = (
            httpx.Response(404),
            httpx.Response(200, text="not JSON"),
            httpx.Response(200, json={"embeddings": [[0, 0]]}),
            httpx.Response(200, json={"embeddings": [[1, 0], [0, 1]]}),
            httpx.Response(200, json={"embeddings": [["nan", 1]]}),
        )
        for response in responses:
            with self.subTest(response=response), self.assertRaises(EmbeddingError):
                transport = httpx.MockTransport(lambda request: (
                    response if request.url.path == "/api/embed" else local_model_metadata(request.url.path)
                ))
                OllamaEmbeddingClient(transport=transport).embed(["x"])

    def test_redirect_is_rejected_without_following_it(self):
        requests = []

        def redirect(request):
            requests.append(str(request.url))
            if request.url.path != "/api/embed":
                return local_model_metadata(request.url.path)
            return httpx.Response(307, headers={"Location": "https://ollama.com/api/embed"})

        with self.assertRaises(EmbeddingError):
            OllamaEmbeddingClient(transport=httpx.MockTransport(redirect)).embed(["x"])
        self.assertEqual(requests, [f"http://127.0.0.1:11434{path}" for path in (
            "/api/show", "/api/tags", "/api/embed", "/api/show", "/api/tags",
        )])

    def test_default_model_environment_and_cloud_model_guard(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(OllamaEmbeddingClient().model, DEFAULT_EMBED_MODEL)
        with patch.dict("os.environ", {"REPORTANCHOR_EMBED_MODEL": "other-model"}):
            self.assertEqual(OllamaEmbeddingClient().model, "other-model")
            self.assertEqual(OllamaEmbeddingClient(model="explicit").model, "explicit")
        def unexpected_request(request):
            self.fail(f"Unexpected request to {request.url}")

        for model in ("other-model:cloud", "library/other-model:latest-CLOUD"):
            with self.subTest(model=model), self.assertRaises(LocalOnlyError):
                OllamaEmbeddingClient(model=model, transport=httpx.MockTransport(unexpected_request))

    def test_model_show_refuses_cloud_aliases_and_failures_before_sending_text(self):
        for response in (
            httpx.Response(200, json={"remote_host": "https://ollama.com"}),
            httpx.Response(200, json={"details": {"remote_model": "cloud-model"}}),
            httpx.Response(200, json={"model_info": {"remote_host": "https://ollama.com"}}),
            httpx.Response(404, json={"error": "model not found"}),
            httpx.Response(200, json=[]),
        ):
            with self.subTest(response=response):
                requests = []

                def respond(request):
                    requests.append((request.url.path, json.loads(request.content)))
                    return response

                client = OllamaEmbeddingClient(model="alias", transport=httpx.MockTransport(respond))
                for _ in range(2):
                    with self.assertRaises(LocalOnlyError):
                        client.embed(["document text"])
                self.assertEqual(requests, [("/api/show", {"model": "alias"})] * 2)

    def test_embedding_refuses_alias_that_turns_cloud_backed(self):
        requests = []
        cloud_backed = False

        def respond(request):
            requests.append(request.url.path)
            if request.url.path == "/api/show" and cloud_backed:
                return httpx.Response(200, json={"remote_model": "cloud"})
            if request.url.path != "/api/embed":
                return local_model_metadata(request.url.path)
            return httpx.Response(200, json={"embeddings": [[1, 0]]})

        client = OllamaEmbeddingClient(model="alias", transport=httpx.MockTransport(respond))
        client.embed(["첫 질문"])
        cloud_backed = True
        with self.assertRaises(LocalOnlyError):
            client.embed(["문서 본문"])
        self.assertEqual(requests, ["/api/show", "/api/tags", "/api/embed", "/api/show", "/api/tags", "/api/show"])

    def test_embedding_retries_transient_show_failure_on_next_call(self):
        requests = []

        def respond(request):
            requests.append(request.url.path)
            if len(requests) == 1 and request.url.path == "/api/show":
                raise httpx.ConnectError("daemon restarting", request=request)
            if request.url.path != "/api/embed":
                return local_model_metadata(request.url.path)
            return httpx.Response(200, json={"embeddings": [[1, 0]]})

        client = OllamaEmbeddingClient(model="alias", transport=httpx.MockTransport(respond))
        with self.assertRaises(LocalOnlyError):
            client.embed(["첫 질문"])
        np.testing.assert_array_equal(client.embed(["다음 질문"]), [[1, 0]])
        self.assertEqual(requests, ["/api/show", "/api/show", "/api/tags", "/api/embed", "/api/show", "/api/tags"])

    def test_embedding_discards_response_when_alias_changes_during_request(self):
        for remote in (False, True):
            with self.subTest(remote=remote):
                changed = False
                embedded = []

                def respond(request):
                    nonlocal changed
                    if request.url.path == "/api/show":
                        if changed and remote:
                            return httpx.Response(200, json={"remote_model": "cloud"})
                        return httpx.Response(200, json={"details": {"family": "bert"}})
                    if request.url.path == "/api/tags":
                        digest = ("b" if changed else "a") * 64
                        return httpx.Response(200, json={"models": [{"name": "alias", "digest": digest}]})
                    embedded.extend(json.loads(request.content)["input"])
                    changed = True
                    return httpx.Response(200, json={"embeddings": [[1, 0]]})

                client = OllamaEmbeddingClient(model="alias", batch_size=1, transport=httpx.MockTransport(respond))
                with self.assertRaises(LocalOnlyError):
                    client.embed(["첫 문서", "다음 문서"])
                self.assertEqual(embedded, ["첫 문서"])

    def test_concurrent_embedding_calls_each_verify_the_model(self):
        start = Barrier(4)
        requests = []

        def respond(request):
            requests.append(request.url.path)
            if request.url.path != "/api/embed":
                return local_model_metadata(request.url.path)
            return httpx.Response(200, json={"embeddings": [[1, 0]]})

        client = OllamaEmbeddingClient(transport=httpx.MockTransport(respond))

        def embed(text):
            start.wait(timeout=5)
            return client.embed([text])

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(embed, ["first", "second", "third", "fourth"]))
        self.assertCountEqual(requests, ["/api/show", "/api/tags", "/api/embed", "/api/show", "/api/tags"] * 4)


class LocalOnlyTests(unittest.TestCase):
    def test_loopback_and_normalized_base_url(self):
        for url in ("http://localhost", "http://127.0.0.2:11434", "https://[::1]/"):
            with self.subTest(url=url):
                self.assertTrue(is_loopback_url(url))
                self.assertEqual(check_embedding_url(url), url.rstrip("/"))
        self.assertEqual(check_embedding_url(" HTTP://LOCALHOST.:11434/ollama/ "),
                         "http://localhost:11434/ollama")
        self.assertFalse(is_loopback_url("http://192.168.0.1"))

    def test_public_hosts_rejected_even_with_opt_in(self):
        public_ip = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.114.1", 443))
        with patch("rag.retrieval._ollama_local.socket.getaddrinfo", return_value=[public_ip]):
            for url in ("https://ollama.com", "https://api.ollama.com", "https://example.com", "http://8.8.8.8"):
                for allow_nonlocal in (False, True):
                    with self.subTest(url=url, allow_nonlocal=allow_nonlocal), self.assertRaises(LocalOnlyError):
                        OllamaEmbeddingClient(url, allow_nonlocal=allow_nonlocal)

    def test_private_hosts_require_opt_in_and_private_dns_answers(self):
        private_ip = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 11434))
        with patch("rag.retrieval._ollama_local.socket.getaddrinfo", return_value=[private_ip]) as resolve:
            for url in ("http://192.168.1.23:11434", "http://ollama.internal:11434"):
                with self.subTest(url=url):
                    with self.assertRaises(LocalOnlyError):
                        check_embedding_url(url)
                    self.assertEqual(check_embedding_url(url, allow_nonlocal=True), url)
            resolve.assert_called_once_with("ollama.internal", 11434, type=socket.SOCK_STREAM)
            resolve.return_value.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 11434)))
            with self.assertRaises(LocalOnlyError):
                check_embedding_url("http://ollama.internal:11434", allow_nonlocal=True)

    def test_rejects_malformed_or_ambiguous_urls(self):
        for url in ("localhost", "file://localhost", "http://localhost@8.8.8.8", "http://localhost:bad",
                    "http://localhost/?target=example.com", "http://localhost\\@8.8.8.8"):
            with self.subTest(url=url), self.assertRaises(LocalOnlyError):
                check_embedding_url(url)

    def test_private_dns_request_pins_the_address_and_rechecks_before_sending(self):
        private_ip = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))
        public_ip = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))
        requests = []

        def respond(request):
            requests.append(request)
            if request.url.path != "/api/embed":
                return local_model_metadata(request.url.path)
            return httpx.Response(200, json={"embeddings": [[3, 4]]})

        with patch("rag.retrieval._ollama_local.socket.getaddrinfo", return_value=[private_ip]) as resolve:
            client = OllamaEmbeddingClient("https://ollama.internal", allow_nonlocal=True,
                                           transport=httpx.MockTransport(respond))
            client.embed(["text"])
            self.assertEqual([str(request.url) for request in requests], [f"https://10.0.0.5{path}" for path in (
                "/api/show", "/api/tags", "/api/embed", "/api/show", "/api/tags",
            )])
            for request in requests:
                self.assertEqual(request.headers["host"], "ollama.internal")
                self.assertEqual(request.extensions["sni_hostname"], "ollama.internal")
            resolve.return_value = [public_ip]
            with self.assertRaises(LocalOnlyError):
                client.embed(["text"])
        self.assertEqual(len(requests), 5)


class EmbeddingCacheTests(unittest.TestCase):
    def test_cache_reuse_changed_row_and_model_invalidation(self):
        rows = [chunk("a", "apple"), chunk("b", "banana")]
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "embeddings"
            first = FakeEmbedder()
            original = EmbeddingCache(directory).vectors(rows, first)
            self.assertEqual(first.calls, [["apple", "banana"]])
            self.assertCountEqual([path.suffix for path in directory.iterdir()], [".npy", ".json"])

            restored = FakeEmbedder()
            vectors = EmbeddingCache(directory).vectors(rows[::-1], restored)
            np.testing.assert_array_equal(vectors, original[::-1])
            self.assertEqual(restored.calls, [])

            rows[1]["search_text"] = "peach"
            updated = EmbeddingCache(directory).vectors(rows, restored)
            self.assertEqual(restored.calls, [["peach"]])
            np.testing.assert_array_equal(updated[0], original[0])

            new_model = FakeEmbedder(model="fake-v2")
            EmbeddingCache(directory).vectors(rows, new_model)
            self.assertEqual(new_model.calls, [["apple", "peach"]])

    def test_document_version_and_mismatched_cache_files(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            cache = EmbeddingCache(directory)
            embedder = FakeEmbedder()
            legacy = {"chunk_id": "a", "search_text": "apple", "doc_id": "doc-a", "version_sha256": "v1"}
            original = cache.vectors([legacy], embedder)
            np.testing.assert_array_equal(cache.vectors([chunk("a", "apple")], embedder), original)
            self.assertEqual(embedder.calls, [["apple"]])

            next(directory.glob("*.npy")).write_bytes(b"interrupted write")
            np.testing.assert_array_equal(cache.vectors([legacy], embedder), original)
            cache.vectors([chunk("a", "apple", version="v2")], embedder)
            self.assertEqual(embedder.calls, [["apple"], ["apple"], ["apple"]])
            self.assertEqual(len(list(directory.glob("*.npy"))), 2)

    def test_cache_retains_unchanged_rows_across_chunk_subsets(self):
        original = [chunk("a", "apple"), chunk("b", "banana")]
        with tempfile.TemporaryDirectory() as temp:
            cache = EmbeddingCache(Path(temp))
            embedder = FakeEmbedder()
            vectors = cache.vectors(original, embedder)
            cache.vectors([original[0], chunk("c", "peach")], embedder)
            np.testing.assert_array_equal(cache.vectors(original, embedder), vectors)
            self.assertEqual(embedder.calls, [["apple", "banana"], ["peach"]])

    def test_concurrent_missing_subsets_are_merged_into_one_document_cache(self):
        ready = Barrier(2)

        class ConcurrentEmbedder(FakeEmbedder):
            def embed(self, texts):
                ready.wait(timeout=5)
                return super().embed(texts)

        first, second = chunk("a", "apple"), chunk("b", "banana")
        with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=2) as executor:
            directory = Path(temp)
            (directory / "nested").mkdir()
            embedder = ConcurrentEmbedder()
            first_future = executor.submit(EmbeddingCache(directory).vectors, [first], embedder)
            second_cache = EmbeddingCache(directory / "nested" / "..")
            second_future = executor.submit(second_cache.vectors, [second], embedder)
            expected = np.concatenate([first_future.result(), second_future.result()])
            restored = FakeEmbedder()
            np.testing.assert_array_equal(EmbeddingCache(directory).vectors([first, second], restored), expected)
            self.assertEqual(restored.calls, [])

    def test_cache_rebuilds_rows_created_before_truncation_was_disabled(self):
        rows = [chunk("a", "apple")]
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            cache = EmbeddingCache(directory)
            cache.vectors(rows, FakeEmbedder())
            metadata_path = next(directory.glob("*.json"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata.pop("format_version", None)
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

            restored = FakeEmbedder()
            cache.vectors(rows, restored)
            self.assertEqual(restored.calls, [["apple"]])


class DenseRetrieverTests(unittest.TestCase):
    def test_cosine_scope_empty_chunks_and_isolated_results(self):
        legacy = {"chunk_id": "b", "search_text": "second", "doc_id": "doc-b", "version_sha256": "v1"}
        rows = [chunk("blank", "  "), chunk("a", "first"), legacy, chunk("c", "third", version="v2")]
        scope = frozenset({("doc-a", "v1"), ("doc-a", "v2"), ("doc-b", "v1")})
        embedder = FakeEmbedder(vectors={"first": [1, 1], "second": [2, 0], "third": [-1, 0], "query": [1, 0]})
        dense = DenseRetriever(rows, embedder, indexed_scope=scope)
        self.assertEqual(embedder.calls, [])
        self.assertEqual(dense.indexed_scope, scope)
        self.assertEqual([item["chunk_id"] for item in dense.chunks], ["a", "b", "c"])
        self.assertEqual(dense.search("query", allowed=set()), [])
        rows[1]["pdf_pages"].append(99)
        hits = dense.search("query")
        self.assertEqual([hit["chunk_id"] for hit in hits], ["b", "a", "c"])
        np.testing.assert_allclose([hit["score"] for hit in hits], [1, 1 / np.sqrt(2), -1])
        self.assertEqual(hits[0]["score_metadata"], {"dense_rank": 1, "dense_score": 1.0, "retrieval_mode": "dense"})
        hits[1]["chunk"]["pdf_pages"].append(42)
        scoped = dense.search("query", allowed={("doc-a", "v1")})
        self.assertEqual([hit["chunk_id"] for hit in scoped], ["a"])
        self.assertEqual(scoped[0]["chunk"]["pdf_pages"], [1])
        self.assertEqual(scoped[0]["rank"], 1)
        self.assertEqual(embedder.calls, [["first", "second", "third"], ["query"], ["query"]])

    def test_index_refs_change_with_ids_content_and_model_without_embedding(self):
        embedder = FakeEmbedder()
        reference = DenseRetriever([chunk("a", "apple")], embedder).index_refs()["dense"]
        self.assertRegex(reference, r"^dense:fake-v1:sha256:[0-9a-f]{64}$")
        self.assertEqual(DenseRetriever([chunk("a", "apple")], embedder).index_refs()["dense"], reference)
        for rows, fake in (([chunk("b", "apple")], embedder), ([chunk("a", "pear")], embedder),
                           ([chunk("a", "apple")], FakeEmbedder("fake-v2"))):
            self.assertNotEqual(DenseRetriever(rows, fake).index_refs()["dense"], reference)
            self.assertEqual(fake.calls, [])

    def test_same_tag_with_new_digest_rebuilds_memory_and_disk_index(self):
        for with_cache in (False, True):
            with self.subTest(with_cache=with_cache), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                cache = EmbeddingCache(directory) if with_cache else None
                digest = "a" * 64
                embedded = []
                rows = [chunk("a", "apple"), chunk("b", "banana")]

                def respond(request):
                    if request.url.path == "/api/show":
                        return httpx.Response(200, json={"details": {"family": "bert"}})
                    if request.url.path == "/api/tags":
                        self.assertEqual(request.method, "GET")
                        return httpx.Response(200, json={"models": [
                            {"name": "other:latest", "digest": "c" * 64},
                            {"model": "alias:latest", "digest": digest},
                        ]})
                    texts = json.loads(request.content)["input"]
                    embedded.extend(texts)
                    left, right = ([1, 0], [0, 1]) if digest.startswith("a") else ([0, 1], [1, 0])
                    vectors = {"apple": left, "banana": right, "query": [1, 0]}
                    return httpx.Response(200, json={"embeddings": [vectors[text] for text in texts]})

                embedder = OllamaEmbeddingClient(model="alias", transport=httpx.MockTransport(respond))
                dense = DenseRetriever(rows, embedder, cache=cache)
                self.assertEqual(dense.search("query", 1)[0]["chunk_id"], "a")
                before = dense.index_refs()
                digest = "b" * 64
                self.assertEqual(dense.search("query", 1)[0]["chunk_id"], "b")
                after = dense.index_refs()
                self.assertNotEqual(before, after)
                self.assertEqual(embedded.count("apple"), 2)
                self.assertEqual(embedded.count("banana"), 2)
                if with_cache:
                    metadata = json.loads(next(directory.glob("*.json")).read_text(encoding="utf-8"))
                    self.assertIn(digest, metadata["embed_model_identity"])
                    embedded.clear()
                    restored = DenseRetriever(rows, embedder, cache=EmbeddingCache(directory))
                    self.assertEqual(restored.search("query", 1)[0]["chunk_id"], "b")
                    self.assertEqual(restored.index_refs(), after)
                    self.assertEqual(embedded, ["query"])
                    embedded.clear()
                    np.testing.assert_array_equal(cache.vectors(rows, embedder), [[0, 1], [1, 0]])
                    self.assertEqual(embedded, [])

    def test_show_weight_metadata_identifies_model_when_tags_are_unavailable(self):
        weight = "a"
        comment = "first"
        embedded = []

        def respond(request):
            if request.url.path == "/api/show":
                return httpx.Response(200, json={"modelfile": f"# {comment}\nFROM /models/sha256-{weight}"})
            if request.url.path == "/api/tags":
                return httpx.Response(404)
            texts = json.loads(request.content)["input"]
            embedded.extend(texts)
            return httpx.Response(200, json={"embeddings": [[1, 0]] * len(texts)})

        dense = DenseRetriever([chunk("a", "apple")], OllamaEmbeddingClient(
            model="alias", transport=httpx.MockTransport(respond),
        ))
        dense.search("query")
        before = dense.index_refs()
        comment = "updated"
        dense.search("query")
        self.assertEqual(dense.index_refs(), before)
        self.assertEqual(embedded.count("apple"), 1)
        weight = "b"
        dense.search("query")
        self.assertNotEqual(dense.index_refs(), before)
        self.assertEqual(embedded.count("apple"), 2)

    def test_model_change_between_query_and_corpus_never_mixes_vectors(self):
        show_calls = 0
        embedded = []

        def respond(request):
            nonlocal show_calls
            if request.url.path == "/api/show":
                show_calls += 1
                return httpx.Response(200, json={"details": {"family": "bert"}})
            if request.url.path == "/api/tags":
                digest = "a" * 64 if show_calls <= 2 else "b" * 64
                return httpx.Response(200, json={"models": [{"name": "alias:latest", "digest": digest}]})
            texts = json.loads(request.content)["input"]
            embedded.extend(texts)
            return httpx.Response(200, json={"embeddings": [[1, 0]] * len(texts)})

        dense = DenseRetriever([chunk("a", "apple")], OllamaEmbeddingClient(
            model="alias", transport=httpx.MockTransport(respond),
        ))
        with self.assertRaises(EmbeddingError):
            dense.search("query")
        self.assertEqual(embedded, ["query"])
        self.assertEqual(dense.search("query", 1)[0]["chunk_id"], "a")

    def test_concurrent_first_search_computes_corpus_once(self):
        embedder = FakeEmbedder()
        dense = DenseRetriever([chunk("a", "apple")], embedder)
        with ThreadPoolExecutor(max_workers=4) as executor:
            hits = list(executor.map(dense.search, ["question"] * 8))
        self.assertTrue(all(result[0]["chunk_id"] == "a" for result in hits))
        self.assertEqual(embedder.calls.count(["apple"]), 1)
        self.assertEqual(embedder.calls.count(["question"]), 8)
