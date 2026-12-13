"""Local Ollama embeddings, per-document caching, and cosine search."""

from collections import defaultdict
from contextvars import ContextVar
from copy import deepcopy
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Protocol
from weakref import WeakValueDictionary

import httpx
import numpy as np

from ._ollama_local import (  # noqa: F401 - kept importable from dense for existing callers
    LocalOnlyError, _canonical_model_name, _check_local_model, _embedding_origin, _intranet_address,
    _ip_address, _is_loopback, _local_ollama_model_identity, _ollama_request, _recheck_ollama_model,
    _require_local_ollama_model, check_embedding_url, is_loopback_url,
)
from .bm25 import _validate_chunk
from .vector_store import VectorIdentity, VectorStoreError


DEFAULT_EMBED_MODEL = "bge-m3:latest"
_MIN_SPLIT_CHARS = 200
_CACHE_FORMAT_VERSION = 4
_POOLING_VERSION = "mean-l2-v1"
_CACHE_LOCKS = WeakValueDictionary()
_CACHE_LOCKS_LOCK = Lock()


class EmbeddingError(RuntimeError):
    """An embedding request or result could not be used."""


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix with one row per text."""
        ...


def _embedding_matrix(values, rows: int) -> np.ndarray:
    try:
        matrix = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise EmbeddingError("임베딩 벡터 형식이 올바르지 않습니다.") from error
    if (matrix.ndim != 2 or matrix.shape[0] != rows or not matrix.shape[1]
            or not np.isfinite(matrix).all()):
        raise EmbeddingError("임베딩 벡터의 개수, 차원 또는 값이 올바르지 않습니다.")
    return matrix


class OllamaEmbeddingClient:
    def __init__(
        self, base_url="http://127.0.0.1:11434", model=None, *, timeout=60.0,
        allow_nonlocal=False, max_chars=1800, window_overlap=200, batch_size=16,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = check_embedding_url(base_url, allow_nonlocal=allow_nonlocal)
        self.model = _check_local_model(model or os.getenv("REPORTANCHOR_EMBED_MODEL") or DEFAULT_EMBED_MODEL)
        if not 0 <= window_overlap < max_chars or batch_size < 1:
            raise ValueError("max_chars, window_overlap, batch_size 설정을 확인하세요.")
        self.timeout = timeout
        self.max_chars = max_chars
        self.window_overlap = window_overlap
        self.batch_size = batch_size
        self.transport = transport

    @property
    def embed_config(self) -> tuple[tuple[str, object], ...]:
        """Settings that change the vector for the same text and model."""
        return (("max_chars", self.max_chars), ("window_overlap", self.window_overlap),
                ("pooling", _POOLING_VERSION))

    def _model_identity(self) -> str:
        url, request_options = _ollama_request(self.base_url, "/api/embed")
        model = self.model
        with httpx.Client(timeout=self.timeout, transport=self.transport, trust_env=False) as client:
            return _local_ollama_model_identity(client, url, request_options, model)

    def _embed_windows(self, request_embeddings, windows: list[str]) -> list[np.ndarray]:
        response = request_embeddings(windows)
        error_text = response.text.casefold() if response.status_code in (400, 500) else ""
        if any(hint in error_text for hint in ("context", "length", "too long")):
            midpoint = len(windows) // 2
            if midpoint:
                # Isolate the rejected window so other inputs keep their existing embeddings.
                return (self._embed_windows(request_embeddings, windows[:midpoint])
                        + self._embed_windows(request_embeddings, windows[midpoint:]))
            window = windows[0]
            if len(window) > _MIN_SPLIT_CHARS:
                midpoint = len(window) // 2
                overlap = min(self.window_overlap, len(window) // 4)
                right_start = midpoint - overlap // 2
                left_end = right_start + overlap
                halves = [window[:left_end], window[right_start:]]
                return [np.concatenate(self._embed_windows(request_embeddings, halves))]
        response.raise_for_status()
        embeddings = _embedding_matrix(response.json()["embeddings"], len(windows))
        return [row[np.newaxis, :] for row in embeddings]

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors, _ = self._embed(texts)
        return vectors

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self.embed(queries)

    def _embed(
        self, texts: list[str], *, expected_identity: str | None = None,
    ) -> tuple[np.ndarray, str | None]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32), None

        windows = []
        boundaries = [0]
        for value in texts:
            stride = self.max_chars - self.window_overlap
            start = 0
            while start + self.max_chars < len(value):
                windows.append(value[start:start + self.max_chars])
                start += stride
            windows.append(value[start:])
            boundaries.append(len(windows))

        url, request_options = _ollama_request(self.base_url, "/api/embed")
        model = self.model
        vectors = []
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport, trust_env=False) as client:
                model_identity = _local_ollama_model_identity(client, url, request_options, model)
                if expected_identity is not None and model_identity != expected_identity:
                    raise EmbeddingError("검색 중 Ollama 임베딩 모델이 변경되었습니다.")

                def request_embeddings(batch):
                    response = client.post(url, json={"model": model, "input": batch, "truncate": False},
                                           **request_options)
                    _recheck_ollama_model(client, url, request_options, model, model_identity)
                    return response

                for start in range(0, len(windows), self.batch_size):
                    batch = windows[start:start + self.batch_size]
                    vectors.extend(self._embed_windows(request_embeddings, batch))
            pooled = np.stack([
                np.concatenate(vectors[start:end]).mean(axis=0, dtype=np.float64)
                for start, end in zip(boundaries, boundaries[1:])
            ])
        except LocalOnlyError:
            raise
        except httpx.HTTPStatusError as error:
            raise EmbeddingError(f"Ollama 임베딩 HTTP {error.response.status_code}") from error
        except httpx.HTTPError as error:
            raise EmbeddingError(f"Ollama 임베딩 요청 실패 ({type(error).__name__})") from error
        except (ValueError, KeyError, TypeError) as error:
            raise EmbeddingError("Ollama 임베딩 응답 형식이 올바르지 않습니다.") from error

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise EmbeddingError("Ollama가 영벡터를 반환했습니다.")
        return (pooled / norms).astype(np.float32), model_identity


def _embed_index_texts(embedder: Embedder, texts: list[str], model_identity: str | None) -> np.ndarray:
    if isinstance(embedder, OllamaEmbeddingClient):
        vectors, _ = embedder._embed(texts, expected_identity=model_identity)
    else:
        vectors = embedder.embed(texts)
    return _embedding_matrix(vectors, len(texts))


def _embed_config(embedder) -> tuple[tuple[str, object], ...]:
    config = getattr(embedder, "embed_config", None)
    return tuple((str(key), value) for key, value in config) if config else ()


def _is_vector_store(value) -> bool:
    return all(callable(getattr(value, name, None)) for name in ("upsert", "search", "known_rows", "generation"))


def _chunk_identity(chunk):
    return (chunk.get("document_id", chunk.get("doc_id")),
            chunk.get("document_version", chunk.get("version_sha256")))


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(temporary, path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def _cache_lock(path: Path):
    key = path.resolve()
    with _CACHE_LOCKS_LOCK:
        lock = _CACHE_LOCKS.get(key)
        if lock is None:
            lock = _CACHE_LOCKS[key] = Lock()
        return lock


class EmbeddingCache:
    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def vectors(self, chunks: list[dict], embedder: Embedder) -> np.ndarray:
        if not chunks:
            return np.empty((0, 0), dtype=np.float32)
        model_identity = embedder._model_identity() if isinstance(embedder, OllamaEmbeddingClient) else None
        return self._vectors(chunks, embedder, model_identity)

    def _vectors(self, chunks: list[dict], embedder: Embedder, model_identity: str | None) -> np.ndarray:
        groups = defaultdict(list)
        for index, chunk in enumerate(chunks):
            groups[_chunk_identity(chunk)].append(index)
        result = [None] * len(chunks)
        model = embedder.model
        config = [list(item) for item in _embed_config(embedder)]
        for identity, indices in groups.items():
            stem = _sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8"))
            vector_path = self.directory / f"{stem}.npy"
            metadata_path = self.directory / f"{stem}.json"
            lock = _cache_lock(vector_path)
            with lock:
                cached = self._load(vector_path, metadata_path, model, model_identity, config)
            texts = [chunks[index]["search_text"] for index in indices]
            hashes = [_sha256(value.encode("utf-8")) for value in texts]
            texts_by_hash = dict(zip(hashes, texts))
            missing = [digest for digest in texts_by_hash if digest not in cached]
            if missing:
                vectors = _embed_index_texts(embedder, [texts_by_hash[digest] for digest in missing], model_identity)
                with lock:
                    # Reload after embedding to include rows written by other retrievers.
                    latest = self._load(vector_path, metadata_path, model, model_identity, config)
                    cached.update(latest)
                    cached.update(zip(missing, vectors))
                    self._save(vector_path, metadata_path, identity, model, model_identity, config, cached)
            for index, digest in zip(indices, hashes):
                result[index] = cached[digest]
        return _embedding_matrix(result, len(chunks))

    @staticmethod
    def _load(vector_path, metadata_path, model, model_identity, config):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (metadata.get("format_version") != _CACHE_FORMAT_VERSION
                    or metadata["embed_model"] != model or metadata["embed_model_identity"] != model_identity
                    or metadata["embed_config"] != config):
                return {}
            vector_bytes = vector_path.read_bytes()
            if _sha256(vector_bytes) != metadata["vectors_sha256"]:
                return {}
            hashes = metadata["chunk_content_sha256"]
            vectors = _embedding_matrix(np.load(BytesIO(vector_bytes), allow_pickle=False), len(hashes))
            return dict(zip(hashes, vectors))
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, EmbeddingError):
            return {}

    def _save(self, vector_path, metadata_path, identity, model, model_identity, config, cached):
        vectors = _embedding_matrix(list(cached.values()), len(cached))
        stream = BytesIO()
        np.save(stream, vectors, allow_pickle=False)
        vector_bytes = stream.getvalue()
        metadata = {
            "format_version": _CACHE_FORMAT_VERSION,
            "doc_id": identity[0], "version_sha256": identity[1], "embed_model": model,
            "embed_model_identity": model_identity, "embed_config": config,
            "chunk_content_sha256": list(cached), "vectors_sha256": _sha256(vector_bytes),
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        _atomic_write(vector_path, vector_bytes)
        # The digest makes mismatched files from interrupted writes or concurrent writers a cache miss.
        _atomic_write(metadata_path, json.dumps(metadata, ensure_ascii=False).encode("utf-8"))


class DenseRetriever:
    """Exact cosine search over chunk embeddings.

    Vectors come from a VectorStore (default for the workspace), from the legacy
    `.npy` EmbeddingCache, or are computed in memory when neither is given.
    """

    mode = "dense"

    def __init__(
        self, chunks: list[dict], embedder: Embedder, *, cache=None, store=None,
        indexed_scope: frozenset[tuple[str, str]] | None = None,
    ):
        self.chunks = []
        seen_ids = set()
        for position, chunk in enumerate(chunks, start=1):
            _validate_chunk(chunk, f"청크 {position}")
            chunk_id = chunk["chunk_id"]
            if chunk_id in seen_ids:
                raise ValueError(f"중복 chunk_id: {chunk_id}")
            seen_ids.add(chunk_id)
            if chunk["search_text"].strip():
                self.chunks.append(deepcopy(chunk))
        if store is None and _is_vector_store(cache):
            store, cache = cache, None
        self.indexed_scope = indexed_scope
        self._embedder = embedder
        self._query_cache = ContextVar("dense_query_cache", default=None)
        self._cache = cache
        self._store = store
        self._vectors = None
        self._index_model_identity = None
        self._index_model_name = None
        self._index_lock = Lock()
        self._store_state = None
        # (document_id, version) -> {(chunk_id, text_sha256): position in self.chunks}
        self._scope_rows = defaultdict(dict)
        for index, chunk in enumerate(self.chunks):
            key = (chunk["chunk_id"], _sha256(chunk["search_text"].encode("utf-8")))
            self._scope_rows[_chunk_identity(chunk)][key] = index
        self._backend = "sqlite-vec" if store is not None else "memory"
        self._texts_digest = _sha256(json.dumps(
            [(c["chunk_id"], c["search_text"]) for c in self.chunks], ensure_ascii=False).encode("utf-8"))

    @property
    def embed_model(self) -> str:
        # Read the embedder's model on every use so a renamed model never reuses vectors keyed by the old name.
        return self._embedder.model

    def _index_snapshot(self, model_identity: str | None = None) -> tuple[np.ndarray, str]:
        with self._index_lock:
            if (self._vectors is None or self._index_model_identity != model_identity
                    or self._index_model_name != self.embed_model):
                if self._cache is not None:
                    if model_identity is None:
                        self._vectors = self._cache.vectors(self.chunks, self._embedder)
                    else:
                        self._vectors = self._cache._vectors(self.chunks, self._embedder, model_identity)
                else:
                    self._vectors = _embed_index_texts(
                        self._embedder, [chunk["search_text"] for chunk in self.chunks], model_identity,
                    )
                self._index_model_identity = model_identity
                self._index_model_name = self.embed_model
            return self._vectors, self._index_ref(self._index_model_identity)

    def _store_identity(self, model_identity: str | None) -> VectorIdentity:
        return VectorIdentity(self.embed_model, model_identity, _embed_config(self._embedder))

    def _sync_store(self, identity: VectorIdentity, dim: int, model_identity: str | None, *, force=False) -> str:
        """Make sure the store holds a vector for every chunk under this identity; return its generation."""
        store = self._store
        with self._index_lock:
            generation = store.generation()
            if not force and self._store_state == (generation, identity.key, dim):
                return generation
            for (document_id, version), rows in self._scope_rows.items():
                known = store.known_rows(document_id, version, identity, dim)
                missing = [key for key in rows if key not in known]
                if not missing:
                    continue
                vectors = _embed_index_texts(
                    self._embedder, [self.chunks[rows[key]]["search_text"] for key in missing], model_identity)
                if vectors.shape[1] != dim:
                    raise EmbeddingError("질문과 청크의 임베딩 차원이 다릅니다.")
                store.upsert(document_id, version, identity,
                             [(chunk_id, digest, vector) for (chunk_id, digest), vector in zip(missing, vectors)])
            generation = store.generation()
            self._store_state = (generation, identity.key, dim)
            self._index_model_identity = model_identity
            return generation

    def _store_search(self, query: np.ndarray, top_k: int, scopes, model_identity):
        identity = self._store_identity(model_identity)
        eligible = {scope: set(self._scope_rows[scope]) for scope in scopes}
        expected = min(top_k, sum(len(rows) for rows in eligible.values()))
        for attempt in range(2):
            generation = self._sync_store(identity, int(query.size), model_identity, force=attempt > 0)
            hits = self._store.search(query, scopes, top_k, identity, eligible)
            # Another writer may replace rows between sync and search. A short result means rows are
            # missing, so resync once; never return a silently incomplete ranking.
            if len(hits) >= expected and self._store.generation() == generation:
                break
        if len(hits) < expected:
            raise EmbeddingError("검색 중 벡터 저장소의 내용이 바뀌어 Dense 결과를 확정하지 못했습니다.")
        ranked = [(self._scope_rows[(hit.document_id, hit.document_version)][(hit.chunk_id, hit.text_sha256)],
                   hit.score) for hit in hits]
        return ranked, self._index_ref(model_identity)

    def prime_queries(self, questions: list[str]) -> None:
        """Embed one request at a time, retaining the model digest for corpus lookup."""
        queries = list(dict.fromkeys(question for question in questions if question.strip()))
        if not queries or not self.chunks:
            self.clear_query_cache()
            return
        model = self.embed_model
        try:
            if isinstance(self._embedder, OllamaEmbeddingClient):
                vectors, identity = self._embedder._embed(queries)
            else:
                embed = getattr(self._embedder, "embed_queries", self._embedder.embed)
                vectors, identity = embed(queries), None
            matrix = _embedding_matrix(vectors, len(queries))
        except (EmbeddingError, OSError, httpx.HTTPError, ValueError) as error:
            # Let each search report the failure (or use Hybrid's existing BM25 fallback).
            self._query_cache.set({(model, query): str(error) for query in queries})
            return
        self._query_cache.set({(model, query): (row, identity) for query, row in zip(queries, matrix)})

    def clear_query_cache(self) -> None:
        self._query_cache.set(None)

    def search(
        self, question: str, top_k: int = 5, *, allowed: set[tuple[str, str]] | None = None,
    ) -> list[dict]:
        return self.search_with_diagnostics(question, top_k, allowed=allowed)[0]

    def search_with_diagnostics(
        self, question: str, top_k: int = 5, *, allowed: set[tuple[str, str]] | None = None,
    ) -> tuple[list[dict], dict]:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k는 1 이상의 정수여야 합니다.")
        if not question.strip():
            return [], {"index_refs": self.index_refs()}
        indices = [i for i, chunk in enumerate(self.chunks)
                   if allowed is None or _chunk_identity(chunk) in allowed]
        if not indices:
            return [], {"index_refs": self.index_refs()}
        cached = (self._query_cache.get() or {}).get((self.embed_model, question))
        if isinstance(cached, str):
            raise EmbeddingError(cached)
        snapshot = None
        if cached is not None:
            query, model_identity = cached
        elif isinstance(self._embedder, OllamaEmbeddingClient):
            query_vectors, model_identity = self._embedder._embed([question])
            query = _embedding_matrix(query_vectors, 1)[0]
        else:
            model_identity = None
            if self._store is None:
                snapshot = self._index_snapshot()
            query = _embedding_matrix(self._embedder.embed([question]), 1)[0]
        if self._store is not None:
            scopes = sorted({_chunk_identity(self.chunks[index]) for index in indices})
            try:
                ranked, index_ref = self._store_search(query, top_k, scopes, model_identity)
            except VectorStoreError as error:
                raise EmbeddingError(f"벡터 저장소를 사용할 수 없습니다: {error}") from error
        else:
            vectors, index_ref = snapshot or self._index_snapshot(model_identity)
            if vectors.shape[1] != query.size:
                raise EmbeddingError("질문과 청크의 임베딩 차원이 다릅니다.")
            scores = vectors[indices] @ query
            ranked = sorted(zip(indices, scores), key=lambda item: -item[1])[:top_k]
        hits = [
            {
                "chunk_id": self.chunks[index]["chunk_id"], "rank": rank, "score": float(score),
                "matched_tokens": [], "chunk": deepcopy(self.chunks[index]),
                "score_metadata": {"dense_rank": rank, "dense_score": float(score), "retrieval_mode": "dense"},
            }
            for rank, (index, score) in enumerate(ranked, start=1)
        ]
        return hits, {"index_refs": {"dense": index_ref}}

    def index_refs(self) -> dict[str, str]:
        """Describe the current index, including its resolved model once built."""
        with self._index_lock:
            return {"dense": self._index_ref(self._index_model_identity)}

    def _index_ref(self, model_identity: str | None) -> str:
        digest = _sha256(json.dumps([self.embed_model, [list(item) for item in _embed_config(self._embedder)],
                                     self._backend, self._texts_digest], ensure_ascii=False).encode("utf-8"))
        if model_identity is not None:
            digest = _sha256(f"{digest}:{model_identity}".encode("utf-8"))
        return f"dense:{self.embed_model}:sha256:{digest}"
