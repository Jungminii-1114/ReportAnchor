"""Local Ollama embeddings, per-document caching, and cosine search."""

from collections import defaultdict
from copy import deepcopy
import hashlib
from io import BytesIO
import ipaddress
import json
import os
from pathlib import Path
import socket
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit
from weakref import WeakValueDictionary

import httpx
import numpy as np

from .bm25 import _validate_chunk


DEFAULT_EMBED_MODEL = "bge-m3:latest"
_PRIVATE_NETWORKS = tuple(ipaddress.ip_network(cidr) for cidr in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7",
))
_MIN_SPLIT_CHARS = 200
_CACHE_FORMAT_VERSION = 3
_CACHE_LOCKS = WeakValueDictionary()
_CACHE_LOCKS_LOCK = Lock()


class EmbeddingError(RuntimeError):
    """An embedding request or result could not be used."""


class LocalOnlyError(ValueError):
    """An Ollama endpoint or model is outside the local configuration."""


def _embedding_origin(url: str):
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
        port = parts.port
        if (parts.scheme not in {"http", "https"} or not host or parts.username is not None
                or parts.query or parts.fragment or "\\" in url or "%" in host
                or not all(char.isascii() and (char.isalnum() or char in ".-:") for char in host)):
            raise ValueError
        return parts, host.rstrip("."), port
    except ValueError as error:
        raise LocalOnlyError("올바른 로컬 Ollama HTTP 주소가 필요합니다.") from error


def _ip_address(host: str):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    return getattr(address, "ipv4_mapped", None) or address


def _is_loopback(host: str) -> bool:
    address = _ip_address(host)
    return host == "localhost" or (address is not None and address.is_loopback)


def is_loopback_url(url: str) -> bool:
    try:
        _, host, _ = _embedding_origin(url)
    except LocalOnlyError:
        return False
    return _is_loopback(host)


def _intranet_address(host: str, port: int | None):
    address = _ip_address(host)
    addresses = [address]
    if address is None:
        try:
            records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            return None
        addresses = [_ip_address(record[4][0]) for record in records]
    if addresses and all(
        address is not None and (
            address.is_loopback or any(address in network for network in _PRIVATE_NETWORKS)
        ) for address in addresses
    ):
        return addresses[0]
    return None


def check_embedding_url(url: str, *, allow_nonlocal: bool = False) -> str:
    parts, host, port = _embedding_origin(url)
    if (host == "ollama.com" or host.endswith(".ollama.com")
            or not (_is_loopback(host) or (allow_nonlocal and _intranet_address(host, port) is not None))):
        raise LocalOnlyError("Ollama는 루프백 주소 또는 허용된 사설망 주소를 사용해야 합니다.")
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def _ollama_request(base_url: str, route: str):
    url = httpx.URL(f"{base_url}{route}")
    if _is_loopback(url.host):
        return url, {}
    # Connect to a vetted DNS answer while keeping the configured name for HTTP and TLS.
    address = _intranet_address(url.host, url.port)
    if address is None:
        raise LocalOnlyError("Ollama 호스트가 사설망 주소로 확인되지 않습니다.")
    if _ip_address(url.host) is not None:
        return url, {}
    return url.copy_with(host=str(address)), {
        "headers": {"Host": url.netloc.decode("ascii")},
        "extensions": {"sni_hostname": url.host},
    }


def _check_local_model(model: str) -> str:
    model = model.strip()
    tag = model.casefold().rsplit("/", 1)[-1].partition(":")[2]
    if tag == "cloud" or tag.endswith("-cloud"):
        raise LocalOnlyError("Ollama 클라우드 모델은 로컬 검색에 사용할 수 없습니다.")
    return model


def _require_local_ollama_model(client, endpoint, request_options, model) -> dict:
    _check_local_model(model)
    # Use the same pinned address as the request that will carry text.
    show_url = endpoint.copy_with(raw_path=endpoint.raw_path.rsplit(b"/", 1)[0] + b"/show")
    try:
        response = client.post(show_url, json={"model": model}, **request_options)
        response.raise_for_status()
        model_data = response.json()
        if not isinstance(model_data, dict) or model_data.get("error"):
            raise ValueError
        metadata = (model_data, model_data.get("model_info"), model_data.get("details"))
        if any(item is not None and not isinstance(item, dict) for item in metadata):
            raise ValueError
    except (httpx.HTTPError, ValueError) as error:
        raise LocalOnlyError("Ollama /api/show에서 로컬 모델을 확인하지 못했습니다.") from error
    if any("remote_host" in item or "remote_model" in item for item in metadata if item is not None):
        raise LocalOnlyError("Ollama 클라우드 모델은 로컬 검색에 사용할 수 없습니다.")
    return model_data


def _canonical_model_name(name: str) -> str:
    parts = name.strip().casefold().split("/")
    if ":" not in parts[-1]:
        parts[-1] += ":latest"
    if len(parts) == 1:
        parts.insert(0, "library")
    if len(parts) == 2:
        parts.insert(0, "registry.ollama.ai")
    return "/".join(parts)


def _local_ollama_model_identity(client, endpoint, request_options, model) -> str:
    model_data = _require_local_ollama_model(client, endpoint, request_options, model)
    tags_url = endpoint.copy_with(raw_path=endpoint.raw_path.rsplit(b"/", 1)[0] + b"/tags")
    try:
        response = client.get(tags_url, **request_options)
        response.raise_for_status()
        models = response.json()["models"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        models = []
    model_name = _canonical_model_name(model)
    if isinstance(models, list):
        for entry in models:
            if not isinstance(entry, dict):
                continue
            names = (entry.get("name"), entry.get("model"))
            digest = entry.get("digest")
            if isinstance(digest, str) and digest.strip() and any(
                isinstance(name, str) and _canonical_model_name(name) == model_name for name in names
            ):
                return f"digest:{digest.strip()}"

    weights = {key: model_data[key] for key in ("model_info", "details") if model_data.get(key)}
    modelfile = model_data.get("modelfile")
    if isinstance(modelfile, str):
        sources = []
        for line in modelfile.splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) == 2 and fields[0].upper() in {"FROM", "ADAPTER"}:
                sources.append((fields[0].upper(), fields[1].strip()))
        if sources:
            weights["sources"] = sources
    if not weights:
        raise LocalOnlyError("Ollama 로컬 모델의 식별 정보를 확인하지 못했습니다.")
    return "show:sha256:" + _sha256(json.dumps(weights, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def _recheck_ollama_model(client, endpoint, request_options, model, expected_identity):
    if _local_ollama_model_identity(client, endpoint, request_options, model) != expected_identity:
        raise LocalOnlyError("요청 중 Ollama 로컬 모델이 변경되었습니다.")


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
        for identity, indices in groups.items():
            stem = _sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8"))
            vector_path = self.directory / f"{stem}.npy"
            metadata_path = self.directory / f"{stem}.json"
            lock = _cache_lock(vector_path)
            with lock:
                cached = self._load(vector_path, metadata_path, model, model_identity)
            texts = [chunks[index]["search_text"] for index in indices]
            hashes = [_sha256(value.encode("utf-8")) for value in texts]
            texts_by_hash = dict(zip(hashes, texts))
            missing = [digest for digest in texts_by_hash if digest not in cached]
            if missing:
                vectors = _embed_index_texts(embedder, [texts_by_hash[digest] for digest in missing], model_identity)
                with lock:
                    # Reload after embedding to include rows written by other retrievers.
                    latest = self._load(vector_path, metadata_path, model, model_identity)
                    cached.update(latest)
                    cached.update(zip(missing, vectors))
                    self._save(vector_path, metadata_path, identity, model, model_identity, cached)
            for index, digest in zip(indices, hashes):
                result[index] = cached[digest]
        return _embedding_matrix(result, len(chunks))

    @staticmethod
    def _load(vector_path, metadata_path, model, model_identity):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (metadata.get("format_version") != _CACHE_FORMAT_VERSION
                    or metadata["embed_model"] != model or metadata["embed_model_identity"] != model_identity):
                return {}
            vector_bytes = vector_path.read_bytes()
            if _sha256(vector_bytes) != metadata["vectors_sha256"]:
                return {}
            hashes = metadata["chunk_content_sha256"]
            vectors = _embedding_matrix(np.load(BytesIO(vector_bytes), allow_pickle=False), len(hashes))
            return dict(zip(hashes, vectors))
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, EmbeddingError):
            return {}

    def _save(self, vector_path, metadata_path, identity, model, model_identity, cached):
        vectors = _embedding_matrix(list(cached.values()), len(cached))
        stream = BytesIO()
        np.save(stream, vectors, allow_pickle=False)
        vector_bytes = stream.getvalue()
        metadata = {
            "format_version": _CACHE_FORMAT_VERSION,
            "doc_id": identity[0], "version_sha256": identity[1], "embed_model": model,
            "embed_model_identity": model_identity,
            "chunk_content_sha256": list(cached), "vectors_sha256": _sha256(vector_bytes),
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        _atomic_write(vector_path, vector_bytes)
        # The digest makes mismatched files from interrupted writes or concurrent writers a cache miss.
        _atomic_write(metadata_path, json.dumps(metadata, ensure_ascii=False).encode("utf-8"))


class DenseRetriever:
    mode = "dense"

    def __init__(
        self, chunks: list[dict], embedder: Embedder, *, cache: EmbeddingCache | None = None,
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
        self.indexed_scope = indexed_scope
        self.embed_model = embedder.model
        self._embedder = embedder
        self._cache = cache
        self._vectors = None
        self._index_model_identity = None
        self._index_lock = Lock()
        snapshot = [self.embed_model, [(c["chunk_id"], c["search_text"]) for c in self.chunks]]
        self._index_digest = _sha256(json.dumps(snapshot, ensure_ascii=False).encode("utf-8"))

    def _index_snapshot(self, model_identity: str | None = None) -> tuple[np.ndarray, str]:
        with self._index_lock:
            if self._vectors is None or self._index_model_identity != model_identity:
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
            return self._vectors, self._index_ref(self._index_model_identity)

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
        if isinstance(self._embedder, OllamaEmbeddingClient):
            # Reuse only corpus vectors verified for the model that embedded this query.
            query_vectors, model_identity = self._embedder._embed([question])
            vectors, index_ref = self._index_snapshot(model_identity)
        else:
            vectors, index_ref = self._index_snapshot()
            query_vectors = self._embedder.embed([question])
        query = _embedding_matrix(query_vectors, 1)[0]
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
        digest = self._index_digest
        if model_identity is not None:
            digest = _sha256(f"{digest}:{model_identity}".encode("utf-8"))
        return f"dense:{self.embed_model}:sha256:{digest}"
