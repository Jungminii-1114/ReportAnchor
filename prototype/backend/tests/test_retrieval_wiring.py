"""Settings와 Workspace 사이의 검색 구성 연결을 실제 Ollama 없이 검사한다."""

from unittest.mock import Mock

import httpx
import pytest
import numpy as np
from fastapi.testclient import TestClient
from ollama_fake import BASE, make_pdf, run_query, wait_job

from rag.retrieval import dense, reranker
from rag.retrieval.bm25 import BM25Retriever
from reportanchor.app import create_app
from reportanchor.config import Settings


def no_chat(request):
    raise AssertionError(f"Unexpected model request: {request.url}")


class FakeEmbedder:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return np.ones((len(texts), 1), dtype=np.float32)


def test_hybrid_settings_build_workspace_retriever_with_configured_embedder_and_reranker(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path, autodetect_model=False, retrieval_mode="hybrid", embed_model="embed-test",
                        embed_base_url="http://localhost:11435", embed_timeout=12.0, embed_allow_nonlocal=True,
                        reranker_mode="none", reranker_model="rerank-test", rerank_timeout=7.0)
    embedder = FakeEmbedder(settings.embed_model)
    constructor = Mock(return_value=embedder)
    build_reranker = Mock(wraps=reranker.build_reranker)

    class FakeOllamaEmbeddingClient:
        def __new__(cls, **kwargs):
            return constructor(**kwargs)

    monkeypatch.setattr(dense, "OllamaEmbeddingClient", FakeOllamaEmbeddingClient)
    monkeypatch.setattr(reranker, "build_reranker", build_reranker)

    app = create_app(settings, ollama_transport=httpx.MockTransport(no_chat))
    with TestClient(app, base_url=BASE) as client:
        response = client.post("/api/documents/upload", files={"file": ("budget.pdf", make_pdf(), "application/pdf")})
        assert response.status_code == 202, response.text
        document = wait_job(client, response.json()["job_id"], timeout=10)["result"]
        ids = [document["document_id"]]
        review = run_query(client, question="경상운영비", mode="search", document_ids=ids)
        assert review["thread_status"] == "complete"
        workspace = app.state.ra.rag.workspace
        _, retriever, _, _, _ = workspace._inputs(ids)
        assert not isinstance(retriever, BM25Retriever)
        assert retriever.mode == "hybrid" and retriever.dense.embed_model == settings.embed_model
        assert retriever.reranker.mode == settings.reranker_mode
        assert embedder.calls
        # 벡터는 대화 DB와 분리된 data_dir/vectors/vectors.db에 저장된다.
        assert settings.vector_db_path == tmp_path / "vectors" / "vectors.db"
        assert workspace.vector_db_path == settings.vector_db_path
        assert settings.vector_db_path.exists() and settings.db_path.exists()
        assert settings.vector_db_path != settings.db_path
        assert not (workspace.directory / "embeddings").exists()

    constructor.assert_called_once_with(base_url=settings.embed_base_url, model=settings.embed_model,
                                        timeout=settings.embed_timeout, allow_nonlocal=settings.embed_allow_nonlocal)
    build_reranker.assert_called_once_with(settings.reranker_mode, base_url=settings.embed_base_url,
        model=settings.reranker_model, timeout=settings.rerank_timeout, allow_nonlocal=settings.embed_allow_nonlocal)


def test_disallowed_embedding_url_falls_back_to_bm25_at_startup(tmp_path):
    settings = Settings(data_dir=tmp_path, autodetect_model=False, retrieval_mode="hybrid",
                        embed_base_url="https://ollama.com", embed_allow_nonlocal=True)
    app = create_app(settings, ollama_transport=httpx.MockTransport(no_chat))
    with TestClient(app, base_url=BASE) as client:
        health = client.get("/api/health").json()
        assert health["ok"] is True
        assert health["retrieval_mode"] == "bm25"
        assert "루프백" in health["retrieval_fallback_reason"]
        workspace = app.state.ra.rag.workspace
        assert workspace.retrieval_mode == "bm25"
        assert workspace.embedder is None and workspace.reranker is None


class FailingEmbedder(FakeEmbedder):
    def embed(self, texts):
        self.calls.append(texts)
        raise dense.EmbeddingError("embedding offline")


@pytest.mark.parametrize("mode", ["hybrid", "dense", "bm25"])
def test_dense_fallback_notice_appears_only_when_dense_was_configured(tmp_path, monkeypatch, mode):
    settings = Settings(data_dir=tmp_path, autodetect_model=False, retrieval_mode=mode, reranker_mode="none")
    embedder = FailingEmbedder(settings.embed_model)

    class FakeOllamaEmbeddingClient:
        def __new__(cls, **kwargs):
            return embedder

    monkeypatch.setattr(dense, "OllamaEmbeddingClient", FakeOllamaEmbeddingClient)
    app = create_app(settings, ollama_transport=httpx.MockTransport(no_chat))
    with TestClient(app, base_url=BASE) as client:
        response = client.post("/api/documents/upload", files={"file": ("budget.pdf", make_pdf(), "application/pdf")})
        assert response.status_code == 202, response.text
        document = wait_job(client, response.json()["job_id"], timeout=10)["result"]
        review = run_query(client, question="경상운영비", mode="search", document_ids=[document["document_id"]])
        assert review["thread_status"] == "complete"
        notices = [notice for notice in review["answer"]["notices"] if notice["code"] == "dense_fallback"]
        if mode == "bm25":
            assert notices == [] and embedder.calls == []
        else:
            assert embedder.calls
            assert notices == [{"code": "dense_fallback",
                                "text": "로컬 임베딩을 사용할 수 없어 단어 검색(BM25)으로 조회했습니다."}]


def test_startup_embedding_rejection_still_reports_bm25_fallback(tmp_path, monkeypatch):
    class Rejected:
        def __new__(cls, **kwargs):
            raise dense.LocalOnlyError("임베딩 주소가 로컬이 아닙니다.")

    monkeypatch.setattr(dense, "OllamaEmbeddingClient", Rejected)
    settings = Settings(data_dir=tmp_path, autodetect_model=False, retrieval_mode="hybrid", reranker_mode="none")
    app = create_app(settings, ollama_transport=httpx.MockTransport(no_chat))
    with TestClient(app, base_url=BASE) as client:
        assert app.state.ra.rag.workspace.retrieval_mode == "bm25"
        response = client.post("/api/documents/upload", files={"file": ("budget.pdf", make_pdf(), "application/pdf")})
        document = wait_job(client, response.json()["job_id"], timeout=10)["result"]
        review = run_query(client, question="경상운영비", mode="search", document_ids=[document["document_id"]])
        assert "dense_fallback" in [notice["code"] for notice in review["answer"]["notices"]]
