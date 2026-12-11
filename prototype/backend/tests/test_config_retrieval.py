import pytest

from reportanchor.config import LOCAL_BASE_URL, Settings


RETRIEVAL_ENV = {
    "REPORTANCHOR_RETRIEVAL_MODE": " HYBRID ",
    "REPORTANCHOR_EMBED_MODEL": " embeddinggemma-2:270m ",
    "REPORTANCHOR_EMBED_BASE_URL": " http://localhost:11435 ",
    "REPORTANCHOR_EMBED_ALLOW_NONLOCAL": " TRUE ",
    "REPORTANCHOR_RERANKER_MODE": " CROSS_ENCODER ",
    "REPORTANCHOR_RERANKER_MODEL": " reranker ",
    "REPORTANCHOR_CONTEXT_LIMIT_TOKENS": "32000",
    "REPORTANCHOR_CONTEXT_BUFFER_RATIO": "0.25",
}


@pytest.fixture(autouse=True)
def clear_retrieval_env(monkeypatch):
    for name in RETRIEVAL_ENV:
        monkeypatch.delenv(name, raising=False)


def test_retrieval_and_context_settings_default_to_bm25(monkeypatch):
    monkeypatch.setenv("REPORTANCHOR_RERANKER_MODEL", " ")
    for settings in (Settings(), Settings.from_env()):
        assert settings.retrieval_mode == "bm25"
        assert settings.embed_model == "bge-m3:latest"
        assert settings.embed_base_url == LOCAL_BASE_URL
        assert settings.embed_allow_nonlocal is False
        assert settings.embed_timeout == 60.0
        assert settings.reranker_mode == "lexical"
        assert settings.reranker_model is None
        assert settings.rerank_timeout == 20.0
        assert settings.context_limit_tokens == 256000
        assert settings.context_buffer_ratio == 0.15
        assert settings.keep_recent_turns == 2


def test_retrieval_and_context_settings_read_env(monkeypatch):
    for name, value in RETRIEVAL_ENV.items():
        monkeypatch.setenv(name, value)

    settings = Settings.from_env()
    assert settings.retrieval_mode == "hybrid"
    assert settings.embed_model == "embeddinggemma-2:270m"
    assert settings.embed_base_url == "http://localhost:11435"
    assert settings.embed_allow_nonlocal is True
    assert settings.reranker_mode == "cross_encoder"
    assert settings.reranker_model == "reranker"
    assert settings.context_limit_tokens == 32000
    assert settings.context_buffer_ratio == 0.25


@pytest.mark.parametrize(("name", "value"), [
    ("REPORTANCHOR_RETRIEVAL_MODE", "invalid"),
    ("REPORTANCHOR_RERANKER_MODE", "invalid"),
    ("REPORTANCHOR_EMBED_ALLOW_NONLOCAL", "invalid"),
    ("REPORTANCHOR_CONTEXT_LIMIT_TOKENS", "invalid"),
    ("REPORTANCHOR_CONTEXT_LIMIT_TOKENS", "0"),
    ("REPORTANCHOR_CONTEXT_BUFFER_RATIO", "invalid"),
    ("REPORTANCHOR_CONTEXT_BUFFER_RATIO", "nan"),
    ("REPORTANCHOR_CONTEXT_BUFFER_RATIO", "-0.01"),
    ("REPORTANCHOR_CONTEXT_BUFFER_RATIO", "1"),
])
def test_retrieval_settings_reject_invalid_env_with_korean_message(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=rf"{name}.*[가-힣]"):
        Settings.from_env()
