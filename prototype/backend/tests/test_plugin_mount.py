"""관계 지도 플러그인이 실제 앱에 마운트되는지, 꺼졌을 때 지도 요청이 막히는지 확인한다."""

from __future__ import annotations

from fastapi.testclient import TestClient
from ollama_fake import BASE

from reportanchor.app import create_app
from reportanchor.config import Settings


def _client(tmp_path, *, with_spa: bool = False) -> TestClient:
    dist = tmp_path / "dist"
    if with_spa:
        dist.mkdir()
        (dist / "index.html").write_text("<!doctype html><title>RA</title>", encoding="utf-8")
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=dist, autodetect_model=False)
    return TestClient(create_app(settings), base_url=BASE)


def test_chunk_graph_mounted_and_enabled_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("REPORTANCHOR_PLUGIN_CHUNK_GRAPH", raising=False)
    with _client(tmp_path, with_spa=True) as c:
        assert c.get("/api/plugins/chunk-graph/status").json()["enabled"] is True
        # SPA catch-all보다 먼저 등록돼야 JSON이 온다.
        graph = c.get("/api/plugins/chunk-graph")
        assert graph.status_code == 200 and graph.headers["content-type"].startswith("application/json")
        body = graph.json()
        assert body["nodes"] == [] and body["edges"] == []


def test_chunk_graph_disabled_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("REPORTANCHOR_PLUGIN_CHUNK_GRAPH", "false")
    with _client(tmp_path) as c:
        assert c.get("/api/plugins/chunk-graph/status").json()["enabled"] is False
        assert c.get("/api/plugins/chunk-graph").status_code in (403, 404)


def test_chunk_graph_rejects_oversized_max_nodes(tmp_path, monkeypatch):
    monkeypatch.delenv("REPORTANCHOR_PLUGIN_CHUNK_GRAPH", raising=False)
    with _client(tmp_path) as c:
        assert c.get("/api/plugins/chunk-graph", params={"max_nodes": 100000}).status_code == 422
