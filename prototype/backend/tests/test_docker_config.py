"""Offline checks for the Docker image, Compose and the local FastAPI routes."""

import json
from pathlib import Path
import re
import shlex
import socket

import httpx
from fastapi.testclient import TestClient

from reportanchor.app import create_app
from reportanchor.config import Settings
from reportanchor.plugins import chunk_graph

try:
    import yaml
except ImportError:
    yaml = None


ROOT = Path(__file__).resolve().parents[3]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8").replace("\\\n", " ")
COMPOSE = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
IGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8")
ENV_LINES = re.findall(r"(?m)^ENV (.+)", DOCKERFILE)
IMAGE_ENV = dict(item.split("=", 1) for line in ENV_LINES for item in shlex.split(line))


def test_multistage_runtime_and_frontend():
    frontend, runtime = DOCKERFILE.split("FROM python:3.13-slim")
    assert "FROM node:20-slim AS frontend" in frontend
    assert "COPY prototype/frontend/" in frontend
    assert "npm ci && npm run build" in frontend
    assert "pip install --no-cache-dir" in runtime
    assert "--group rag --group api" in runtime
    assert "COPY --from=frontend /app/prototype/frontend/dist ./prototype/frontend/dist" in runtime
    for source in ("rag/", "prototype/backend/", "pdf_extract.py", "rag_data.py", "scripts/run_rag_demo.py",
                   "scripts/ingest_uploaded_pdf.py", "scripts/render_rag_preview.py"):
        assert source in runtime
        assert (ROOT / source).exists()
    assert "install -d -o reportanchor -g reportanchor /data" in runtime
    assert re.findall(r"(?m)^USER (.+)$", runtime) == ["reportanchor"]
    assert "EXPOSE 8765" in runtime
    command = json.loads(re.search(r"(?m)^CMD (.+)", runtime)[1])
    assert command == ["python", "-m", "uvicorn", "reportanchor.app:create_app", "--factory",
                       "--host", "0.0.0.0", "--port", "8765"]


def test_image_defaults_and_health_route(tmp_path, monkeypatch):
    assert IMAGE_ENV["REPORTANCHOR_ALLOW_CLOUD"] == "0"
    assert IMAGE_ENV["REPORTANCHOR_RETRIEVAL_MODE"] == "bm25"
    assert IMAGE_ENV["REPORTANCHOR_DATA_DIR"] == "/data"
    assert IMAGE_ENV["REPORTANCHOR_PORT"] == "8765"
    assert IMAGE_ENV["REPORTANCHOR_PLUGIN_CHUNK_GRAPH"] == "1"
    probe = json.loads(re.search(r"(?m)^HEALTHCHECK .+ CMD (.+)", DOCKERFILE)[1])
    assert probe[:2] == ["python", "-c"]
    assert "urllib.request.urlopen" in probe[2]
    assert "http://127.0.0.1:8765/api/health" in probe[2]

    for name, value in IMAGE_ENV.items():
        monkeypatch.setenv(name, value)
    settings = Settings.from_env()
    assert settings.data_dir == Path("/data")
    assert not settings.allow_cloud and settings.retrieval_mode == "bm25"
    settings.data_dir = tmp_path
    settings.autodetect_model = False
    with TestClient(create_app(settings), base_url="http://127.0.0.1:8765") as client:
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["ok"] is True


def test_compose_services_and_defaults():
    port = "127.0.0.1:${REPORTANCHOR_PORT:-8765}:8765"
    app, ollama = COMPOSE.split("\n  ollama:\n")
    assert "build: ." in app
    assert port in app
    assert "reportanchor_data:/data" in app
    assert "host.docker.internal:host-gateway" in app
    assert "with-ollama" in ollama and "profiles:" in ollama
    assert "ollama_data:/root/.ollama" in ollama
    defaults = {
        "REPORTANCHOR_PORT": "8765",
        "REPORTANCHOR_ALLOW_CLOUD": "0",
        "REPORTANCHOR_RETRIEVAL_MODE": "bm25",
        "REPORTANCHOR_PLUGIN_CHUNK_GRAPH": "1",
        "REPORTANCHOR_EMBED_MODEL": "bge-m3:latest",
        "REPORTANCHOR_EMBED_BASE_URL": "http://host.docker.internal:11434",
        "REPORTANCHOR_EMBED_ALLOW_NONLOCAL": "0",
        "REPORTANCHOR_ALLOWED_OLLAMA_HOSTS": "http://host.docker.internal:11434",
        "REPORTANCHOR_SYNONYM_PROFILE": "public_budget",
    }
    for name, value in defaults.items():
        assert f'{name}: "${{{name}:-{value}}}"' in app
    if yaml is not None:
        config = yaml.safe_load(COMPOSE)
        service = config["services"]["reportanchor"]
        assert service["ports"] == [port]
        assert service["volumes"] == ["reportanchor_data:/data"]
        assert service["extra_hosts"] == ["host.docker.internal:host-gateway"]
        assert "profiles" not in service
        model = config["services"]["ollama"]
        assert model["profiles"] == ["with-ollama"]
        assert model["volumes"] == ["ollama_data:/root/.ollama"]
        assert "ports" not in model
        assert set(config["volumes"]) == {"reportanchor_data", "ollama_data"}


def test_profile_server_is_selectable_from_custom_browser_port(tmp_path, monkeypatch):
    origin = "http://127.0.0.1:8876"
    server = "http://ollama:11434"

    def resolve(host, port, **kwargs):
        assert (host, port) == ("ollama", 11434)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.18.0.2", port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setenv("REPORTANCHOR_PORT", "8876")
    monkeypatch.setenv("REPORTANCHOR_ALLOWED_OLLAMA_HOSTS", server)
    monkeypatch.setenv("REPORTANCHOR_EMBED_BASE_URL", server)
    monkeypatch.setenv("REPORTANCHOR_RETRIEVAL_MODE", "hybrid")
    monkeypatch.setenv("REPORTANCHOR_EMBED_ALLOW_NONLOCAL", "1")
    monkeypatch.setenv("REPORTANCHOR_DATA_DIR", str(tmp_path))
    settings = Settings.from_env()
    settings.autodetect_model = False
    assert settings.embed_base_url == server

    def tags(request):
        assert str(request.url) == server + "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "test-model"}]})

    app = create_app(settings, ollama_transport=httpx.MockTransport(tags))
    with TestClient(app, base_url=origin, headers={"Origin": origin}) as client:
        workspace = app.state.ra.rag.workspace
        assert workspace.retrieval_mode == "hybrid"
        assert workspace.embedder.base_url == server
        choices = client.get("/api/models", params={"base_url": server})
        assert choices.json()["models"] == ["test-model"]
        model = client.post("/api/model", json={"provider": "local", "model": "test-model", "base_url": server})
        assert model.json()["enabled"] is True
        assert model.json()["base_url"] == server


def test_environment_names_have_runtime_readers():
    # PYTHONPATH is consumed by the interpreter before the backend is imported.
    names = set(IMAGE_ENV) - {"PYTHONPATH"}
    names.update(re.findall(r"\bREPORTANCHOR_\w+", DOCKERFILE + COMPOSE))
    names.update(re.findall(r"\$\{(\w+)", COMPOSE))
    names.update(re.findall(r"(?m)^ +([A-Z][A-Z0-9_]+):", COMPOSE))
    readers = set()
    for directory in (ROOT / "prototype/backend/reportanchor", ROOT / "rag"):
        for path in directory.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            readers.update(re.findall(r'(?:os\.environ\.get|os\.getenv)\("(\w+)"', source))
    assert not chunk_graph.plugin_enabled({chunk_graph.FLAG: "0"})
    readers.add(chunk_graph.FLAG)
    assert not names - readers


def test_build_context_excludes_private_and_generated_files():
    patterns = set(IGNORE.splitlines())
    assert {".git", ".venv", "**/node_modules", "**/dist", "**/*.pdf", "**/*.db", "**/*.sqlite*",
            "eval/runs", "vlm", "**/__pycache__", "*.log", ".pytest_cache", "design", "references",
            "**/.env", "**/.data"} <= patterns
    for source in ("prototype/frontend/package-lock.json", "rag/ingest/table_figure/schema/table_figure_v1.json",
                   "uv.lock", "pyproject.toml"):
        path = Path(source)
        assert (ROOT / path).is_file()
        for pattern in patterns:
            assert not any(part.match(pattern) for part in (path, *path.parents))


def test_no_embedded_secrets():
    secret = re.compile(
        r"(?i)(?:api[_-]?key|token|password|secret)\s*[:=]\s*\S+|"
        r"\b(?:sk-|ghp_|AKIA)[A-Za-z0-9_-]{16,}|BEGIN [A-Z ]*PRIVATE KEY"
    )
    for filename in ("Dockerfile", "docker-compose.yml", ".dockerignore", "docs/docker.md", "README.md"):
        assert not secret.search((ROOT / filename).read_text(encoding="utf-8")), filename
