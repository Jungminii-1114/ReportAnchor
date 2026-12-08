
import httpx
from fastapi.testclient import TestClient

from ollama_fake import BASE
from reportanchor.app import create_app
from reportanchor.config import CLOUD_BASE_URL, LOCAL_BASE_URL, Settings
from reportanchor.credentials import CredentialVault

TOKEN = "stored-connection-canary"
BAD_TOKEN = "invalid-connection-canary"


def test_remembers_each_provider_and_recovers_cloud_credentials_after_restart(tmp_path, monkeypatch):
    stored = {}
    sent = []
    monkeypatch.setattr(CredentialVault, "read", lambda self: stored.get("key"))

    def update(_self, value):
        stored["key"] = value

    monkeypatch.setattr(CredentialVault, "update", update)

    def fake(request):
        sent.append(request)
        if request.headers.get("Authorization") == f"Bearer {BAD_TOKEN}":
            return httpx.Response(401)
        return httpx.Response(200, json={"message": {"content": "OK"}})

    settings = Settings(data_dir=tmp_path, allow_cloud=True, autodetect_model=False)
    transport = httpx.MockTransport(fake)
    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as client:
        model = client.post("/api/model", json={"provider": "local", "model": "qwen3:8b"}).json()
        assert model["model"] == "qwen3:8b"
        saved = client.post("/api/model/cloud-key", json={"api_key": TOKEN})
        assert saved.status_code == 200 and saved.json()["credential_source"] == "system"
        assert TOKEN not in saved.text
        assert sent[-1].url == CLOUD_BASE_URL + "/api/chat"
        assert b"Reply OK." in sent[-1].content
        bad = client.post("/api/model/cloud-key", json={"api_key": BAD_TOKEN})
        assert bad.status_code == 400 and BAD_TOKEN not in bad.text
        assert stored["key"] == TOKEN
        assert client.post("/api/model", json={"provider": "cloud", "model": "deepseek-v4.1-flash"}).status_code == 200

    assert TOKEN.encode() not in settings.db_path.read_bytes()
    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as client:
        assert client.get("/api/health").json()["ollama_mode"] == "cloud"
        connections = client.get("/api/model/connections").json()
        assert connections["profiles"]["local"]["model"] == "qwen3:8b"
        assert connections["profiles"]["cloud"]["model"] == "deepseek-v4.1-flash"
        assert connections["credential_source"] == "system"
        assert client.post("/api/model", json={"provider": "cloud", "model": "deepseek-v4.1-flash",
                                               "base_url": LOCAL_BASE_URL}).status_code == 400
        assert client.post("/api/model/cloud-key", json={"api_key": None}).json()["credential_source"] is None
        assert client.get("/api/health").json()["model_configured"] is False
        assert client.get("/api/model/connections").json()["profiles"]["local"]["model"] == "qwen3:8b"


def test_operator_cloud_setting_still_applies(tmp_path, monkeypatch):
    def unexpected(_self, _value):
        raise AssertionError("The disabled cloud route wrote to the vault.")

    monkeypatch.setattr(CredentialVault, "update", unexpected)
    settings = Settings(data_dir=tmp_path, autodetect_model=False)
    with TestClient(create_app(settings), base_url=BASE) as client:
        assert client.get("/api/model/connections").json()["cloud_allowed"] is False
        assert client.post("/api/model/cloud-key", json={"api_key": TOKEN}).status_code == 400
        assert client.post("/api/model/cloud-key", json={}).status_code == 422
