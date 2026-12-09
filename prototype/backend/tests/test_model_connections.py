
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


import pytest  # noqa: E402

from reportanchor.credentials import ACCOUNT, SERVICE, CredentialError  # noqa: E402


@pytest.mark.parametrize(("status", "body", "expected_status", "text"), [
    (404, {"error": "model not found"}, 409, "확인용 모델(deepseek-v4.1-flash)을 찾지 못해"),
    (502, None, 503, "서버가 응답하지 못했어요(HTTP 502)"),
    (200, {"unexpected": True}, 503, "응답을 해석하지 못해"),
    (429, None, 429, "요청 한도"),
])
def test_key_check_failures_say_why_and_leave_the_vault_alone(tmp_path, monkeypatch, status, body, expected_status,
                                                             text):
    def unexpected(_self, _value):
        raise AssertionError("A key that was not verified reached the vault.")

    monkeypatch.setattr(CredentialVault, "read", lambda self: None)
    monkeypatch.setattr(CredentialVault, "update", unexpected)
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=body) if body is not None
                                    else httpx.Response(status))
    settings = Settings(data_dir=tmp_path, allow_cloud=True, autodetect_model=False)
    with TestClient(create_app(settings, ollama_transport=transport), base_url=BASE) as client:
        response = client.post("/api/model/cloud-key", json={"api_key": TOKEN})
        assert response.status_code == expected_status
        assert text in response.json()["detail"] and TOKEN not in response.text
        assert client.get("/api/model/connections").json()["credential_source"] is None


def test_vault_uses_the_real_keyring_api_with_a_supported_backend(monkeypatch):
    keyring = pytest.importorskip("keyring")
    from keyring.backend import KeyringBackend
    from keyring.backends import fail

    class Memory(KeyringBackend):  # 실제 키체인 대신 같은 API를 따르는 메모리 저장소
        priority = 1

        def __init__(self):
            super().__init__()
            self.items = {}

        def get_password(self, service, username):
            return self.items.get((service, username))

        def set_password(self, service, username, password):
            self.items[(service, username)] = password

        def delete_password(self, service, username):
            del self.items[(service, username)]

    previous = keyring.get_keyring()
    memory = Memory()
    try:
        keyring.set_keyring(memory)
        vault = CredentialVault()
        assert vault.read() is None
        vault.update(TOKEN)
        assert memory.items == {(SERVICE, ACCOUNT): TOKEN} and vault.read() == TOKEN
        vault.update(None)
        vault.update(None)  # 지울 키가 없어도 오류가 아니다
        assert memory.items == {} and vault.read() is None
        keyring.set_keyring(fail.Keyring())  # 우선순위 0: 쓸 수 있는 저장소가 없는 환경
        with pytest.raises(CredentialError):
            vault.read()
        with pytest.raises(CredentialError):
            vault.update(TOKEN)
    finally:
        keyring.set_keyring(previous)


def test_environment_key_wins_over_a_key_saved_in_the_settings_dialog(tmp_path, monkeypatch):
    stored = {"key": TOKEN}
    sent = []
    monkeypatch.setattr(CredentialVault, "read", lambda self: stored.get("key"))
    monkeypatch.setattr(CredentialVault, "update", lambda self, value: stored.update(key=value))

    def fake(request):
        sent.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "OK"}, "done": True})

    env_key = "environment-connection-canary"
    settings = Settings(data_dir=tmp_path, allow_cloud=True, autodetect_model=False, api_key=env_key)
    with TestClient(create_app(settings, ollama_transport=httpx.MockTransport(fake)), base_url=BASE) as client:
        connections = client.get("/api/model/connections").json()
        # .env에서 키를 바꿨는데 예전에 저장한 키가 쓰이면 안 된다.
        assert connections["credential_source"] == "environment" and connections["saved_key"] is True
        manager = client.app.state.ra.models
        assert manager.cloud_key() == env_key
        # 저장한 키를 지워도 환경 변수 키로 계속 연결된다.
        cleared = client.post("/api/model/cloud-key", json={"api_key": None}).json()
        assert cleared["credential_source"] == "environment" and cleared["saved_key"] is False
        assert stored["key"] is None and manager.cloud_key() == env_key
        assert env_key not in client.get("/api/model/connections").text
