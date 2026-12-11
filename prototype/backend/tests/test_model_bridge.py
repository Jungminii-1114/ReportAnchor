from __future__ import annotations

import json
from urllib.error import HTTPError, URLError

import httpx
import pytest

from reportanchor.config import CLOUD_BASE_URL, LOCAL_BASE_URL, Settings
from reportanchor.llm import ModelConfig, ModelError, ModelManager
from reportanchor.model_bridge import ManagedChatClient
from reportanchor.store import Store

MESSAGES = [{"role": "user", "content": "T-03 두 수치를 비교해 주세요."}]
FORMAT = {"type": "object", "required": ["difference"]}
KEY = "mock-key-not-for-the-chat-client"


@pytest.fixture
def model_manager(tmp_path):
    settings = Settings(data_dir=tmp_path, api_key=KEY, allow_cloud=True, llm_timeout=123, autodetect_model=False)
    store = Store(settings.db_path)
    store.init()
    def unexpected_request(request):
        pytest.fail("Unexpected chat request")

    return ModelManager(settings, store, httpx.MockTransport(unexpected_request))


def test_managed_chat_local_and_cloud_payloads_and_per_call_timeout(model_manager):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"message": {"content": '{"difference": 10}'}})

    model_manager.transport = httpx.MockTransport(respond)
    local_cfg = model_manager.set("local", "mock-local", None)
    local = ManagedChatClient(model_manager, num_ctx=4096, timeout=7.5)
    cloud = ManagedChatClient(model_manager, ModelConfig("cloud", CLOUD_BASE_URL, "mock-cloud"), num_ctx=8192)

    assert (local.provider, local.model, local.base_url, local.timeout, local.num_ctx, local.think) == (
        "local", "mock-local", LOCAL_BASE_URL, 7.5, 4096, False,
    )
    assert local.api_key is None and cloud.api_key == "managed"
    assert local.chat(MESSAGES, response_format=FORMAT) == '{"difference": 10}'
    assert cloud.chat(MESSAGES, response_format=FORMAT) == '{"difference": 10}'
    model_manager.chat(MESSAGES, json_mode=False, response_format="json", cfg=local_cfg)
    model_manager.chat(MESSAGES, json_mode=False, cfg=local_cfg)

    local_request, cloud_request, explicit_json, no_format = requests
    local_body, cloud_body = (json.loads(req.content) for req in (local_request, cloud_request))
    assert local_body["format"] == FORMAT and local_body["options"]["num_ctx"] == 4096
    assert "authorization" not in local_request.headers
    assert "format" not in cloud_body and "num_ctx" not in cloud_body and "options" not in cloud_body
    assert cloud_body["messages"] == MESSAGES and cloud_body["model"] == "mock-cloud"
    assert cloud_request.headers["authorization"] == f"Bearer {KEY}"
    assert set(local_request.extensions["timeout"].values()) == {7.5}
    assert set(cloud_request.extensions["timeout"].values()) == {60.0}
    assert set(explicit_json.extensions["timeout"].values()) == {123}
    assert json.loads(explicit_json.content)["format"] == "json"
    assert "format" not in json.loads(no_format.content)
    local.chat(MESSAGES)  # v2 OllamaClient와 같이 response_format 생략 시 format 미전송(금붕어 P1-06)
    assert "format" not in json.loads(requests[-1].content)
    model_manager.settings.api_key = None
    assert cloud.api_key is None


@pytest.mark.parametrize("value", [511, True, 512.0, "1024"])
def test_local_num_ctx_requires_integer_of_at_least_512(model_manager, value):
    cfg = ModelConfig("local", LOCAL_BASE_URL, "mock")
    with pytest.raises(ValueError, match="num_ctx"):
        ManagedChatClient(model_manager, cfg, num_ctx=value).chat(MESSAGES)


@pytest.mark.parametrize(("code", "status_code", "expected", "detail"), [
    ("timeout", None, TimeoutError, None),
    ("unreachable", None, URLError, "unreachable"),
    ("rate_limited", 429, HTTPError, 429),
    ("auth", 403, HTTPError, 401),
    ("blocked", None, HTTPError, 403),
    ("disabled", None, HTTPError, 403),
    ("http_error", 503, HTTPError, 503),
    ("http_error", None, HTTPError, 502),
    ("bad_json", None, ValueError, "bad_json"),
    ("bad_schema", None, ValueError, "bad_schema"),
    ("bad_response", None, ValueError, "bad_response"),
    ("bad_route", None, ValueError, "bad_route"),
    ("bad_chat_reply", None, ValueError, "bad_chat_reply"),
])
def test_managed_chat_maps_safe_errors(model_manager, monkeypatch, code, status_code, expected, detail):
    def fail(*args, **kwargs):
        raise ModelError(code, f"upstream response body {KEY}", status_code)

    monkeypatch.setattr(model_manager, "chat", fail)
    client = ManagedChatClient(model_manager, ModelConfig("cloud", f"{CLOUD_BASE_URL}/", "mock"))
    with pytest.raises(expected) as exc:
        client.chat(MESSAGES)
    error = exc.value
    assert type(error) is expected and error.__suppress_context__ is True
    assert KEY not in str(error) and "upstream response body" not in str(error)
    if isinstance(error, HTTPError):
        assert (error.url, error.code, error.msg, error.hdrs) == (CLOUD_BASE_URL, detail, code, None)
    elif isinstance(error, URLError):
        assert error.reason == detail
    else:
        assert error.args == (() if detail is None else (detail,))


@pytest.mark.parametrize(("status", "code"), [(401, "auth"), (403, "auth"), (429, "rate_limited"), (503, "http_error")])
def test_manager_retains_original_http_status(model_manager, status, code):
    model_manager.transport = httpx.MockTransport(lambda request: httpx.Response(status, text=KEY))
    with pytest.raises(ModelError) as exc:
        model_manager.chat(MESSAGES, cfg=ModelConfig("cloud", CLOUD_BASE_URL, "mock"))
    assert (exc.value.code, exc.value.status_code) == (code, status)
    assert KEY not in str(exc.value)


def test_cloud_requires_explicit_selection_and_development_opt_in(tmp_path):
    store = Store(tmp_path / "models.db")
    store.init()
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"models": [{"name": "remote:latest", "remote_host": "ollama.com"},
                                                   {"name": "gemma4:cloud"}]})

    settings = Settings(data_dir=tmp_path, api_key=KEY, allow_cloud=True)
    manager = ModelManager(settings, store, httpx.MockTransport(handler))
    manager.initialize()
    assert manager.get() == ModelConfig("local", LOCAL_BASE_URL, "")
    assert calls == ["/api/tags"]
    manager.set("cloud", "mock-cloud", None)
    manager.initialize()
    assert manager.get().provider == "cloud"
    settings.allow_cloud = False
    manager.initialize()
    assert manager.get().provider == "local"
    with pytest.raises(PermissionError):
        manager.set("cloud", "mock-cloud", None)
    with pytest.raises(PermissionError):
        manager.set("local", "gemma4:cloud", None)
    with pytest.raises(PermissionError):
        manager.set("local", "mock-cloud", CLOUD_BASE_URL)
    with pytest.raises(ModelError, match="실행 모드"):
        manager.chat(MESSAGES, cfg=ModelConfig("local", LOCAL_BASE_URL, "gpt-oss:120b-cloud"))
    assert calls == ["/api/tags", "/api/tags"]


def test_embedding_only_models_are_never_offered_or_autodetected(tmp_path):
    store = Store(tmp_path / "models.db")
    store.init()
    models = [{"name": "embed:latest", "capabilities": ["embedding"]},
              {"name": "chat:latest", "capabilities": ["completion", "tools"]}, {"name": "legacy:latest"}]
    manager = ModelManager(Settings(data_dir=tmp_path), store,
                           httpx.MockTransport(lambda request: httpx.Response(200, json={"models": models})))
    manager.initialize()
    assert manager.get().model == "chat:latest"
    assert manager.model_choices("local", None)["models"] == ["chat:latest", "legacy:latest"]
