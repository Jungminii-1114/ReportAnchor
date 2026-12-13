"""단일 AI 연결 모듈 (MVP: Ollama `/api/chat`).

- 모든 LLM 호출은 이 모듈을 거치며, 호출 직전에 허용 주소 목록(Allowlist)을 다시 검사한다.
- 구조화 출력(`format`)은 로컬 Ollama에서만 보내고, Cloud는 프롬프트 + 엄격한 JSON 검사로 처리한다
  (`origin/JM:rag/llm/ollama_client.py`와 같은 동작).
- API 키는 cloud 프로필에서만 `Authorization` 헤더로 보내고, 로그·아티팩트·응답에 남기지 않는다.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import CLOUD_BASE_URL, DEFAULT_ALLOWED_OLLAMA_HOSTS, LOCAL_BASE_URL, Settings, is_cloud_model
from .credentials import CredentialError, CredentialVault
from .store import Store


CLOUD_DEVELOPMENT_MODEL = "deepseek-v4.1-flash"


class ModelError(Exception):
    """`code`는 내부 분류, `message`는 사용자에게 보여도 안전한 문장."""

    def __init__(self, code: str, message: str, status_code: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def normalize_origin(url: str) -> str:
    """`scheme://host[:port]`로 정규화한다. 경로·쿼리·계정 정보가 있으면 거부한다."""
    p = urlsplit(url.strip())
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError("http(s) 주소가 아닙니다.")
    if p.username or p.password or p.query or p.fragment or p.path not in ("", "/"):
        raise ValueError("주소에는 scheme://host[:port]만 쓸 수 있습니다.")
    host = p.hostname.lower()
    port = p.port  # 잘못된 포트면 ValueError
    if ":" in host:
        host = f"[{host}]"
    default_port = 80 if p.scheme == "http" else 443
    return f"{p.scheme}://{host}" if port in (None, default_port) else f"{p.scheme}://{host}:{port}"


@dataclass
class ModelConfig:
    provider: str  # "local" | "cloud"
    base_url: str
    model: str


class ModelManager:
    def __init__(self, settings: Settings, store: Store, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.store = store
        self.transport = transport
        self._lock = threading.Lock()
        self._cfg = ModelConfig("local", LOCAL_BASE_URL, "")
        self._profiles: dict[str, ModelConfig] = {}
        self._saved_key: str | None = None
        self.vault = CredentialVault()
        # `think`를 거부한 (서버, 모델). 다음 호출부터 재전송 없이 1회 시도로 보낸다.
        self._think_rejected: set[tuple[str, str]] = set()
        # 스레드(=요청 작업)별 실제 HTTP 시도 수. 재전송도 예산에 포함한다.
        self._attempts = threading.local()
        allowed = set()
        for h in (*DEFAULT_ALLOWED_OLLAMA_HOSTS, *settings.extra_allowed_ollama_hosts):
            try:
                allowed.add(normalize_origin(h))
            except ValueError:
                continue
        self.allowed = frozenset(allowed)

    # ---- 설정 ----
    def is_allowed(self, base_url: str) -> bool:
        try:
            return normalize_origin(base_url) in self.allowed
        except ValueError:
            return False

    def _provider_allowed(self, provider: str, origin: str, model: str) -> bool:
        if provider == "cloud":
            return self.settings.allow_cloud and origin == CLOUD_BASE_URL
        return provider == "local" and origin != CLOUD_BASE_URL and not is_cloud_model(model)

    def get(self) -> ModelConfig:
        with self._lock:
            return ModelConfig(**asdict(self._cfg))

    def enabled(self, cfg: ModelConfig | None = None) -> bool:
        cfg = cfg or self.get()
        if not cfg.model or not self.is_allowed(cfg.base_url):
            return False
        if not self._provider_allowed(cfg.provider, normalize_origin(cfg.base_url), cfg.model):
            return False
        return cfg.provider == "local" or bool(self.cloud_key())

    def describe(self) -> dict[str, Any]:
        cfg = self.get()
        return {
            "provider": cfg.provider,
            "base_url": cfg.base_url,
            "model": cfg.model,
            "enabled": self.enabled(cfg),
            "api_key_configured": bool(self.cloud_key()),
        }

    def set(self, provider: str, model: str, base_url: str | None) -> ModelConfig:
        if provider not in ("local", "cloud"):
            raise ValueError("provider는 local 또는 cloud여야 합니다.")
        url = base_url or (LOCAL_BASE_URL if provider == "local" else CLOUD_BASE_URL)
        origin = normalize_origin(url)  # 형식 오류는 ValueError
        if origin not in self.allowed:
            raise PermissionError("허용 주소 목록(Allowlist)에 없는 AI 서버 주소입니다.")
        if not self._provider_allowed(provider, origin, model):
            raise PermissionError("로컬 서버를 선택하세요. Cloud는 공개 자료용 설정을 켜고 별도로 선택해야 합니다.")
        cfg = ModelConfig(provider, origin, model.strip())
        with self._lock:
            profiles = {**self._profiles, provider: cfg}
            self.store.put_setting("model", {**asdict(cfg), "profiles": {p: asdict(m) for p, m in profiles.items()}})
            self._profiles = profiles
            self._cfg = cfg
        return cfg

    def initialize(self) -> None:
        if self.settings.allow_cloud:
            try:
                self._saved_key = self.vault.read()
            except CredentialError:
                self._saved_key = None
        else:
            self._saved_key = None
        saved = self.store.get_setting("model") or {}
        profiles = {}
        entries = saved.get("profiles") if isinstance(saved, dict) else None
        if isinstance(entries, dict):
            for entry in entries.values():
                if cfg := self._read_config(entry):
                    profiles[cfg.provider] = cfg
        cfg = self._read_config(saved)
        if cfg is not None:
            profiles[cfg.provider] = cfg
        if cfg is None or (cfg.provider == "cloud" and (not self.settings.allow_cloud or not self.cloud_key())):
            cfg = profiles.get("local")
            if cfg is None or not cfg.model:
                local_model = self._probe_local() if self.settings.autodetect_model else None
                name = local_model or self.settings.local_model or ""
                cfg = ModelConfig("local", LOCAL_BASE_URL, name if not is_cloud_model(name) else "")
        profiles[cfg.provider] = cfg
        with self._lock:
            self._cfg = cfg
            self._profiles = profiles

    def _read_config(self, saved: Any) -> ModelConfig | None:
        if not isinstance(saved, dict):
            return None
        try:
            cfg = ModelConfig(str(saved["provider"]), normalize_origin(str(saved["base_url"])), str(saved["model"]))
        except (KeyError, ValueError):
            return None
        known_profile = (cfg.base_url == CLOUD_BASE_URL if cfg.provider == "cloud"
                         else self._provider_allowed(cfg.provider, cfg.base_url, cfg.model))
        return cfg if cfg.base_url in self.allowed and known_profile else None

    def cloud_key(self) -> str | None:
        # 서버 환경 변수(.env 포함)가 우선이다. 운영자가 .env에서 키를 바꾸면 예전에 설정창에서 저장한 키가
        # 남아 있어도 바로 새 키가 쓰인다. 저장한 키는 환경 변수가 없을 때만 쓴다.
        return self.settings.api_key or self._saved_key

    def connections(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cloud_allowed": self.settings.allow_cloud,
                "credential_source": ("environment" if self.settings.api_key else "system" if self._saved_key else None),
                "saved_key": bool(self._saved_key),
                "profiles": {provider: asdict(cfg) for provider, cfg in self._profiles.items()},
            }

    def save_cloud_key(self, candidate: str | None) -> None:
        if not self.settings.allow_cloud:
            raise PermissionError("공개 자료용 Ollama Cloud 설정이 꺼져 있어요.")
        if candidate is not None:
            if not candidate or len(candidate) > 4096 or not candidate.isascii() or any(
                not 33 <= ord(char) <= 126 for char in candidate
            ):
                raise ValueError("API 키 형식을 확인해 주세요.")
            # The public tags endpoint accepts invalid keys. Probe authenticated chat with no workspace data.
            try:
                endpoint = CLOUD_BASE_URL + "/api/chat"
                headers = {"Authorization": f"Bearer {candidate}"}
                payload = {"model": CLOUD_DEVELOPMENT_MODEL, "messages": [{"role": "user", "content": "Reply OK."}],
                           "stream": False, "think": False, "options": {"num_predict": 4}}
                with httpx.Client(transport=self.transport, timeout=15, follow_redirects=False, trust_env=False) as client:
                    response = client.post(endpoint, headers=headers, json=payload)
                    if _rejects_think(response):
                        payload.pop("think")
                        response = client.post(endpoint, headers=headers, json=payload)
            except httpx.HTTPError:
                raise ModelError("unreachable", "Ollama Cloud에 연결하지 못했어요. 잠시 후 다시 시도해 주세요.", 503) from None
            if response.status_code in (401, 403):
                raise ModelError("auth", "Ollama Cloud에서 API 키를 거부했어요.", 400)
            if response.status_code == 429:
                raise ModelError("rate_limited", "Ollama Cloud 요청 한도에 도달했어요. 잠시 후 다시 시도해 주세요.", 429)
            if response.status_code == 404:
                # 키 확인은 이 모델로 짧은 응답을 받아야 끝난다. 모델이 없으면 키가 맞아도 저장하지 않는다.
                raise ModelError("model_unavailable", f"확인용 모델({CLOUD_DEVELOPMENT_MODEL})을 찾지 못해 API 키를 "
                                 "확인하지 못했어요. 모델 이름이 바뀌었거나 이 계정에서 쓸 수 없는 모델일 수 있어요.", 409)
            if response.status_code >= 500:
                raise ModelError("unreachable", f"Ollama Cloud 서버가 응답하지 못했어요(HTTP {response.status_code}). "
                                 "잠시 후 다시 시도해 주세요.", 503)
            try:
                valid = response.is_success and isinstance(response.json()["message"], dict)
            except (KeyError, TypeError, ValueError):
                valid = False
            if not valid:
                raise ModelError("unreachable", "Ollama Cloud 응답을 해석하지 못해 API 키를 확인하지 못했어요"
                                 f"(HTTP {response.status_code}).", 503)
        self.vault.update(candidate)
        with self._lock:
            self._saved_key = candidate

    def _probe_local(self) -> str | None:
        names = self._local_models(LOCAL_BASE_URL) or []
        if self.settings.local_model in names:
            return self.settings.local_model
        return names[0] if names else None

    def model_choices(self, provider: str, base_url: str | None) -> dict[str, Any]:
        origin = normalize_origin(base_url or (LOCAL_BASE_URL if provider == "local" else CLOUD_BASE_URL))
        if origin not in self.allowed:
            raise PermissionError("허용 주소 목록에 없는 Ollama 서버입니다.")
        if provider == "cloud":
            if origin != CLOUD_BASE_URL or not self.settings.allow_cloud:
                raise PermissionError("공개 자료용 Ollama Cloud 설정을 먼저 켜 주세요.")
            if not self.cloud_key():
                raise PermissionError("설정 화면에서 키를 등록하거나 서버의 OLLAMA_API_KEY를 설정해 주세요.")
            return {"models": [CLOUD_DEVELOPMENT_MODEL], "recommended": CLOUD_DEVELOPMENT_MODEL}
        if not self._provider_allowed(provider, origin, ""):
            raise PermissionError("로컬 Ollama 서버 주소를 선택하세요.")
        names = self._local_models(origin)
        if names is None:
            raise ModelError("unreachable", "Ollama의 설치 모델 목록을 불러오지 못했습니다.", 503)
        return {"models": sorted(names, key=str.casefold), "recommended": None}

    def _local_models(self, origin: str) -> list[str] | None:
        try:
            with httpx.Client(transport=self.transport, timeout=1.5, trust_env=False) as c:
                r = c.get(origin + "/api/tags")
            r.raise_for_status()
            body = r.json()
        except (httpx.HTTPError, ValueError):
            return None
        models = body.get("models") if isinstance(body, dict) else None
        if not isinstance(models, list):
            return None
        return list(dict.fromkeys(
            item["name"] for item in models
            if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip()
            and not (item.get("remote_model") or item.get("remote_host") or is_cloud_model(item["name"]))
            # 임베딩 전용 모델은 답변을 만들 수 없다. 기능 목록이 없는 이전 Ollama에서는 거르지 않는다.
            and "completion" in (item.get("capabilities") or ["completion"])
        ))

    # ---- 호출 ----
    def _count_attempt(self) -> None:
        self._attempts.count = getattr(self._attempts, "count", 0) + 1

    def http_attempts(self) -> int:
        """현재 스레드가 보낸 /api/chat HTTP 시도 수(`think` 재전송 포함)."""
        return getattr(self._attempts, "count", 0)

    def reset_http_attempts(self) -> None:
        self._attempts.count = 0

    def chat(self, messages: list[dict[str, str]], *, json_mode: bool = True,
             response_format: dict[str, Any] | str | None = None, num_ctx: int | None = None,
             timeout: float | None = None, cfg: ModelConfig | None = None) -> str:
        cfg = cfg or self.get()
        if not cfg.model:
            raise ModelError("disabled", "AI 모델이 설정되지 않았습니다.")
        try:
            origin = normalize_origin(cfg.base_url)
        except ValueError:
            raise ModelError("blocked", "허용되지 않은 AI 서버 주소입니다.") from None
        if origin not in self.allowed or not self._provider_allowed(cfg.provider, origin, cfg.model):
            raise ModelError("blocked", "허용되지 않은 AI 서버 주소 또는 실행 모드입니다.")
        payload: dict[str, Any] = {"model": cfg.model, "messages": messages, "stream": False}
        if not self.settings.llm_think and (origin, cfg.model) not in self._think_rejected:
            # 추론형 모델의 사고(thinking) 토큰 폭주를 막는다(실측: N-03 108초 → 수 초).
            payload["think"] = False
        headers = {"Content-Type": "application/json"}
        if cfg.provider == "local":
            options = {"temperature": 0}
            if num_ctx is not None:
                if not isinstance(num_ctx, int) or num_ctx < 512:
                    raise ValueError("num_ctx must be an integer of at least 512")
                options["num_ctx"] = num_ctx
            payload["options"] = options
            if response_format is not None:
                payload["format"] = response_format
            elif json_mode:
                payload["format"] = "json"
        else:
            key = self.cloud_key()
            if not key:
                raise ModelError("disabled", "클라우드 모드에는 API 키가 필요합니다.")
            headers["Authorization"] = f"Bearer {key}"
        try:
            with httpx.Client(
                transport=self.transport,
                timeout=self.settings.llm_timeout if timeout is None else timeout,
                follow_redirects=False,  # 허용 주소 밖으로의 리다이렉트 차단
                trust_env=cfg.provider == "cloud",
            ) as c:
                self._count_attempt()
                r = c.post(origin + "/api/chat", json=payload, headers=headers)
                if "think" in payload and _rejects_think(r):
                    # 구버전 Ollama·비추론 모델이 `think` 필드를 거부하면 빼고 1회만 다시 보낸다.
                    # 거부를 기억해 이후 호출은 재전송 없이 보낸다. 재전송도 시도 수에 센다.
                    with self._lock:
                        self._think_rejected.add((origin, cfg.model))
                    payload.pop("think")
                    self._count_attempt()
                    r = c.post(origin + "/api/chat", json=payload, headers=headers)
        except httpx.TimeoutException:
            raise ModelError("timeout", "AI 서버 응답 시간이 초과되었습니다.") from None
        except httpx.HTTPError:
            raise ModelError("unreachable", "AI 서버에 연결하지 못했습니다.") from None
        if r.status_code == 429:
            raise ModelError("rate_limited", "AI 서버 요청이 많습니다. 잠시 후 다시 시도해 주세요.", r.status_code)
        if r.status_code in (401, 403):
            raise ModelError("auth", "AI 서버 인증에 실패했습니다.", r.status_code)
        if r.status_code >= 400:
            raise ModelError("http_error", "AI 서버가 요청을 처리하지 못했습니다.", r.status_code)
        try:
            content = r.json()["message"]["content"]
        except (ValueError, KeyError, TypeError):
            raise ModelError("bad_response", "AI 서버 응답 형식이 올바르지 않습니다.") from None
        if not isinstance(content, str) or not content.strip():
            raise ModelError("bad_response", "AI 서버가 빈 응답을 반환했습니다.")
        return content

    def chat_json(self, messages: list[dict[str, str]], *, cfg: ModelConfig | None = None) -> dict[str, Any]:
        return parse_json_object(self.chat(messages, json_mode=True, cfg=cfg))


_UNKNOWN_FIELD_MARKERS = ("unknown field", "unrecognized field", "unknown parameter", "unsupported parameter")


def _rejects_think(r: httpx.Response) -> bool:
    """HTTP 400이면서 본문이 `think` 또는 알 수 없는 필드 오류를 언급하는지 본다."""
    if r.status_code != 400:
        return False
    try:
        body = r.text.lower()
    except Exception:  # noqa: BLE001 - 본문 해석 실패는 일반 400으로 처리
        return False
    return "think" in body or any(m in body for m in _UNKNOWN_FIELD_MARKERS)


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str) -> dict[str, Any]:
    """코드 블록 표시나 앞뒤 설명이 붙어도 첫 JSON 객체만 엄격하게 읽는다."""
    s = _FENCE_RE.sub("", text.strip())
    start = s.find("{")
    if start < 0:
        raise ModelError("bad_json", "AI 응답에서 JSON을 찾지 못했습니다.")
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[start:])
    except json.JSONDecodeError:
        raise ModelError("bad_json", "AI 응답 JSON을 해석하지 못했습니다.") from None
    if not isinstance(obj, dict):
        raise ModelError("bad_json", "AI 응답이 JSON 객체가 아닙니다.")
    return obj
