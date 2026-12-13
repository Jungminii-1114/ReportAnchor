"""ModelManager를 v2 채팅 클라이언트 인터페이스로 연결한다."""

from __future__ import annotations

from typing import Any
from urllib.error import HTTPError, URLError

from .llm import ModelConfig, ModelError, ModelManager, normalize_origin

_HTTP_CODES = {"rate_limited": 429, "auth": 401, "blocked": 403, "disabled": 403}


class ManagedChatClient:
    def __init__(self, manager: ModelManager, cfg: ModelConfig | None = None, *,
                 timeout: float = 60.0, num_ctx: int | None = None):
        self._manager = manager
        self._cfg = cfg or manager.get()
        self.provider = self._cfg.provider
        self.model = self._cfg.model
        self.base_url = self._cfg.base_url
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.think = False

    def http_attempts(self) -> int:
        """현재 작업 스레드의 실제 HTTP 시도 수. 호출 예산 진단에 쓴다(`think` 재전송 포함)."""
        return self._manager.http_attempts()

    @property
    def api_key(self) -> str | None:
        if self.provider == "cloud" and self._manager.cloud_key():
            return "managed"
        return None

    def chat(self, messages: list[dict[str, str]], *, response_format: dict[str, Any] | str | None = None) -> str:
        try:
            # v2 OllamaClient와 같이 response_format이 없으면 format을 보내지 않는다.
            return self._manager.chat(messages, json_mode=False, response_format=response_format, num_ctx=self.num_ctx,
                                      timeout=self.timeout, cfg=self._cfg)
        except ModelError as exc:
            if exc.code == "timeout":
                raise TimeoutError() from None
            if exc.code == "unreachable":
                raise URLError("unreachable") from None
            status = _HTTP_CODES.get(exc.code)
            if exc.code == "http_error":
                status = exc.status_code or 502
            if status is None:
                raise ValueError(exc.code) from None
            try:
                origin = normalize_origin(self.base_url)
            except ValueError:
                origin = ""
            raise HTTPError(origin, status, exc.code, None, None) from None
