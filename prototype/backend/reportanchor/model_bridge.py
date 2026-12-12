"""ModelManager를 v2 채팅 클라이언트 인터페이스로 연결한다."""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.error import HTTPError, URLError

from .llm import ModelConfig, ModelError, ModelManager, normalize_origin

_HTTP_CODES = {"rate_limited": 429, "auth": 401, "blocked": 403, "disabled": 403}


def _invalid_shape(raw, schema):
    """Retry malformed envelopes only. A valid abstention or a wrong claim ID is final."""
    if not isinstance(schema, dict) or not isinstance(raw, str):
        return False
    from rag.llm.response_schemas import unwrap_code_fence

    required = set(schema.get("required", []))
    if required not in ({"claim_id", "verdict", "reason"}, {"items"},
                        {"metric", "document_mentions", "constraints", "operations", "unsupported"}):
        return False
    try:
        obj = json.loads(unwrap_code_fence(raw))
    except ValueError:
        return True
    if not isinstance(obj, dict) or not required.issubset(obj):
        return True
    return any(field.get("type") == "array" and not isinstance(obj.get(name), list)
               for name, field in schema.get("properties", {}).items() if name in required)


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

    @property
    def api_key(self) -> str | None:
        if self.provider == "cloud" and self._manager.cloud_key():
            return "managed"
        return None

    def chat(self, messages: list[dict[str, str]], *, response_format: dict[str, Any] | str | None = None) -> str:
        try:
            # v2 OllamaClient와 같이 response_format이 없으면 format을 보내지 않는다.
            params = dict(json_mode=False, response_format=response_format, num_ctx=self.num_ctx,
                          timeout=self.timeout, cfg=self._cfg)
            raw = self._manager.chat(messages, **params)
            if _invalid_shape(raw, response_format):
                logging.getLogger(__name__).warning("Retrying malformed structured response once")
                # Keep the last user message intact. Never feed malformed output back into the model.
                hint = "Return exactly one JSON object with these keys: " + ", ".join(response_format["required"])
                prompt = [dict(m) for m in messages]
                if prompt and prompt[0].get("role") == "system":
                    prompt[0]["content"] += "\n" + hint
                else:
                    prompt.insert(0, {"role": "system", "content": hint})
                raw = self._manager.chat(prompt, **params)
            return raw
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
