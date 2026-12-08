"""Local Zoro-1 typed decision client used by the two pilot paths."""
from __future__ import annotations

import base64
import json
import math
import os
from dataclasses import dataclass
from http.client import HTTPException
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
# 공식 System One 서버 기본값. state가 이 토큰 수를 넘으면 서버가 뒷부분을 경고 없이 자른다.
MAX_STATE_TOKENS = 7552
# 서버 기본 이미지 한도(448×448)는 표 crop의 작은 숫자를 읽기 어려워 명시적으로 올린다.
# 이미지 토큰도 state 한도를 함께 쓰므로 896×896(약 1천 토큰) 정도로 둔다.
DEFAULT_IMAGE_PIXELS = 896 * 896


class ZoroError(Exception):
    """A stable failure reason safe to record outside the model client."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Choice:
    action: str
    probabilities: dict[str, float]
    input_tokens: int | None = None

    @property
    def state_near_limit(self) -> bool:
        """True when the server may have cut the state; such a record is not a valid evaluation sample."""
        return self.input_tokens is not None and self.input_tokens >= MAX_STATE_TOKENS - 64


class ZoroClient:
    def __init__(self, endpoint: str, model: str, revision: str, *, timeout: float = 5,
                 max_image_pixels: int = DEFAULT_IMAGE_PIXELS):
        url = urlsplit(endpoint)
        if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1") or url.port is None
                or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment):
            raise ValueError("Use an HTTP loopback address with an explicit port for Zoro-1.")
        if not model.strip() or not revision.strip() or not math.isfinite(timeout) or not 0 < timeout <= 15:
            raise ValueError("Set Zoro-1 model, revision and timeout (up to 15 seconds).")
        if type(max_image_pixels) is not int or not 28 * 28 <= max_image_pixels <= 2048 * 2048:
            raise ValueError("Set REPORTANCHOR_ZORO_MAX_IMAGE_PIXELS between 784 and 4194304.")
        self.endpoint = endpoint.rstrip("/") + "/v1/systemone"
        self.model = model
        self.revision = revision
        self.timeout = timeout
        self.max_image_pixels = max_image_pixels
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    @classmethod
    def from_env(cls) -> ZoroClient | None:
        endpoint = os.environ.get("REPORTANCHOR_ZORO_URL", "").strip()
        if not endpoint:
            return None
        return cls(endpoint, os.environ.get("REPORTANCHOR_ZORO_MODEL", "").strip(),
                   os.environ.get("REPORTANCHOR_ZORO_REVISION", "").strip(),
                   timeout=float(os.environ.get("REPORTANCHOR_ZORO_TIMEOUT", "5")),
                   max_image_pixels=int(os.environ.get("REPORTANCHOR_ZORO_MAX_IMAGE_PIXELS", str(DEFAULT_IMAGE_PIXELS))))

    def choose(self, state: dict, question: str, actions: dict[str, str], *, image: bytes | None = None) -> Choice:
        body = {"state": state, "model": self.model, "reasoning": False, "questions": {
            "next_action": {"type": "choice", "instructions": question, "criteria": actions}
        }}
        if image is not None:
            if not image.startswith(b"\x89PNG\r\n\x1a\n") or len(image) > MAX_IMAGE_BYTES:
                raise ZoroError("invalid_image")
            body["images"] = ["data:image/png;base64," + base64.b64encode(image).decode("ascii")]
            body["max_image_pixels"] = self.max_image_pixels
        req = Request(self.endpoint, data=json.dumps(body, ensure_ascii=False).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
        try:
            with self.opener.open(req, timeout=self.timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except (OSError, HTTPException) as exc:
            raise ZoroError("unavailable") from exc
        try:
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError
            response = json.loads(raw)
            if response["model"] != self.model:
                raise ZoroError("unexpected_model")
            answer = response["answers"]["next_action"]
            action, scores = answer["choice"], answer["probabilities"]
            if (answer["type"] != "choice" or action not in actions or not isinstance(scores, dict)
                    or scores.keys() != actions.keys() or any(
                        type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                        for value in scores.values()) or abs(sum(scores.values()) - 1) > 0.02
                    or scores[action] < max(scores.values())):
                raise ValueError
            tokens = (response.get("usage") or {}).get("input_tokens")
            tokens = tokens if type(tokens) is int and tokens >= 0 else None
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ZoroError("invalid_response") from exc
        return Choice(action, scores, tokens)
