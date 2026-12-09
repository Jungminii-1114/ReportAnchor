"""VLM 호출 계층: Ollama Cloud 어댑터 + 요청 해시 디스크 캐시 + 모의 응답.

안전 규칙
- 라이브 호출은 `allow_live=True`를 명시해야만 나간다. 기본은 차단이다.
- API 키는 환경변수 `OLLAMA_API_KEY`에서만 읽고, 로그·캐시·예외 메시지에 넣지 않는다.
- 캐시에 있는 요청(모델·프롬프트·이미지 해시·옵션)은 저장된 응답을 반환한다.
"""
from __future__ import annotations

import base64
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from _thread import LockType
from dataclasses import dataclass, field, replace
from datetime import timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from threading import Lock
from typing import Callable, Protocol
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

from .common import canonical_json, sha256_bytes

DEFAULT_MODEL = "deepseek-v4.1-flash"
CLOUD_URL = "https://ollama.com"
_RETRYABLE_HTTP_STATUS = {408, 409, 425, 429, *range(500, 600)}
_DEFAULT_MAX_RETRIES = 4


class _IncompleteTransfer(OSError):
    """응답의 바이트 수가 Content-Length와 맞지 않을 때."""


_RETRYABLE_TRANSFER = (urllib.error.URLError, ConnectionError, TimeoutError, IncompleteRead, _IncompleteTransfer)


def _check_content_length(headers, size: int) -> None:
    """Content-Length가 있으면 받은 바이트 수와 대조한다."""
    length = headers.get("Content-Length")
    if length is None:
        return
    try:
        if int(length) == size:
            return
    except ValueError:
        pass
    raise _IncompleteTransfer("Content-Length와 받은 바이트 수가 다릅니다.")


def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
    """지수 백오프와 Retry-After 중 큰 값을 쓰되 120초로 제한한다."""
    delay = 5 * 2 ** min(attempt, 5)
    if retry_after:
        try:
            retry_after = retry_after.strip()
            if retry_after.isascii() and retry_after.isdigit():
                suggested = float(retry_after)
            else:
                retry_date = parsedate_to_datetime(retry_after)
                if retry_date.tzinfo is None:
                    retry_date = retry_date.replace(tzinfo=timezone.utc)
                suggested = retry_date.timestamp() - time.time()
            delay = max(delay, suggested)
        except (ValueError, OverflowError, OSError):
            pass
    return min(delay, 120)


class LiveCallBlocked(RuntimeError):
    """라이브 호출이 허용되지 않았는데 캐시에 응답이 없을 때."""


class DryRunSkipped(RuntimeError):
    """--dry-run에서 실제 호출 대신 요청만 기록했을 때."""


class VlmResponseError(RuntimeError):
    """응답 본문이 요청한 JSON 객체 형식을 충족하지 못할 때."""


@dataclass
class VlmRequest:
    task: str                      # repair_structure / image_table / figure_observations / figure_description
    prompt: str
    images: list[bytes] = field(default_factory=list)
    model: str = DEFAULT_MODEL
    options: dict = field(default_factory=lambda: {"temperature": 0})
    json_format: bool = True
    required_keys: tuple = ()
    think: bool | None = None

    def key(self) -> str:
        spec = {"task": self.task, "model": self.model, "prompt": self.prompt,
                "images": [sha256_bytes(i) for i in self.images], "options": self.options,
                "format": "json" if self.json_format else None}
        if self.think is not None:
            spec["think"] = self.think
        return sha256_bytes(canonical_json(spec).encode("utf-8"))


def _matches_response(data, required_keys: tuple) -> bool:
    """JSON 객체에 null이 아닌 필수 값이 모두 있는지 확인한다."""
    return isinstance(data, dict) and all(data.get(key) is not None for key in required_keys)


def _redact_json(value, api_key: str):
    """응답의 키와 값에 들어 있는 인증 문자열을 가린다."""
    if isinstance(value, str):
        return value.replace(api_key, "[redacted]")
    if isinstance(value, dict):
        return {key.replace(api_key, "[redacted]"): _redact_json(item, api_key) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_json(item, api_key) for item in value]
    return value


@dataclass
class VlmResult:
    data: dict
    source: str          # live / cache / mock
    request_key: str
    seconds: float = 0.0
    usage: dict = field(default_factory=dict)


class VlmClient(Protocol):
    def complete(self, request: VlmRequest) -> VlmResult: ...


@dataclass
class CallStats:
    live: int = 0
    cache: int = 0
    mock: int = 0
    dry_run: int = 0
    errors: int = 0
    by_task: dict = field(default_factory=dict)
    live_seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    _lock: LockType = field(default_factory=Lock, init=False, repr=False, compare=False)

    def note(self, task: str, source: str, *, seconds: float = 0.0,
             prompt_tokens: int = 0, output_tokens: int = 0) -> None:
        """호출 수, 시간, 토큰을 하나의 잠금으로 갱신한다."""
        with self._lock:
            slot = self.by_task.setdefault(task, {"live": 0, "cache": 0, "mock": 0, "dry_run": 0, "errors": 0})
            slot[source] += 1
            setattr(self, source, getattr(self, source) + 1)
            self.live_seconds += seconds
            self.prompt_tokens += prompt_tokens
            self.output_tokens += output_tokens

    def as_dict(self) -> dict:
        """집계 중에도 일관된 통계 사본을 반환한다."""
        with self._lock:
            return {"live": self.live, "cache": self.cache, "mock": self.mock, "dry_run": self.dry_run,
                    "errors": self.errors, "by_task": {task: counts.copy() for task, counts in self.by_task.items()},
                    "live_seconds": round(self.live_seconds, 2), "prompt_tokens": self.prompt_tokens,
                    "output_tokens": self.output_tokens}


class DiskCache:
    """요청 해시 → 응답 JSON. 파일 하나에 요청 하나."""

    # Windows에서는 같은 프로세스에서도 읽는 중인 파일을 교체할 수 없다.
    _file_lock = Lock()

    def __init__(self, root: Path | None):
        self.root = Path(root) if root else None
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        assert self.root is not None
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        if not self.root:
            return None
        try:
            with self._file_lock:
                text = self._path(key).read_text(encoding="utf-8")
            record = json.loads(text)
        except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        return record if isinstance(record, dict) else None

    def put(self, key: str, record: dict) -> None:
        if not self.root:
            return
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=p.parent, suffix=".tmp", delete=False) as stream:
            tmp = Path(stream.name)
        try:
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            with self._file_lock:
                tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)


def parse_json_object(text: str) -> dict:
    """모델 응답에서 JSON 객체 하나를 꺼낸다. 코드 펜스만 허용하고 나머지 잡음은 거부."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as exc:
        raise VlmResponseError(f"JSON 해석 실패: {exc.msg}") from None
    if not isinstance(obj, dict):
        raise VlmResponseError("JSON 객체가 아님")
    return obj


def check_cloud_url(base_url: str) -> str:
    u = urlsplit(base_url)
    if u.scheme != "https" or u.hostname != "ollama.com" or u.port not in (None, 443) or u.username or u.password:
        raise ValueError("Ollama Cloud 주소는 https://ollama.com 이어야 합니다.")
    return base_url.rstrip("/")


class OllamaCloudVlmClient:
    """Ollama Cloud `/api/chat` 어댑터 (기본 모델 deepseek-v4.1-flash)."""

    def __init__(self, *, model: str = DEFAULT_MODEL, base_url: str = CLOUD_URL, cache: DiskCache | None = None,
                 allow_live: bool = False, dry_run: bool = False, timeout: float = 180.0,
                 api_key_env: str = "OLLAMA_API_KEY", stats: CallStats | None = None,
                 dry_run_log: Path | None = None, num_predict: int = 16384, think: bool | None = False,
                 max_retries: int = _DEFAULT_MAX_RETRIES,
                 transport: Callable[[str, bytes, dict, float], bytes] | None = None,
                 sleep: Callable[[float], None] | None = None):
        self.model = model
        self.base_url = check_cloud_url(base_url)
        self.cache = cache or DiskCache(None)
        self.allow_live = allow_live
        self.dry_run = dry_run
        self.timeout = timeout
        self.api_key_env = api_key_env
        self.stats = stats or CallStats()
        self.dry_run_log = dry_run_log
        self._dry_run_log_lock = Lock()
        self._request_locks: WeakValueDictionary[str, LockType] = WeakValueDictionary()
        self._request_locks_guard = Lock()
        self.num_predict = num_predict
        self.think = think
        if max_retries < 0:
            raise ValueError("max_retries는 0 이상이어야 합니다.")
        self.max_retries = max_retries
        self._transport = transport or _urllib_transport
        self._sleep = time.sleep if sleep is None else sleep

    def _payload(self, req: VlmRequest) -> dict:
        msg: dict = {"role": "user", "content": req.prompt}
        if req.images:
            msg["images"] = [base64.b64encode(i).decode("ascii") for i in req.images]
        payload = {"model": req.model, "messages": [msg], "stream": False, "options": req.options}
        if req.json_format:
            payload["format"] = "json"
        if req.think is not None:
            payload["think"] = req.think
        return payload

    def _cached_result(self, req: VlmRequest, key: str) -> VlmResult | None:
        cached = self.cache.get(key)
        if cached is not None and _matches_response(cached.get("data"), req.required_keys):
            self.stats.note(req.task, "cache")
            return VlmResult(cached["data"], "cache", key, 0.0, cached.get("usage", {}))
        return None

    def complete(self, req: VlmRequest) -> VlmResult:
        options = {"num_predict": self.num_predict, **req.options}
        req = replace(req, model=self.model, options=options, think=self.think)
        key = req.key()
        cached = self._cached_result(req, key)
        if cached is not None:
            return cached
        if self.dry_run:
            self.stats.note(req.task, "dry_run")
            if self.dry_run_log:
                with self._dry_run_log_lock, open(self.dry_run_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "task": req.task, "model": req.model,
                                        "prompt_chars": len(req.prompt), "images": len(req.images)},
                                       ensure_ascii=False) + "\n")
            raise DryRunSkipped(key)
        if not self.allow_live:
            raise LiveCallBlocked(f"캐시에 없는 요청({req.task})입니다. 라이브 호출은 --live-vlm으로만 허용됩니다.")
        with self._request_locks_guard:
            request_lock = self._request_locks.setdefault(key, Lock())
        with request_lock:
            cached = self._cached_result(req, key)
            if cached is not None:
                return cached
            return self._complete_live(req, key)

    def _complete_live(self, req: VlmRequest, key: str) -> VlmResult:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise LiveCallBlocked(f"{self.api_key_env} 환경변수가 없습니다.")
        if not api_key.isascii() or not api_key.isprintable() or " " in api_key:
            raise LiveCallBlocked("Ollama Cloud 인증 키의 형식이 잘못되었습니다.")
        body = json.dumps(self._payload(req)).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key}
        t0 = time.time()
        raw = self._send(req.task, body, headers)
        seconds = time.time() - t0
        try:
            envelope = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            envelope = None
        envelope = envelope if isinstance(envelope, dict) else {}
        message = envelope.get("message")
        message = message if isinstance(message, dict) else {}
        content, thinking = message.get("content"), message.get("thinking")
        usage = {field: envelope.get(field) for field in ("prompt_eval_count", "eval_count")}
        prompt_tokens, output_tokens = usage.values()
        self.stats.note(req.task, "live", seconds=seconds,
                        prompt_tokens=prompt_tokens if type(prompt_tokens) is int else 0,
                        output_tokens=output_tokens if type(output_tokens) is int else 0)
        try:
            if not isinstance(content, str):
                raise VlmResponseError("Ollama Cloud 응답에 메시지 본문이 없습니다.")
            data = parse_json_object(content)
            if not _matches_response(data, req.required_keys):
                raise VlmResponseError("응답 JSON에 필수 값이 없습니다.")
        except VlmResponseError:
            self.stats.note(req.task, "errors")
            done_reason = envelope.get("done_reason")
            done_reason = done_reason.replace(api_key, "[redacted]")[:128] if isinstance(done_reason, str) else None
            invalid = content if isinstance(content, str) else ""
            escaped_key = json.dumps(api_key)[1:-1]
            if escaped_key != api_key:
                invalid = invalid.replace(escaped_key, "[redacted]")
            self.cache.put(key + "_invalid", {
                "task": req.task, "model": req.model, "raw_content": invalid.replace(api_key, "[redacted]")[:20000],
                "done_reason": done_reason, "eval_count": output_tokens if type(output_tokens) is int else None,
                "thinking_chars": len(thinking) if isinstance(thinking, str) else 0, "content_chars": len(invalid),
            })
            raise VlmResponseError(
                f"Ollama Cloud 응답이 요청한 JSON 형식과 일치하지 않습니다. (done_reason={done_reason!r})"
            ) from None
        data = _redact_json(data, api_key)
        usage = {field: _redact_json(value, api_key) for field, value in usage.items()}
        self.cache.put(key, {"task": req.task, "model": req.model, "data": data, "usage": usage,
                             "seconds": round(seconds, 2), "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return VlmResult(data, "live", key, seconds, usage)

    def _send(self, task: str, body: bytes, headers: dict) -> bytes:
        """일시적인 HTTP 응답과 연결·전송 오류만 재시도한다."""
        for attempt in range(self.max_retries + 1):
            try:
                return self._transport(self.base_url + "/api/chat", body, headers, self.timeout)
            except urllib.error.HTTPError as exc:
                code = exc.code
                retry_after = (exc.headers or {}).get("Retry-After")
                exc.close()
                if code not in _RETRYABLE_HTTP_STATUS or attempt == self.max_retries:
                    self.stats.note(task, "errors")
                    raise RuntimeError(f"Ollama Cloud HTTP {code}") from None
                delay = _retry_delay(attempt, retry_after)
            except _RETRYABLE_TRANSFER as exc:
                if attempt == self.max_retries:
                    self.stats.note(task, "errors")
                    raise RuntimeError(f"Ollama Cloud 연결 또는 전송 실패: {type(exc).__name__}") from None
                delay = _retry_delay(attempt)
            except HTTPException:
                self.stats.note(task, "errors")
                raise RuntimeError("Ollama Cloud HTTP 응답을 읽을 수 없습니다.") from None
            self._sleep(delay)
        raise AssertionError("요청을 보내지 못했습니다.")


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """인증 요청의 리다이렉트를 기본 HTTP 오류 처리기로 보낸다."""

    def http_error_302(self, req, fp, code, msg, headers):
        """리다이렉트 응답에서 후속 요청을 만들지 않는다."""
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _urllib_transport(url: str, body: bytes, headers: dict, timeout: float) -> bytes:
    """검증된 Ollama URL에 리다이렉트 없이 요청하고 응답 길이를 검사한다."""
    request = urllib.request.Request(url, data=body, method="POST")
    for field, value in headers.items():
        request.add_unredirected_header(field, value)
    opener = urllib.request.build_opener(_NoRedirects())
    with opener.open(request, timeout=timeout) as response:
        raw = response.read()
        _check_content_length(response.headers, len(raw))
        return raw


class MockVlmClient:
    """작업 이름별 응답 함수로 결정적인 응답을 돌려준다. 네트워크를 쓰지 않는다."""

    def __init__(self, responders: dict[str, Callable[[VlmRequest], dict]] | None = None,
                 stats: CallStats | None = None):
        self.responders = responders or {}
        self.stats = stats or CallStats()
        self.requests: list[VlmRequest] = []

    def complete(self, req: VlmRequest) -> VlmResult:
        self.requests.append(req)
        fn = self.responders.get(req.task) or self.responders.get("*")
        if fn is None:
            raise LiveCallBlocked(f"모의 응답이 없는 작업: {req.task}")
        self.stats.note(req.task, "mock")
        return VlmResult(fn(req), "mock", req.key())
