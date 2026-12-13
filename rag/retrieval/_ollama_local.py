"""Shared checks that keep Ollama endpoints and models local.

Both dense embedding and the Ollama reranker use these helpers, so neither module
depends on the other.
"""

import hashlib
import ipaddress
import json
import socket
from urllib.parse import urlsplit, urlunsplit

import httpx


_PRIVATE_NETWORKS = tuple(ipaddress.ip_network(cidr) for cidr in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7",
))


class LocalOnlyError(ValueError):
    """An Ollama endpoint or model is outside the local configuration."""


def _embedding_origin(url: str):
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
        port = parts.port
        if (parts.scheme not in {"http", "https"} or not host or parts.username is not None
                or parts.query or parts.fragment or "\\" in url or "%" in host
                or not all(char.isascii() and (char.isalnum() or char in ".-:") for char in host)):
            raise ValueError
        return parts, host.rstrip("."), port
    except ValueError as error:
        raise LocalOnlyError("올바른 로컬 Ollama HTTP 주소가 필요합니다.") from error


def _ip_address(host: str):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    return getattr(address, "ipv4_mapped", None) or address


def _is_loopback(host: str) -> bool:
    address = _ip_address(host)
    return host == "localhost" or (address is not None and address.is_loopback)


def is_loopback_url(url: str) -> bool:
    try:
        _, host, _ = _embedding_origin(url)
    except LocalOnlyError:
        return False
    return _is_loopback(host)


def _intranet_address(host: str, port: int | None):
    address = _ip_address(host)
    addresses = [address]
    if address is None:
        try:
            records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            return None
        addresses = [_ip_address(record[4][0]) for record in records]
    if addresses and all(
        address is not None and (
            address.is_loopback or any(address in network for network in _PRIVATE_NETWORKS)
        ) for address in addresses
    ):
        return addresses[0]
    return None


def check_embedding_url(url: str, *, allow_nonlocal: bool = False) -> str:
    parts, host, port = _embedding_origin(url)
    if (host == "ollama.com" or host.endswith(".ollama.com")
            or not (_is_loopback(host) or (allow_nonlocal and _intranet_address(host, port) is not None))):
        raise LocalOnlyError("Ollama는 루프백 주소 또는 허용된 사설망 주소를 사용해야 합니다.")
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def _ollama_request(base_url: str, route: str):
    url = httpx.URL(f"{base_url}{route}")
    if _is_loopback(url.host):
        return url, {}
    # Connect to a vetted DNS answer while keeping the configured name for HTTP and TLS.
    address = _intranet_address(url.host, url.port)
    if address is None:
        raise LocalOnlyError("Ollama 호스트가 사설망 주소로 확인되지 않습니다.")
    if _ip_address(url.host) is not None:
        return url, {}
    return url.copy_with(host=str(address)), {
        "headers": {"Host": url.netloc.decode("ascii")},
        "extensions": {"sni_hostname": url.host},
    }


def _check_local_model(model: str) -> str:
    model = model.strip()
    tag = model.casefold().rsplit("/", 1)[-1].partition(":")[2]
    if tag == "cloud" or tag.endswith("-cloud"):
        raise LocalOnlyError("Ollama 클라우드 모델은 로컬 검색에 사용할 수 없습니다.")
    return model


def _require_local_ollama_model(client, endpoint, request_options, model) -> dict:
    _check_local_model(model)
    # Use the same pinned address as the request that will carry text.
    show_url = endpoint.copy_with(raw_path=endpoint.raw_path.rsplit(b"/", 1)[0] + b"/show")
    try:
        response = client.post(show_url, json={"model": model}, **request_options)
        response.raise_for_status()
        model_data = response.json()
        if not isinstance(model_data, dict) or model_data.get("error"):
            raise ValueError
        metadata = (model_data, model_data.get("model_info"), model_data.get("details"))
        if any(item is not None and not isinstance(item, dict) for item in metadata):
            raise ValueError
    except (httpx.HTTPError, ValueError) as error:
        raise LocalOnlyError("Ollama /api/show에서 로컬 모델을 확인하지 못했습니다.") from error
    if any("remote_host" in item or "remote_model" in item for item in metadata if item is not None):
        raise LocalOnlyError("Ollama 클라우드 모델은 로컬 검색에 사용할 수 없습니다.")
    return model_data


def _canonical_model_name(name: str) -> str:
    parts = name.strip().casefold().split("/")
    if ":" not in parts[-1]:
        parts[-1] += ":latest"
    if len(parts) == 1:
        parts.insert(0, "library")
    if len(parts) == 2:
        parts.insert(0, "registry.ollama.ai")
    return "/".join(parts)


def _local_ollama_model_identity(client, endpoint, request_options, model) -> str:
    model_data = _require_local_ollama_model(client, endpoint, request_options, model)
    tags_url = endpoint.copy_with(raw_path=endpoint.raw_path.rsplit(b"/", 1)[0] + b"/tags")
    try:
        response = client.get(tags_url, **request_options)
        response.raise_for_status()
        models = response.json()["models"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        models = []
    model_name = _canonical_model_name(model)
    if isinstance(models, list):
        for entry in models:
            if not isinstance(entry, dict):
                continue
            names = (entry.get("name"), entry.get("model"))
            digest = entry.get("digest")
            if isinstance(digest, str) and digest.strip() and any(
                isinstance(name, str) and _canonical_model_name(name) == model_name for name in names
            ):
                return f"digest:{digest.strip()}"

    weights = {key: model_data[key] for key in ("model_info", "details") if model_data.get(key)}
    modelfile = model_data.get("modelfile")
    if isinstance(modelfile, str):
        sources = []
        for line in modelfile.splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) == 2 and fields[0].upper() in {"FROM", "ADAPTER"}:
                sources.append((fields[0].upper(), fields[1].strip()))
        if sources:
            weights["sources"] = sources
    if not weights:
        raise LocalOnlyError("Ollama 로컬 모델의 식별 정보를 확인하지 못했습니다.")
    return "show:sha256:" + _sha256(json.dumps(weights, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def _recheck_ollama_model(client, endpoint, request_options, model, expected_identity):
    if _local_ollama_model_identity(client, endpoint, request_options, model) != expected_identity:
        raise LocalOnlyError("요청 중 Ollama 로컬 모델이 변경되었습니다.")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
