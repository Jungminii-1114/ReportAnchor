"""테스트 공통 설정: 리포 루트를 import 경로에 넣고, 네트워크·라이브 VLM 호출을 막는다."""
import socket
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """단위 테스트는 외부 접속을 하지 않는다(로컬 소켓 쌍은 허용)."""
    real_connect = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise RuntimeError(f"테스트 중 외부 접속 차단: {address}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    yield


@pytest.fixture
def tmp_bench(tmp_path):
    d = tmp_path / "bench"
    d.mkdir()
    return d
