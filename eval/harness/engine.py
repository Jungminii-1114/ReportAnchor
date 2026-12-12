"""실제 백엔드를 프로세스 안에서 띄워 평가한다(FastAPI TestClient).

웹 서버·브라우저 없이 `/api/queries`와 같은 경로를 그대로 지나므로, 라우팅(N-10)·여러 작업 실행·공개 결과
투영까지 실제 앱과 같다. 사용자의 앱(8765)과 별개의 자료함 폴더를 쓴다.

`repo`를 바꾸면 다른 커밋(예: 12-10 이전 정책)의 엔진으로 같은 질문을 돌릴 수 있다.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from contextlib import AbstractContextManager
from dataclasses import replace
from pathlib import Path
from typing import Any

TERMINAL = ("completed", "error")


def use_repo(repo: Path) -> None:
    """엔진 코드를 `repo`에서 읽게 한다. 다른 커밋을 평가할 때 그 체크아웃을 앞에 둔다."""
    for path in (repo / "prototype" / "backend", repo):
        text = str(path)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)


def git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (out.stdout.strip() + ("-dirty" if dirty else "")) or None
    except (OSError, subprocess.SubprocessError):
        return None


class Engine(AbstractContextManager):
    def __init__(self, repo: Path, library: Path, *, provider: str | None = None, model: str | None = None,
                 base_url: str | None = None, extractor: str | None = None, transport: Any = None,
                 query_timeout: float = 900.0, retrieval_mode: str | None = None, reranker_mode: str | None = None):
        use_repo(repo)
        from reportanchor.app import create_app
        from reportanchor.config import Settings

        settings = Settings.from_env()
        changes: dict[str, Any] = dict(data_dir=Path(library), frontend_dist=Path(library) / "no-frontend",
                                       autodetect_model=False)
        if extractor:
            changes.update(pdf_extractor=extractor,
                           ingest_timeout=max(settings.ingest_timeout, 900 if extractor in ("vlm", "table-figure") else 180))
        if provider == "cloud":
            changes["allow_cloud"] = True
        if retrieval_mode is not None:
            changes["retrieval_mode"] = retrieval_mode
        if reranker_mode is not None:
            changes["reranker_mode"] = reranker_mode
        self.settings = replace(settings, **changes)
        self.provider, self.model, self.base_url = provider, model, base_url
        self.query_timeout = query_timeout
        self.app = create_app(self.settings, ollama_transport=transport)
        from fastapi.testclient import TestClient
        self.client = TestClient(self.app, base_url=f"http://127.0.0.1:{self.settings.port}")

    # ------------------------------------------------------------ 수명
    def __enter__(self):
        self.client.__enter__()
        if self.model:
            body = {"provider": self.provider or "local", "model": self.model}
            if self.base_url:
                body["base_url"] = self.base_url
            response = self.client.post("/api/model", json=body)
            if response.status_code != 200:
                raise RuntimeError(f"모델 설정 실패({response.status_code}): {response.json().get('detail')}")
        return self

    def __exit__(self, *exc):
        return self.client.__exit__(*exc)

    @property
    def rag(self):
        return self.app.state.ra.rag

    @property
    def workspace(self):
        return self.rag.workspace

    def model_info(self) -> dict:
        try:
            return self.client.get("/api/documents").json().get("model") or {}
        except Exception:  # noqa: BLE001 - 기록용 정보다
            return {}

    # ------------------------------------------------------------ 문서
    def _wait(self, job_id: str, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.client.get(f"/api/jobs/{job_id}").json()
            if job.get("status") in TERMINAL:
                return job
            time.sleep(0.2)
        raise TimeoutError(f"작업 시간 초과: {job_id}")

    def ensure_documents(self, docs: dict[str, dict]) -> dict[str, str]:
        """평가 문서를 자료함에 올린다. 이미 같은 PDF(sha256 = document_version)가 있으면 다시 추출하지 않는다."""
        listed = self.client.get("/api/documents").json()["documents"]
        by_version = {row["document_version"]: row["document_id"] for row in listed}
        mapping = {}
        for key, entry in docs.items():
            if entry["sha256"] in by_version:
                mapping[key] = by_version[entry["sha256"]]
                continue
            started = time.monotonic()
            with entry["path"].open("rb") as handle:
                response = self.client.post("/api/documents/upload",
                                            files={"file": (entry["path"].name, handle.read(), "application/pdf")})
            if response.status_code != 202:
                raise RuntimeError(f"{key} 업로드 실패: {response.text[:300]}")
            job = self._wait(response.json()["job_id"], self.settings.ingest_timeout + 600)
            if job["status"] != "completed":
                raise RuntimeError(f"{key} 추출 실패: {job.get('error') or job.get('stage')}")
            mapping[key] = job["result"]["document_id"]
            print(f"  {key} 추출 완료 ({time.monotonic() - started:.0f}초)", file=sys.stderr)
        return mapping

    def demo(self, document_id: str):
        return self.workspace.demo(document_id)

    # ------------------------------------------------------------ 질의
    def ask(self, question: str, document_ids: list[str], *, top_k: int = 5,
            history: list[dict] | None = None) -> dict:
        body: dict[str, Any] = {"question": question, "document_ids": document_ids, "top_k": top_k}
        if history:
            body["conversation_history"] = history
        started = time.monotonic()
        response = self.client.post("/api/queries", json=body)
        if response.status_code != 202:
            return dict(status="rejected", http_status=response.status_code, detail=response.text[:500],
                        wall_ms=round((time.monotonic() - started) * 1000))
        job_id = response.json()["job_id"]
        try:
            job = self._wait(job_id, self.query_timeout)
        except TimeoutError:
            return dict(status="timeout", wall_ms=round((time.monotonic() - started) * 1000))
        wall_ms = round((time.monotonic() - started) * 1000)
        # The backend moves completed node state into this job's local H-02 artifact.
        # Read only the isolated evaluation library, never the interactive workspace.
        artifact_path = self.settings.artifact_dir / "h02" / f"{job_id}.json"
        try:
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            artifact = {}
        captured = [node["captured"] for node in artifact.get("nodes", []) if node.get("captured")]
        return dict(status=job["status"], error=job.get("error"), result=job.get("result"), wall_ms=wall_ms,
                    captured=captured, n10=artifact.get("n10"))
