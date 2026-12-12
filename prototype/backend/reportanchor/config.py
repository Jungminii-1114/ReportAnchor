"""실행 설정. 환경 변수에서 읽고, 테스트에서는 직접 생성해 주입한다."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent  # prototype/backend
PROTOTYPE_DIR = BACKEND_DIR.parent  # prototype/ (frontend/와 backend/를 함께 담는 폴더, 리포 루트 아님)

LOCAL_BASE_URL = "http://127.0.0.1:11434"
CLOUD_BASE_URL = "https://ollama.com"
DEFAULT_ALLOWED_OLLAMA_HOSTS = (
    "http://127.0.0.1:11434",
    "http://localhost:11434",
    "https://ollama.com",
)
DEV_UI_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)

MAX_UPLOAD_BYTES = 30 * 1024 * 1024


def is_cloud_model(model: str) -> bool:
    tag = model.strip().casefold().rsplit("/", 1)[-1].partition(":")[2]
    return tag == "cloud" or tag.endswith("-cloud")



def _env(name: str, legacy: str) -> str:
    """새 이름을 먼저 보고, 없으면 옛 이름을 읽는다."""
    value = os.environ.get(name)
    return (value if value is not None else os.environ.get(legacy, "")).strip()

@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: BACKEND_DIR / ".data")
    frontend_dist: Path = field(default_factory=lambda: PROTOTYPE_DIR / "frontend" / "dist")
    port: int = 8765
    extra_allowed_ollama_hosts: tuple[str, ...] = ()
    api_key: str | None = None
    allow_cloud: bool = False
    autodetect_model: bool = True
    pdf_extractor: str = "auto"
    ocr_language: str = "kor+eng"
    ocr_tessdata: str | None = None
    vlm_model: str | None = None
    vlm_python: str | None = None
    ingest_timeout: int = 180
    local_model: str | None = None
    llm_timeout: float = 120.0
    llm_think: bool = False  # False면 Ollama에 `think: false`를 보내 추론(thinking) 토큰 생성을 끈다
    query_workers: int = 2
    zoro_budget_pilot: bool = False
    zoro_public_pdf_shas: frozenset[str] = frozenset()
    context_turns: int = 8
    context_chars: int = 24000
    retrieval_mode: str = "bm25"
    embed_model: str = "bge-m3:latest"
    embed_base_url: str = LOCAL_BASE_URL
    embed_allow_nonlocal: bool = False
    embed_timeout: float = 60.0
    reranker_mode: str = "lexical"
    reranker_model: str | None = None
    rerank_timeout: float = 20.0
    context_limit_tokens: int = 256000
    context_buffer_ratio: float = 0.15
    keep_recent_turns: int = 2

    @classmethod
    def from_env(cls) -> "Settings":
        extra = tuple(
            h.strip() for h in os.environ.get("REPORTANCHOR_ALLOWED_OLLAMA_HOSTS", "").split(",") if h.strip()
        )
        data_dir = os.environ.get("REPORTANCHOR_DATA_DIR")
        extractor = os.environ.get("REPORTANCHOR_PDF_EXTRACTOR", "auto").strip().lower()
        ingest_timeout = 900 if extractor in ("vlm", "table-figure") else 180
        retrieval_mode = os.environ.get("REPORTANCHOR_RETRIEVAL_MODE", "bm25").strip().lower()
        if retrieval_mode not in ("bm25", "dense", "hybrid"):
            raise ValueError("REPORTANCHOR_RETRIEVAL_MODE는 bm25, dense, hybrid 중 하나여야 합니다.")
        reranker_mode = os.environ.get("REPORTANCHOR_RERANKER_MODE", "lexical").strip().lower()
        if reranker_mode not in ("none", "lexical", "ollama", "cross_encoder"):
            raise ValueError("REPORTANCHOR_RERANKER_MODE는 none, lexical, ollama, cross_encoder 중 하나여야 합니다.")
        embed_allow_nonlocal = os.environ.get("REPORTANCHOR_EMBED_ALLOW_NONLOCAL", "").strip().lower()
        if embed_allow_nonlocal not in ("", "0", "1", "false", "true"):
            raise ValueError("REPORTANCHOR_EMBED_ALLOW_NONLOCAL에는 true, false, 1, 0을 사용할 수 있습니다.")
        try:
            context_limit_tokens = int(os.environ.get("REPORTANCHOR_CONTEXT_LIMIT_TOKENS", "256000"))
        except ValueError as error:
            raise ValueError("REPORTANCHOR_CONTEXT_LIMIT_TOKENS에는 양의 정수를 입력하세요.") from error
        if context_limit_tokens <= 0:
            raise ValueError("REPORTANCHOR_CONTEXT_LIMIT_TOKENS에는 양의 정수를 입력하세요.")
        try:
            context_buffer_ratio = float(os.environ.get("REPORTANCHOR_CONTEXT_BUFFER_RATIO", "0.15"))
        except ValueError as error:
            raise ValueError("REPORTANCHOR_CONTEXT_BUFFER_RATIO에는 0 이상 1 미만의 수를 입력하세요.") from error
        if not 0 <= context_buffer_ratio < 1:
            raise ValueError("REPORTANCHOR_CONTEXT_BUFFER_RATIO에는 0 이상 1 미만의 수를 입력하세요.")
        return cls(
            data_dir=Path(data_dir) if data_dir else BACKEND_DIR / ".data",
            port=int(os.environ.get("REPORTANCHOR_PORT", "8765")),
            extra_allowed_ollama_hosts=extra,
            api_key=(os.environ.get("OLLAMA_API_KEY") or "").strip() or None,
            allow_cloud=os.environ.get("REPORTANCHOR_ALLOW_CLOUD", "").strip().lower() in ("1", "true"),
            pdf_extractor=extractor,
            ocr_language=os.environ.get("REPORTANCHOR_OCR_LANGUAGE", "kor+eng").strip() or "kor+eng",
            ocr_tessdata=(os.environ.get("REPORTANCHOR_OCR_TESSDATA") or "").strip() or None,
            vlm_model=(os.environ.get("REPORTANCHOR_VLM_MODEL") or "").strip() or None,
            vlm_python=(os.environ.get("REPORTANCHOR_VLM_PYTHON") or "").strip() or None,
            ingest_timeout=int(os.environ.get("REPORTANCHOR_INGEST_TIMEOUT", str(ingest_timeout))),
            local_model=(os.environ.get("REPORTANCHOR_OLLAMA_MODEL") or "").strip() or None,
            llm_think=os.environ.get("REPORTANCHOR_OLLAMA_THINK", "").strip().lower() in ("1", "true"),
            # 예산 파일럿은 코드 규칙만 쓴다(Zoro-1 서버 불필요). 옛 REPORTANCHOR_ZORO_* 이름도 당분간 받는다.
            zoro_budget_pilot=_env("REPORTANCHOR_BUDGET_PILOT", "REPORTANCHOR_ZORO_BUDGET_PILOT").lower() in ("1", "true"),
            zoro_public_pdf_shas=frozenset(
                sha.strip().lower()
                for sha in _env("REPORTANCHOR_BUDGET_PILOT_PDF_SHAS", "REPORTANCHOR_ZORO_PUBLIC_PDF_SHAS").split(",")
                if sha.strip()
            ),
            context_turns=int(os.environ.get("REPORTANCHOR_CONTEXT_TURNS", "8")),
            context_chars=int(os.environ.get("REPORTANCHOR_CONTEXT_CHARS", "24000")),
            retrieval_mode=retrieval_mode,
            embed_model=(os.environ.get("REPORTANCHOR_EMBED_MODEL") or "").strip() or "bge-m3:latest",
            embed_base_url=(os.environ.get("REPORTANCHOR_EMBED_BASE_URL") or "").strip() or LOCAL_BASE_URL,
            embed_allow_nonlocal=embed_allow_nonlocal in ("1", "true"),
            reranker_mode=reranker_mode,
            reranker_model=(os.environ.get("REPORTANCHOR_RERANKER_MODEL") or "").strip() or None,
            context_limit_tokens=context_limit_tokens,
            context_buffer_ratio=context_buffer_ratio,
        )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "reportanchor.db"

    @property
    def vector_db_path(self) -> Path:
        """재생성 가능한 벡터 저장소. 대화 DB(`reportanchor.db`)와 파일·연결·트랜잭션을 공유하지 않는다."""
        return self.data_dir / "vectors" / "vectors.db"

    @property
    def artifact_dir(self) -> Path:
        return self.data_dir / "artifacts"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.artifact_dir / "h02"):  # 자료함(library/)은 Workspace가 만든다
            d.mkdir(parents=True, exist_ok=True)
