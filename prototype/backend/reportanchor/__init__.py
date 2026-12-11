"""ReportAnchor 단일 로컬 Python 데몬 (FastAPI + SQLite WAL + PyMuPDF + BM25 + Ollama MVP)."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:  # 모든 모듈보다 먼저 루트 `rag`·`scripts` 패키지를 import 경로에 둔다.
    sys.path.insert(0, str(REPO_ROOT))

VERSION = "0.1.0"
