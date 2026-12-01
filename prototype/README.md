# ReportAnchor 로컬 웹앱 프로토타입 v0.1

로컬 PC에서 근거 기반 보고서 검토 흐름(PDF 업로드 → 검색 → AI 초안 → 독립 검증 → 원문 하이라이트)을 확인하기 위한 **검증용 프로토타입**입니다. 제품 배포 구조는 [로컬 데몬 · 사내망 AI · DB·백업 아키텍처](../docs/local-daemon-and-deployment.md)를 따릅니다.

## 포함 범위

| 폴더 | 내용 |
|---|---|
| `backend/` | 단일 Python 로컬 데몬: FastAPI + uvicorn, SQLite WAL, PyMuPDF 파싱, Kiwi + BM25 검색, Ollama 연동 ([상세](backend/README.md)) |
| `frontend/` | React 19 + TypeScript + Vite UI (빌드 결과 `frontend/dist`를 데몬이 `/`에서 제공) |
| `start-local.ps1` | 원클릭 실행기 (필요 시 프론트엔드 빌드·`uv sync` 후 데몬 실행) |

## 실행 (리포 루트에서)

```powershell
.\prototype\start-local.ps1                  # http://127.0.0.1:8765, 브라우저 자동 열기
.\prototype\start-local.ps1 -Port 8800 -NoBrowser
.\prototype\start-local.ps1 -RebuildFrontend # UI 소스 변경 후 다시 빌드
```

필요 도구: Python용 `uv`, Node.js(`npm`). 종료는 Ctrl+C.

## 테스트

```powershell
cd prototype\backend;  .\.venv\Scripts\python.exe -m pytest -v   # 실제 Ollama 호출 없음
cd prototype\frontend; npx tsc --noEmit; npm run build
```
