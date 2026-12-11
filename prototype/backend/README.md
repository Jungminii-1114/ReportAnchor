# ReportAnchor 로컬 데몬 (MVP)

단일 Python 로컬 서버: `FastAPI + uvicorn` · `SQLite WAL` 잡 큐 · `PyMuPDF` 파싱(자식 프로세스 격리) · `Kiwi + BM25` 검색 · 단일 AI 연결 모듈(`Ollama /api/chat`, 허용 주소 목록 강제).
설계 기준: [로컬 데몬 · 사내망 AI · DB·백업 아키텍처](../../docs/local-daemon-and-deployment.md)

## 실행

**원클릭 (리포 루트에서):** `.\prototype\start-local.ps1` — 필요 시 프론트엔드 빌드·`uv sync` 후 데몬을 실행하고 브라우저를 연다(`-Port 8800`, `-NoBrowser`, `-RebuildFrontend` 지원, 종료: Ctrl+C).

**수동 (`prototype\backend` 폴더에서):**

```powershell
uv sync                                  # .venv 생성·의존성 설치
.venv\Scripts\python -m reportanchor     # http://127.0.0.1:8765
.venv\Scripts\python -m pytest           # 테스트 (실제 Ollama 호출 없음)
```

| 환경 변수 | 의미 |
|---|---|
| `REPORTANCHOR_PORT` | 포트 (기본 `8765`) |
| `REPORTANCHOR_DATA_DIR` | 데이터 위치 (기본 `prototype/backend/.data`: `reportanchor.db`, `pdfs/`, `artifacts/`) |
| `REPORTANCHOR_ALLOWED_OLLAMA_HOSTS` | 추가 허용 AI 서버 주소(쉼표 구분, 예: 사내 Ollama 서버) |
| `REPORTANCHOR_OLLAMA_MODEL` | 로컬 Ollama 기본 모델 이름 |
| `OLLAMA_API_KEY` | 개발용 Ollama Cloud 키 (공개 자료에만 사용) |
| `REPORTANCHOR_ALLOW_CLOUD` | `1`이면 공개 자료 실험용 Ollama Cloud 선택 허용 |

- **AI 모델과 연결**에서 로컬 Ollama에 설치된 모델을 검색해 선택한다. 마지막으로 활성화한 환경을 다시 불러오고, 로컬과 클라우드에서 선택한 모델과 주소를 각각 기억한다.
- 공개 자료 실험용으로 REPORTANCHOR_ALLOW_CLOUD=1을 설정한 뒤 **Ollama Cloud → 키 등록 → 연결 확인 및 저장**을 선택한다. 문서가 포함되지 않은 짧은 요청으로 인증을 확인하고 키를 운영체제 자격 증명 저장소에 보관한다. 환경 변수나 `.env`의 `OLLAMA_API_KEY`를 우선 사용하며, 이 값이 없으면 저장소의 키를 사용한다.
- `../frontend/dist`(= `prototype/frontend/dist`)가 있으면 `/`에서 정적 UI(SPA)를 함께 제공한다.
- 페이지 번호는 1부터 시작한다(`/api/documents/{id}/pages/1`).
