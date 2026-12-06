# ReportAnchor 통합 로컬 웹앱 (`prototype/`)

로컬 PC에서 **PDF 보고서 업로드 → 한국어 검색 → 검증된 `[1][2]` 출처 답변 → PDF 원문 하이라이트 이동**까지 한 번에 실행하는 통합 로컬 웹앱입니다. 내부 분석·검증은 루트 `rag/` 엔진(`Workspace`, T-01/T-02/T-03)과 직접 연결되어 있습니다.

## 가장 쉬운 실행 방법 (원클릭)

1. **Windows:** 탐색기에서 저장소 루트의 **`start-reportanchor.bat` 더블클릭**
2. **macOS:** Finder에서 저장소 루트의 **`start-reportanchor.command` 더블클릭** *(최초 1회 보안 경고 시 우클릭 → 열기)*
   - 최초 실행 시 루트 Python 3.13 가상환경(`uv sync --locked`)과 웹 화면(`dist`)을 자동 준비한 뒤 브라우저를 엽니다.
   - 기본 주소는 `http://127.0.0.1:8765`이며, 다른 프로그램이 사용 중이면 자동으로 다음 빈 포트(`8766~8775`)를 선택합니다.
3. **선택 설정(`.env`):** 클라우드 API 키나 사내 Ollama 서버 주소가 필요하면 루트의 [`.env.example`](../.env.example)을 `.env`로 복사해 값을 채우면 자동 로드됩니다.
4. **Windows 바탕화면 바로가기 만들기 (선택):**
   ```powershell
   .\start-reportanchor.bat -CreateShortcut
   ```

### 터미널 옵션

```powershell
# Windows (PowerShell)
.\start-reportanchor.bat                     # 원클릭 실행 + 브라우저 자동 열기
.\prototype\start-local.ps1 -NoBrowser       # 브라우저를 열지 않고 서버만 시작
.\prototype\start-local.ps1 -Port 8800       # 특정 포트 지정
.\prototype\start-local.ps1 -RebuildFrontend # UI 강제 재빌드 후 실행
```

```bash
# macOS / Linux
./start-reportanchor.command                     # 원클릭 실행 + 브라우저 자동 열기
./prototype/start-local.sh --no-browser          # 브라우저를 열지 않고 서버만 시작
./prototype/start-local.sh --port 8800           # 특정 포트 지정
./prototype/start-local.sh --rebuild-frontend    # UI 강제 재빌드 후 실행
```

필요 도구: [`uv`](https://docs.astral.sh/uv/) (Python 3.13 자동 관리), Node.js(`npm`, UI 최초 빌드 또는 수정 시). 종료는 `Ctrl+C` 또는 창 닫기.

## 폴더 구성

| 경로 | 역할 |
|---|---|
| `../start-reportanchor.bat` | Windows 탐색기 더블클릭용 루트 실행기 |
| `../start-reportanchor.command` | macOS Finder 더블클릭용 루트 실행기 |
| `start-local.ps1` / `start-local.sh` | `.env` 로드 · 포트 충돌 자동 회피 · UI/Python 3.13 자동 준비 실행 스크립트 (Windows / macOS·Linux) |
| `backend/` | FastAPI 통합 입구·어댑터 (`rag_adapter.py` → 루트 `rag/ Workspace` 직접 연결, N-10 B안 라우터, P0-② 공개 필터 & H-02 보관) |
| `frontend/` | React 19 + TypeScript + Vite M3 웹 UI (PDF 리더 + 위키형 `[1][2]` 챗봇) |

## 개발자 테스트

```powershell
# 백엔드 통합 테스트 (루트 Python 3.13 .venv 사용, 외부 LLM 호출 없음)
cd prototype\backend
$env:PYTHONPATH = "."
..\..\.venv\Scripts\python.exe -m pytest tests -v

# 루트 RAG 엔진 회귀 테스트
cd ..\..
.\.venv\Scripts\python.exe -m unittest discover -s tests

# 프론트엔드 타입 체크 및 빌드
cd prototype\frontend
npx tsc --noEmit
npm run build
```
