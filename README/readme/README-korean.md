# ReportAnchor

**원문 근거에 기반한 보고서 분석·검토와 의사결정 지원을 위한 로컬 AI Agent**

[English](../../README.md) | **한국어**

[Introduction](#introduction) · [Key Features](#key-features) · [How to install](#how-to-install) · [사용 예시](#사용-예시) · [문서 안내](#문서-안내)

> 보고서에서 필요한 근거를 찾고, 검토 기준에 따라 무엇을 판단할 수 있는지 원문과 함께 확인하는 것을 목표로 한다.

![ReportAnchor 작업 화면: 왼쪽 자료함, 가운데 109쪽 원문 PDF와 인용한 표의 행 강조, 오른쪽 인용과 계산식이 붙은 답변](../../docs/images/readme-app-overview.webp)

*2024·2025년 경상운영비 차액을 물으면 두 값을 각각 인용하고, 차액(4,566 − 4,532 = 34)은 코드가 계산하며, 인용한 표의 행을 원문 PDF에서 강조한다.*

**개발 상태:** 기본 브랜치 `master`는 RAG 엔진(`T-01` 문서 질의, `T-02` 기준 검토, `T-03` 정량 비교, `T-04` 주장 검증, `T-05` 문서 전체 요약, BM25 + 원문 문맥 + N-03 검증), `NW` VLM/Docling 표 분할 추출 파이프라인, 로컬 웹앱(`prototype/` — React 19 + FastAPI + N-10 단일 입구), 기본값에서 꺼져 있는 Zoro-1 의사결정 지원 파일럿, 그리고 설계 문서(`docs/`, `design/`)를 통합한 기준선이다.

자료구조·API 변경 내역은 [현재 JM 계약 및 실행 방법](../../docs/js-contract-migration.md), 표·그림 추출과 검색·검증 연동은 [VLM 통합 가이드](../../docs/vlm-integration.md)를 참고한다.

## Introduction

ReportAnchor는 **기업·공공기관의 기획·연구·사업 검토 담당자**를 위한 로컬 문서 검토 Agent이다. 사업계획서, 기술동향 보고서, 연구개발 성과자료를 검토하면서 필요한 정보를 찾고, 기준 충족 여부나 대안 간 차이를 원문 근거로 확인하는 업무를 대상으로 한다.

### 이 프로젝트가 시작된 이유

보고서 검토는 내용을 요약하는 것으로 끝나지 않는다. 담당자는 본문·표·그래프·주석을 오가며 수치를 찾고, 그 값이 **어떤 대상·연도·단위·측정 조건**에 해당하는지 확인해야 한다. 여러 문서에서 값을 복사해 정리하는 동안 이 관계가 빠지면, 숫자를 올바르게 읽어도 비교와 판단은 잘못될 수 있다. 결과를 공유할 때에는 어떤 페이지와 표를 근거로 판단했는지 다시 설명해야 한다.

ReportAnchor는 보고서 검토가 조직 내부 환경 안에서 이루어지도록 설계한다. 제품 배포에서는 문서 처리·검색·색인을 사용자 PC에서 수행하고, LLM·VLM 추론은 승인된 사내망 중앙 Ollama 서버(추후 OpenAI 호환 API 확장 가능)에서 수행하며, 외부 인터넷으로는 데이터를 전송하지 않는다. 개발·테스트 단계에서만 공개 자료에 한해 외부 API/클라우드 모델을 사용한다.

ReportAnchor는 **반복 탐색, 원문 재확인, 검토 조건의 누락, 내부 처리 요구**를 하나의 흐름으로 다루며, 최종 판단은 사용자가 내린다. 로컬 실행 자체를 기업 수준의 보안 인증 완료로 해석하지 않는다.

### 누구를 위한 프로젝트인가

- **검토 담당자:** 여러 보고서에서 필요한 근거를 찾고, 명시한 기준의 충족 여부와 비교 결과를 출처와 함께 확인하려는 사용자이다.
- **문서 AI 개발자:** 파서·VLM·검색기·검증 노드를 교체하면서 원문 참조와 실행 기록을 유지하는 로컬 검토 파이프라인을 구축하려는 개발자이다.

## Key Features

### 현재 실행 가능한 기능

- **PDF 텍스트 추출과 청킹:** PyMuPDF로 본문·블록·페이지·좌표를 추출하고, `vlm/`에서 선택적 Docling/OCR/VLM 표 분할 추출을 지원한다.
- **한국어 BM25 검색:** Kiwi로 문서와 질문에 동일한 토큰화 정책을 적용하고 관련 청크의 순위·점수를 반환한다.
- **출처를 보존하는 원문 문맥:** 원본 블록으로 청크를 복원하고 같은 페이지의 앞뒤 문맥을 보강하며 문서 버전·블록·문자 구간·좌표를 보존한다.
- **근거 기반 답변 초안(N-04) 및 검증(N-03):** 문장별 주장·청크 근거 참조를 생성하고 원문과 대조 검증하며, 모순 주장만 최대 한 번 보정·재검증한다.
- **업무 워크플로:**
  - **T-01 · 문서 질의(Document QA):** 특정 항목이나 설명을 원문 근거 `[1]`, `[2]` 인라인 각주와 함께 확인한다. ([T-01 가이드](../../docs/t01-document-qa.md))
  - **T-02 · 기준 검토(Criteria Review):** 명시한 기준의 충족·미충족·미확정(`met`/`not_met`/`undetermined`) 여부를 근거와 함께 확인한다. ([T-02 가이드](../../docs/t02-criteria-review.md))
  - **T-03 · 정량 비교(Comparative Analysis):** 문서·기간·지표 간 차이를 검증된 수치와 계산식으로 비교한다.
  - **T-04 · 주장 검증(Claim Verification):** 사용자가 쓴 문장을 원문과 대조해 뒷받침하거나 반박하는 근거를 보여 준다. 문장을 고쳐 쓰지는 않는다.
  - **T-05 · 문서 전체 요약(Document Summary):** 선택한 PDF마다 목적·구성·핵심 내용을 정리하고, 발췌마다 페이지와 원문 블록을 연결하며, 읽지 못한 쪽과 검토 대기 쪽을 표시한다. ([T-05 설계](../../docs/big-nodes/T-05.md))
- **로컬 웹앱(`prototype/`) 및 원문 대조 UI:** 단일 로컬 FastAPI 데몬 + React 19 M3 챗봇 화면과 좌측 PDF 원문 리더를 함께 제공한다.
- **모델 연결 설정:** 설정창에서 로컬 Ollama, 허용된 사내 서버, (공개 자료 한정) Ollama Cloud를 고른다. 설정창에 입력한 Cloud API 키는 서비스에 확인한 뒤 운영체제의 자격 증명 저장소(macOS 키체인, Windows 자격 증명 관리자)에만 저장하며, 파일이나 DB에는 남기지 않는다.
- **Zoro-1 의사결정 지원 파일럿(선택, 기본값 꺼짐):** 상한·하한이 있는 T-03 예산 비교에서 코드가 허용 시나리오를 계산하고, 근거나 요청이 부족하면 결과를 보류한다. 그다음 코드 규칙이 다음에 요청할 만한 정보(필수 지출, 조정 가능 비용, 증감 사유의 항목별 금액)를 하나만 고르지 않고 목록으로 안내한다. 순서는 기준값과의 차이 크기와 문서에 적힌 사유 여부를 따른다. 처음에는 로컬 [Zoro-1](https://huggingface.co/trillionlabs/Zoro-1) 모델이 이 선택을 했지만 참조 라벨 대비 단순 규칙보다 낫지 않아, 모델 경로는 오프라인 평가용으로만 남겼다. ([파일럿 PRD](../../docs/zoro-pilot-prd.md) · [구현 노트](../../docs/zoro-pilot-implementation.md))

<table>
<tr>
<td width="50%"><img src="../../docs/images/readme-claim-refuted.png" alt="주장 검증: 2025년 경상운영비가 4,466백만원이라는 주장을 반박으로 판정하고 109쪽 원문(4,566)을 근거로 표시"></td>
<td width="50%"><img src="../../docs/images/readme-insufficient-evidence.png" alt="2030년 KISTEP 총예산 질문에 답을 지어내지 않고 근거 부족으로 보류"></td>
</tr>
<tr>
<td><em>T-04 주장 검증: 숫자를 바꾼 주장(4,466)을 원문(4,566)으로 반박한다.</em></td>
<td><em>문서에 근거가 없으면 답하지 않고 근거 부족으로 보류한다.</em></td>
</tr>
</table>

![ReportAnchor 관계 지도 화면: 선택한 PDF의 구간을 관련·대조·영향 관계로 잇고, 오른쪽에 구간 목록을 표시](../../docs/images/readme-relationship-map.webp)

*관계 지도(청크 그래프 플러그인) 화면이다. 선택한 문서의 구간을 관련·대조·영향 관계로 연결하며, 구간을 고르면 원문을 열 수 있다.*

### MVP 구조

에이전트는 **요청 확인·라우팅(N-10) → 업무별 고정 워크플로 하나(T-01 ~ T-05) → 검증된 결과 전달(N-11)** 구조로 동작한다.

![요청 흐름: N-10이 질문을 T-01~T-05 중 하나로 보내거나 되묻고, 모든 업무는 N-03 원문 근거 검증을 거쳐 근거 일치는 표시, 모순은 1회 보정·재검증, 근거 부족은 보류](../../docs/images/readme-routing.webp)

| 업무 | 지원하려는 요청 | 목표 결과 |
| --- | --- | --- |
| **T-01 · Document QA** | 특정 항목이나 설명을 문서에서 확인 | 자연스러운 답변 + 클릭 가능한 `[1]`, `[2]` 인라인 각주 + 미확인 안내 |
| **T-02 · Criteria Review** | 사용자가 명시한 검토 기준의 충족 여부 확인 | 기준별 체크리스트(`충족`/`미충족`/`미확정`) + `[1]`, `[2]` 각주 |
| **T-03 · Comparative Analysis** | 문서·기간·지표별 차이 비교 | 비교 문장 + 접힌 계산식 + `[1]`, `[2]` 각주 |
| **T-04 · Claim Verification** | 사용자가 쓴 문장을 원문과 대조 | 문장별 판정 + 뒷받침·반박 근거 `[1]`, `[2]` 각주 |
| **T-05 · Document Summary** | 문서 전체 내용 한눈에 보기 | 문서별 목적·구성·핵심 내용 + 페이지 연결 발췌 + 확인한 쪽 범위 |

#### 배포와 모델 연결

![파이프라인과 배포 구조: PDF 등록·추출, 색인·검색(BM25 기본, sqlite-vec 선택), 검토·N-03 검증, FastAPI·React 웹 화면. 답변은 단일 Ollama /api/chat으로 생성하며 로컬 PC, 허용 목록에 등록한 사내 GPU 서버, 공개 문서용 Ollama Cloud 중 하나에 연결](../../docs/images/readme-deployment.webp)

로컬 PC, 사내 서버, Ollama Cloud 사이의 전환은 코드 수정 없이 설정만 바꾸면 된다. 실제 사내망 연결과 다중 동시 접속, 접근 통제는 검증하지 않았다.

설계 기준은 [Query Agent MVP](../../docs/query-agent-mvp.md)와 [문서 처리 파이프라인](../../docs/document-pipeline.md)이며, 현재 코드 계약은 [RAG 개발 안내](../../rag/retrieval/README.md)에 정리되어 있다.

## How to install

### 1. 사전 준비 (최초 1회 설치)

Python을 따로 설치할 필요는 없다. **`uv`가 Python 3.13 (`>=3.13.9`)을 자동으로 내려받아 관리**한다.

| 도구 | 필수 여부 | Windows (PowerShell) | macOS (터미널 · Homebrew) |
|---|---|---|---|
| **Git** | 필수 | `winget install --id Git.Git -e` *(또는 [git-scm.com](https://git-scm.com/downloads))* | `brew install git` *(또는 Xcode CLT)* |
| **`uv`** (Python 3.13 자동 관리) | 필수 | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` *(또는 `winget install astral-sh.uv`)* | `brew install uv` *(또는 `curl -LsSf https://astral.sh/uv/install.sh \| sh`)* |
| **Node.js LTS** (`20.19+` 또는 `22.12+`) | 필수 *(최초 UI 빌드용)* | `winget install OpenJS.NodeJS.LTS` *(또는 [nodejs.org](https://nodejs.org))* | `brew install node` *(또는 [nodejs.org](https://nodejs.org))* |
| **Ollama** *(또는 클라우드·사내 API)* | 선택 *(검색 전용은 불필요)* | [Ollama](https://ollama.com/download) 설치 + `ollama pull qwen3:8b`, **또는** 아래 `.env` 설정 | `brew install --cask ollama` + `ollama pull qwen3:8b`, **또는** 아래 `.env` 설정 |

> 설치 직후에는 터미널을 한 번 닫았다가 다시 열어야 `git`, `uv`, `npm` 명령이 정상 인식된다.

### 2. 저장소 내려받기

```powershell
git clone https://github.com/Jungminii-1114/ReportAnchor.git ReportAnchor
cd ReportAnchor
```

### 3. (선택) 클라우드 · 사내망 AI 설정 (`.env`)

Ollama Cloud나 사내망 중앙 Ollama 서버를 쓴다면 루트의 `.env.example`을 `.env`로 복사해 값을 채운다(`.env`는 `.gitignore`로 Git에 올라가지 않는다).

```powershell
Copy-Item .env.example .env
# 사내 서버를 사용하려면 .env의 REPORTANCHOR_ALLOWED_OLLAMA_HOSTS에 주소 입력
```

공개 자료로 Cloud를 실험할 때는 `REPORTANCHOR_ALLOW_CLOUD=1`을 설정한 뒤 웹 설정창에서 Ollama Cloud API 키를 입력하고 Cloud를 선택한다. 키는 저장 전에 확인하며 운영체제의 자격 증명 저장소(macOS·Windows)에 보관한다. 환경 변수나 `.env`의 `OLLAMA_API_KEY`를 우선 사용하며, 이 값이 없으면 저장소의 키를 사용한다. 최초 실행과 기본 추론 환경은 로컬이다.

의사결정 지원 파일럿은 `REPORTANCHOR_BUDGET_PILOT=1`과 `REPORTANCHOR_BUDGET_PILOT_PDF_SHAS`를 설정해야 켜진다(옛 이름 `REPORTANCHOR_ZORO_BUDGET_PILOT`·`REPORTANCHOR_ZORO_PUBLIC_PDF_SHAS`도 당분간 동작한다). 코드 규칙으로 동작하며 Zoro-1 서버는 필요 없다. `.env.example`의 `REPORTANCHOR_ZORO_*` 변수(서버 주소, 모델 ID, 리비전)는 오프라인 평가 스크립트용이다. Apple Silicon용 로컬 서버는 [`scripts/zoro_local_server.py`](../../scripts/zoro_local_server.py)에 있으며, 자세한 내용은 [구현 노트](../../docs/zoro-pilot-implementation.md)를 참고한다.

내 PC의 로컬 Ollama(`http://127.0.0.1:11434`)만 사용하거나 검색 전용 모드로 쓸 경우 이 단계는 건너뛰고 웹 화면 설정창에서 모델을 바로 고르면 된다.

<img src="../../docs/images/readme-model-settings.png" alt="AI 모델 설정 창: 로컬 Ollama 또는 Ollama Cloud를 고르며, 현재 선택은 클라우드의 deepseek-v4.1-flash" width="640">

### 4. 원클릭 자동 설치 및 실행 (Windows · macOS)

- **Windows:** 탐색기에서 리포 루트의 **`start-reportanchor.bat` 더블클릭** 또는 터미널에서:
  ```powershell
  .\start-reportanchor.bat
  ```
- **macOS:** Finder에서 리포 루트의 **`start-reportanchor.command` 더블클릭** 또는 터미널에서:
  ```bash
  ./start-reportanchor.command
  ```
  > macOS에서 최초 더블클릭 시 보안 경고가 뜨면 **`start-reportanchor.command` 우클릭(Control+클릭) → 열기**를 선택하거나, 터미널에서 `chmod +x start-reportanchor.command prototype/start-local.sh && ./start-reportanchor.command`를 실행한다.

최초 실행 시 아래 과정이 자동으로 진행된다.
1. 웹 화면 패키지 설치(`npm ci`) 및 React UI 빌드(`prototype/frontend/dist`)
2. **Python 3.13** 및 잠금된 백엔드·RAG 패키지 일괄 설치(`uv sync --locked --python 3.13`)
3. `.env` 자동 로드, 포트 충돌 자동 회피(`8765` → `8766~8775`), 서버 시작 후 브라우저 자동 열기

- **Windows 바탕화면 바로가기 생성(선택):** `.\start-reportanchor.bat -CreateShortcut`
- **상세 실행 옵션**(`-NoBrowser`/`--no-browser`, `-Port`/`--port`, `-RebuildFrontend`/`--rebuild-frontend`): [prototype/README.md](../../prototype/README.md) 참고
- **선택형 VLM/OCR 파이프라인(`docling`, `easyocr`, `torch`):** 기본 앱과 분리된 별도 VLM 환경에서 관리한다([VLM 통합 가이드](../../docs/vlm-integration.md)).

### 5. 수동 설치 · 실행 (Linux / 개발자용)

```bash
UV_LINK_MODE=copy uv sync --locked --python 3.13
cd prototype/frontend && npm ci && npm run build
cd ../backend && ../../.venv/bin/python -m reportanchor
```

### 6. 레거시 RAG 데모 CLI (선택)

기존 `v2` 단독 데모도 그대로 실행할 수 있다.

```bash
python scripts/run_rag_demo.py
```

상세 옵션은 [실행 안내](../../docs/rag-demo-ui.md)와 [웹 작업실 가이드](../../docs/web-workspace.md)를 참고한다.

## 사용 예시

1. 왼쪽 자료함에서 PDF 문서를 추가·선택한다.
2. 자연어로 질문하거나(질의·검증 모드) 모델 없이 키워드 검색(검색 모드)을 실행한다.
3. 답변 속 `[1]`, `[2]` 각주나 페이지 링크를 클릭해 왼쪽 PDF의 해당 페이지와 강조된 원문 블록을 바로 대조한다.

예를 들어 공개 KISTEP 2025 사업계획서(`조달재원 출연금`, PDF 109쪽)에서 **2024년 2,607 / 2025년 2,638 / 증감 31백만원**을 원문 표와 직접 확인할 수 있다.

### 다른 요청 유형

- **주장 검증(T-04):** "2025년 경상운영비는 34백만원 늘었다."처럼 문장을 쓰면 이를 뒷받침하거나 반박하는 원문 근거를 보여 준다.
- **문서 전체 요약(T-05):** "이 보고서가 무슨 문서인지 알려줘"라고 물으면 선택한 문서마다 목적·구성·핵심 내용을 페이지 링크와 함께 정리한다.
- **예산 의사결정 지원(파일럿):** 의사결정 지원 파일럿을 켜면 "2025년 경상운영비를 4,550백만원 이내로 유지할 수 있어?" 같은 비교에서 상한을 만족하는 시나리오, 문서에 적힌 변동 사유(있는 경우), 다음에 확인할 항목을 함께 보여 준다.

## 문서 안내

| 문서 | 내용 |
|---|---|
| [Query Agent MVP](../../docs/query-agent-mvp.md) | N-10 → Big Node → N-11 최상위 실행 구조 |
| [문서 처리 파이프라인](../../docs/document-pipeline.md) | 파싱·청킹·색인·검색 및 단계별 저장 구조 |
| [로컬 데몬·사내 AI·DB·백업](../../docs/local-daemon-and-deployment.md) | 로컬 웹앱, 단일 Python 데몬, 사내망 Ollama/API, SQLite 및 백업 |
| [아이디어 백로그](../../docs/idea-backlog.md) | 하네스 결정, 벤치마크 체계, 대화 문맥 관리 및 후속 과제 |
| [설계 리스크와 대응](../../docs/design-risks-and-mitigations.md) | 알려진 취약점과 대응 방침 |
| [프로토타입 가이드](../../prototype/README.md) | 로컬 React 19 + FastAPI 웹앱 실행 및 구조 안내 |
| [웹 작업실 가이드](../../docs/web-workspace.md) | 웹 작업실 화면 구성, 데이터 경로, CLI 옵션 |
| [T-01 가이드](../../docs/t01-document-qa.md) · [T-02 가이드](../../docs/t02-criteria-review.md) | 문서 질의·기준 검토 워크플로 |
| [Big Node 목록](../../docs/big-nodes/README.md) | T-01 ~ T-05 워크플로 설계 |
| [VLM 통합 가이드](../../docs/vlm-integration.md) | Docling/VLM 표·그림이 검색·검증·자료함으로 이어지는 방식 |
| [JM 계약 및 실행 방법](../../docs/js-contract-migration.md) | 자료구조와 API 계약 |
| [Zoro-1 파일럿 PRD](../../docs/zoro-pilot-prd.md) · [구현 노트](../../docs/zoro-pilot-implementation.md) | 의사결정 지원 파일럿 범위, 규칙, 측정 결과 |
| [Zoro-1 라벨링 안내](../../docs/zoro-labels/GUIDE.md) | 두 검토자가 파일럿 사례를 독립적으로 라벨링하는 방법 |
