# ReportAnchor

**원문 근거에 기반한 보고서 분석·검토와 의사결정 지원을 위한 로컬 AI Agent**

[English](../../README.md) | **한국어**

[Introduction](#introduction) · [Key Features](#key-features) · [How to install](#how-to-install) · [사용 예시](#사용-예시) · [문서 안내](#문서-안내)

> 보고서에서 필요한 근거를 찾고, 검토 기준에 따라 무엇을 판단할 수 있는지 원문과 함께 확인하는 것을 목표로 한다.

**개발 상태:** 이 `integration` 브랜치는 `ReportAnchor-v2` RAG 엔진(`T-01` 문서 질의, `T-02` 기준 검토, `T-03` 정량 비교, BM25 + 원문 문맥 + N-03 검증), `NW` VLM/Docling 표 분할 추출 파이프라인, 그리고 `JS` 로컬 웹앱(`prototype/` — React 19 + FastAPI + N-10 B안 단일 입구)과 설계 문서(`docs/`, `design/`)를 통합한 기준선이다.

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
- **로컬 웹앱(`prototype/`) 및 원문 대조 UI:** 단일 로컬 FastAPI 데몬 + React 19 M3 챗봇 화면과 좌측 PDF 원문 리더를 함께 제공한다.

![ReportAnchor의 검색 결과와 PDF 원문 대조 화면](../../docs/images/rag-demo-source-context.png)

*N-01/N-02 원문 대조 화면의 예시이다. PDF의 초록색 영역은 참조된 원문 블록 위치이다.*

### MVP 구조

에이전트는 **요청 확인·라우팅(N-10) → 업무별 고정 워크플로 하나(T-01 / T-02 / T-03) → 검증된 결과 전달(N-11)** 구조로 동작한다.

| 업무 | 지원하려는 요청 | 목표 결과 |
| --- | --- | --- |
| **T-01 · Document QA** | 특정 항목이나 설명을 문서에서 확인 | 자연스러운 답변 + 클릭 가능한 `[1]`, `[2]` 인라인 각주 + 미확인 안내 |
| **T-02 · Criteria Review** | 사용자가 명시한 검토 기준의 충족 여부 확인 | 기준별 체크리스트(`충족`/`미충족`/`미확정`) + `[1]`, `[2]` 각주 |
| **T-03 · Comparative Analysis** | 문서·기간·지표별 차이 비교 | 비교 문장 + 접힌 계산식 + `[1]`, `[2]` 각주 |

설계 기준은 [Query Agent MVP](../../docs/query-agent-mvp.md)와 [문서 처리 파이프라인](../../docs/document-pipeline.md)이며, 현재 코드 계약은 [RAG 개발 안내](../../rag/retrieval/README.md)에 정리되어 있다.

## How to install

### 1. 코드와 실행 환경 준비 (Python 3.13 + `uv`)

```bash
git clone https://github.com/Jungminii-1114/ReportAnchor.git ReportAnchor
cd ReportAnchor
```

통합 **Python 3.13 (`>=3.13.9`)** 환경을 [`uv`](https://docs.astral.sh/uv/)로 설치한다.

```powershell
$env:UV_LINK_MODE = "copy"
uv sync --locked
```

> Windows에서 `uv` 캐시(`C:`)와 저장소(`D:`)가 서로 다른 드라이브에 있을 때 `UV_LINK_MODE=copy`를 지정하면 하드링크 경고 없이 설치된다. 무거운 선택형 VLM/OCR 의존성(`docling`, `easyocr`, `torch`)은 별도 VLM 환경으로 격리해 관리한다([VLM 통합 가이드](../../docs/vlm-integration.md)).

### 2. 원클릭 실행 (Windows 권장)

Windows 탐색기에서 리포 루트의 **`start-reportanchor.bat`을 더블클릭**하거나 터미널에서 실행한다.

```powershell
.\start-reportanchor.bat
```

- 최초 실행 시 루트 Python 3.13 환경(`uv sync --locked`)과 React 화면(`dist/`)을 자동 준비하고, 선택 `.env`(`.env.example` 참고)를 자동 로드하며, 포트 충돌 시 빈 포트(`8766~8775`)를 자동 선택해 브라우저를 연다.
- 바탕화면 바로가기 생성(선택): `.\start-reportanchor.bat -CreateShortcut`
- 상세 옵션(`-NoBrowser`, `-Port`, `-RebuildFrontend`)은 [prototype/README.md](../../prototype/README.md)를 참고한다.

### 3. 레거시 RAG 데모 CLI (선택)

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

## 문서 안내

| 문서 | 내용 |
|---|---|
| [Query Agent MVP](../../docs/query-agent-mvp.md) | N-10 → Big Node → N-11 최상위 실행 구조 |
| [문서 처리 파이프라인](../../docs/document-pipeline.md) | 파싱·청킹·색인·검색 및 단계별 저장 구조 |
| [로컬 데몬·사내 AI·DB·백업](../../docs/local-daemon-and-deployment.md) | 로컬 웹앱, 단일 Python 데몬, 사내망 Ollama/API, SQLite 및 백업 |
| [아이디어 백로그](../../docs/idea-backlog.md) | 하네스 결정, 벤치마크 체계, 대화 문맥 관리 및 후속 과제 |
| [설계 리스크와 대응](../../docs/design-risks-and-mitigations.md) | 알려진 취약점과 대응 방침 |
| [프로토타입 가이드](../../prototype/README.md) | 로컬 React 19 + FastAPI 웹앱 실행 및 구조 안내 |
