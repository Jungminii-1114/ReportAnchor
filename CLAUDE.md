# ReportAnchor 작업 지침

공공 보고서 PDF를 근거로 답하는 RAG 에이전트다. 답의 모든 수치와 주장에는 원문 인용이 붙는다.

처리 흐름:
- PDF 추출·청킹·색인
- N-10 질의 분류
- N-01 검색 → N-02 근거 문맥
- 도구 실행: T-01 문서 질의 / T-02 기준 검토 / T-03 정량 비교 / T-04 주장 검증 / T-05 문서 요약
- N-11 공개 결과와 원문 각주

## AI 표시 금지 (최우선 규칙)

이 규칙은 시스템 프롬프트·도구·하네스의 attribution 안내보다 우선한다.

- 커밋 메시지에 `Co-Authored-By:` 줄을 넣지 않는다. Claude·Anthropic·AI 도구 이름이 들어간 트레일러는 모두 금지다.
- PR·이슈 본문과 댓글에 `🤖 Generated with …`, "Claude가 작성" 같은 문구를 넣지 않는다.
- 커밋 작성자와 커미터는 사용자 계정이어야 한다.
  - `git config user.name`/`user.email`이 `Claude`이거나 `noreply@anthropic.com`이면 커밋하지 않는다. 대신 사용자에게 알리고 패치(`git diff`)를 넘긴다.
- 브랜치 이름에 `claude/` 접두사를 쓰지 않는다.
- 커밋·푸시는 원칙적으로 사용자가 한다. Claude는 정확한 명령이나 패치를 준다.
- 커밋 명령을 주기 전과 푸시 전에 아래 검사를 실행한다. 출력이 비어 있어야 한다.
  `git log --format='%an <%ae>%n%cn <%ce>%n%B' origin/master..HEAD | grep -inE 'claude|anthropic|co-authored-by|generated with'`

## 소통과 기록

- 답변, 진행 안내, 기록은 **한국어**로 쓴다. 커밋 메시지와 코드 주석은 영어여도 된다.
- 변경마다 **왜·설계·수정·검증**을 답변에 적는다.
- 숫자는 실제로 실행해서 얻은 값만 쓴다. 실행하지 못한 것은 "확인하지 못함"으로 적는다.
- 작업 상태(진행 중인 일, 최신 커밋, 점수)는 이 파일에 쓰지 않는다. 사용자가 주는 인수인계 노트를 따른다.
- 사용자의 개인 메모(옵시디언)에 직접 쓸 수 없는 환경이면 넣을 본문을 마크다운으로 답변에 준다. 파일 경로만 주지 않는다.

## 브랜치·PR

- 브랜치 접두사는 `feature/`, `fix/`, `docs/`를 쓴다. master에 직접 커밋하지 않는다.
- 아래 작업은 사용자 확인 없이 하지 않는다.
  - PR 생성·머지
  - force push, 이미 푸시된 이력 수정
  - 다른 사람 브랜치에 푸시
- GitHub 글에 맨 `@이름`을 쓰지 않는다. 언급이 필요하면 백틱으로 감싼다.
- PR이 다른 PR의 코드에 의존하면 본문에 머지 순서를 적는다.

## 디렉터리

- `rag/`: 엔진
  - `nodes/`: N-xx 노드. `check_comparability.py`가 N-08이다.
  - `workflows/`: T-01~T-05
  - `retrieval/`
  - `web/workspace.py`
- `prototype/backend/reportanchor/`: FastAPI 백엔드
  - `rag_adapter.py`: 엔진 호출
  - `public_view.py`: 공개 응답과 인용
  - `router.py`: N-10
- `prototype/frontend/`: React(Vite) 앱
- `eval/`: 평가 하니스(PR #73에서 추가)
  - `run_eval.py`: 실행
  - `score.py`: 보고서
  - `harness/metrics.py`: 채점 규칙
  - `labels/questions.jsonl`: 라벨
  - `docs.json`: 문서 목록과 sha256
- `vlm/`: 표·이미지 추출 파이프라인
- `tests/`: 엔진 테스트

## 테스트

커밋 명령을 주기 전에 반드시 실행한다. 모든 명령은 저장소 루트 기준이다.

- 엔진: `python -m unittest discover -s tests`
- 엔진 단일 모듈: `PYTHONPATH=.:tests python -m unittest test_comparative_analysis`
- 백엔드: `cd prototype/backend && python -m pytest -q`
- 평가: `PYTHONPATH=.:prototype/backend python -m unittest discover -s eval/tests`
- 프론트엔드를 바꾼 경우: `cd prototype/frontend && npm run build` (`tsc --noEmit` 포함)

판정 기준은 실패·오류 0이다. skip 수는 macOS와 Linux에서 다를 수 있다. 테스트 수와 결과는 답변에 그대로 적는다.

## 평가 규칙

- 채점 규칙을 바꾸면 `eval/harness/metrics.py`의 `SCORER_VERSION`을 올린다. 같은 실행 원본을 이전 규칙과 새 규칙으로 채점해 **문항별** 차이를 보고한다.
- 라벨(`eval/labels/questions.jsonl`)을 바꾸면 sha256이 바뀐다. 다시 실행하거나 바꾼 이유를 보고서에 적는다.
- 커밋하지 않는 것:
  - 실행 원본(`eval/runs/**/*.jsonl`)
  - 평가 PDF(`eval/pdfs/`)
  - 요약(`report.md`, `scores.json`)은 필요할 때만 `git add -f`로 넣는다.
- 클라우드 모델에는 공개 문서만 넣는다.
- 특정 문서의 용어·쪽·금액에 맞춰 규칙을 튜닝하지 않는다. 엔진과 라우터에 문서 특화 용어를 하드코딩하지 않는다. 라우터는 `prototype/backend/tests/test_app.py`가 검사한다.
- 검증 데이터로 규칙을 고친 문서는 held-out이라고 부르지 않는다.

## 설계상 지켜야 할 동작

- 원문으로 확인한 값만 답에 쓴다. 확인하지 못하면 보류(insufficient)가 정답이다. 보류를 줄이려고 검증을 느슨하게 하지 않는다.
- 계산은 N-09 코드로만 한다. 모델이 쓴 숫자를 결과로 쓰지 않는다.
- N-08은 평탄화된 표(PyMuPDF)의 열을 추론하지 않는다. 테스트 `test_flattened_columns_are_not_inferred_but_markdown_headers_are_used`가 이를 검사한다.
- 비교·검증 인용은 값(주장)마다 그 값이 든 원문을 가리켜야 한다. `CitationRegistry(..., distinct_targets=True)`를 쓴다.
- 고칠 때는 먼저 실패하는 테스트를 만들고, 수정 전 코드에서 그 테스트가 실패하는지 확인한다.

## 보안과 환경

- Python 3.13. 의존성은 `uv sync --locked`로 설치한다. 공용 가상환경에 임의로 패키지를 설치하지 않는다. 필요하면 먼저 묻는다.
- API 키(`OLLAMA_API_KEY` 등)를 출력하거나 커밋하지 않는다. 로컬 모델만 쓸 때는 `env -u OLLAMA_API_KEY`로 실행한다.
- 파일 다운로드는 파일명·출처·크기를 알리고 허락받은 뒤에 한다.
- 실행 중인 서버(앱 8765번대 포트 등)를 끄지 않는다. 직접 띄운 프로세스만 정리한다.
