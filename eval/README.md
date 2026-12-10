# ReportAnchor 성능 평가 하니스

실험 4개(표 구조 보존, 검색·재검색, 근거 검증, 전체 업무)를 같은 문서와 같은 라벨로 돌리고 채점한다.
설계와 지표 정의는 옵시디언 「성능 평가 설계」 문서를 따른다.

- 실행(`run_eval.py`)과 채점(`score.py`)을 나눴다. 실행은 원본 출력(JSONL)만 남기고, 채점은 그 파일과 라벨로만 계산한다.
- 엔진은 실제 백엔드를 프로세스 안에서 띄워 `/api/queries`를 그대로 부른다. 라우팅·여러 작업 실행·공개 결과 투영까지 앱과 같다. 사용자의 앱(8765)이나 그 자료함은 건드리지 않는다.
- 앱 코드에는 평가용 스위치가 없다. 비교군은 실행 중에만 엔진 구성 요소를 바꿔 끼운다(`harness/arms.py`).

## 폴더

| 경로 | 내용 | 커밋 |
|---|---|---|
| `docs.json` | 평가 문서 5개(D1 개발, D2~D5 held-out)와 PDF 해시 | O |
| `pdfs/` | 평가 PDF | X |
| `labels/questions.jsonl` | 업무 질문 라벨(실험 02·04). 형식은 `questions.example.jsonl` | O, **실행 전에** |
| `labels/claims.jsonl` | 통제된 주장 쌍(실험 03). 형식은 `claims.example.jsonl` | O, 실행 전에 |
| `labels/table_cells.jsonl` | 표 셀 정답(실험 01). KISTEP 16셀은 기존 픽스처에서 옮김 | O |
| `runs/<id>/` | 실행 결과, `meta.json`(엔진 커밋·모델·라벨 해시), `report.md` | 최종본만 `git add -f` |
| `.library/<추출기>/` | 추출된 자료함(실행 사이 재사용) | X |

## 준비

```bash
# 1) PDF를 docs.json의 이름으로 복사한다(예: D1)
cp "<KISTEP PDF>" eval/pdfs/D1_kistep_2025_plan.pdf
# 2) 해시 고정·라벨 형식 확인
python eval/run_eval.py check
# 3) (선택) 기존 임베딩 rubric 10문항을 질문 라벨로 옮기기
python eval/run_eval.py import-rubric
```

라벨은 시스템을 돌리기 전에 커밋한다. 실행 뒤 라벨이 바뀌면 `score.py`가 보고서에 경고를 남긴다.
표현 바꾸기 질문은 `rag/retrieval/query_expansion.py`의 동의어 사전을 보지 않고 쓴다.

## 실행

모델이 필요한 실험은 `--provider`·`--model`을 준다. Cloud 모델은 공개 문서에만 쓴다(`OLLAMA_API_KEY` 또는 앱에 저장한 키).

```bash
# 실험 02: 검색·문맥·재검색 추적 (모델 불필요, 1분 이내)
python eval/run_eval.py --run-id final retrieval

# 실험 01: 표 (b0 평문, b1 PyMuPDF find_tables, ours 표·그림 추출)
python eval/run_eval.py --run-id final tables --arm b0
python eval/run_eval.py --run-id final tables --arm b1
python eval/run_eval.py --run-id final --extractor vlm tables --arm ours

# 실험 04 (+03 실제 답변 층): 전체 앱 경로, 3회 반복
python eval/run_eval.py --run-id final --provider cloud --model deepseek-v4.1-flash agent --arm full --repeat 3
python eval/run_eval.py --run-id final --provider cloud --model deepseek-v4.1-flash agent --arm no-n03 --repeat 3

# 실험 03 통제 주장 쌍
python eval/run_eval.py --run-id final --provider cloud --model deepseek-v4.1-flash claims --arm full
python eval/run_eval.py --run-id final --provider cloud --model deepseek-v4.1-flash claims --arm no-n03

# 12-10 이전 정책(331bb9e: #60 과잉 차단 완화·#56 승인 단계 제거 전): 그 커밋의 체크아웃을 엔진으로 지정하고 --tag로 이름을 붙인다
git worktree add --detach ../ReportAnchor_pre1210 331bb9e
python eval/run_eval.py --run-id final --repo ../ReportAnchor_pre1210 --tag pre1210 \
  --provider cloud --model deepseek-v4.1-flash agent --repeat 3
```

- 중간에 멈추면 같은 명령을 다시 실행한다. 이미 끝난 (질문, 반복)은 건너뛴다.
- `--only D1` / `--only T-02` / `--only <qid>`로 일부만 돌릴 수 있다.
- 추출기를 바꾸면 자료함 폴더도 바뀐다(`.library/<추출기>`). 같은 추출 결과로 비교하려면 `--extractor`를 맞춘다.

## 채점

```bash
python eval/score.py claim-sheet eval/runs/final   # 실험 03: 주장 라벨링 시트
#   → eval/runs/final/exp03_claim_sheet.csv 의 label 열에 S(원문이 뒷받침) / U(아님)
python eval/score.py all eval/runs/final           # → report.md, scores.json
```

시트를 다시 만들어도 이미 적은 라벨은 (질문, 주장 문장) 기준으로 유지된다.

## 지표가 계산되는 방식(요약)

| 실험 | 판정 기준 |
|---|---|
| 01 | 셀 = (쪽, 행 머리 경로, 열 머리 경로, 값, 단위). 값은 정규화 후 일치, 머리는 strict(경로 전체 포함)·lenient(마지막 머리만). 단위는 정확/틀림/없음을 나눔 |
| 02 | 근거 = (쪽, 용어 묶음). 후보 기준(Recall@k, MRR)과 N-03에 넘어가는 문맥 기준(필수 근거 확보율)을 따로. 재검색은 실행률·구제율·표현 바꾸기 격차 |
| 03 | 실제 답변: 사람 라벨(S/U) × 공개 여부 → Unsupported Claim Rate, 과잉 보류율. 통제 쌍: T-04 판정 Macro-F1, 변형 유형별 탐지율 |
| 04 | 결과를 정답/오답/맞는 보류/과잉 보류로 나눠 Coverage, Selective Accuracy, Abstention Accuracy. 도구별 지표, 쪽 단위 인용 정확도, 지연 p50/p95 |

신뢰구간은 질문 단위 bootstrap 95%(1,000회, 시드 고정), 짝지은 비교는 McNemar 정확 검정이다.

## 테스트

```bash
python -m unittest discover -s eval/tests
```

모의 모델(백엔드 테스트의 `FakeOllama`)로 추출 → 검색 추적 → 앱 질의 → 채점 보고서까지 한 번에 확인한다.

## 릴리스 재현

실행 기준과 모델 식별은 [release-run.json](release-run.json), 결과/제약은 [benchmark-results.md](../docs/benchmark-results.md)에 있다. 최신 실험은 원격 master 기준과 별도 후보를 같은 이름 아래 덮어쓰지 않는다. 사람 검수 전에 일부 실험을 수행했으므로 탐색 실측으로 읽는다.

```bash
shasum -a 256 -c eval/labels/release-sha256.txt
python eval/run_eval.py check
python eval/run_eval.py --repo <baseline-checkout> --run-id release-retrieval --extractor pymupdf retrieval
python eval/run_eval.py --repo <baseline-checkout> --run-id release-e2e --extractor pymupdf --provider local --model qwen2.5:3b agent --arm full
python eval/run_eval.py --repo <baseline-checkout> --run-id release-e2e --extractor pymupdf --provider local --model qwen2.5:3b agent --arm no-n03
python eval/run_eval.py --repo <baseline-checkout> --run-id release-oracle --provider local --model qwen2.5:3b oracle --arm full
python eval/run_eval.py --repo <baseline-checkout> --run-id release-oracle --provider local --model qwen2.5:3b oracle --arm no-n03
python eval/release_gates.py eval/runs/release-gates/checks.json
python eval/release_report.py
python eval/release_figures.py
```

- PDF는 `docs.json`의 공개 링크에서 확보하고 같은 해시를 확인한다. D2~D5는 이번 실험 범위 밖으로, 파일을 임의로 대체하지 않는다. 행정안전부 PDF는 D6이다.
- 그림에만 `matplotlib`이 필요하며 제품 의존성에는 추가하지 않는다. 모의 실행은 별도 `smoke` 폴더에 남긴다.
- Docling 추출기 실측은 다음 명령의 형식을 따른다. Docling 사용 실패로 `pymupdf`로 돌아간 산출물은 구조 비교의 성공으로 계산하지 않는다.

```bash
HF_HUB_OFFLINE=1 python scripts/ingest_uploaded_pdf.py --extractor table-figure \
  --pdf eval/pdfs/D6_mois_2025_plan.pdf --out /tmp/ra-d6-docling --vlm-timeout 390
```

기존 `harness.tracing.engine_table_dump`에 출력 디렉터리의 chunks JSONL을 넣는다. 제품 앱에 검증 우회 옵션은 추가되지 않았다.
