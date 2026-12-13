# ReportAnchor 성능 평가 하니스

실험 4개(표 구조 보존, 검색·재검색, 근거 검증, 전체 업무)를 같은 문서와 같은 라벨로 돌리고 채점한다.
설계와 지표 정의는 옵시디언 「성능 평가 설계」 문서를 따른다.

- 실행(`run_eval.py`)과 채점(`score.py`)을 나눴다. 실행은 원본 출력(JSONL)만 남기고, 채점은 그 파일과 라벨로만 계산한다.
- 엔진은 실제 백엔드를 프로세스 안에서 띄워 `/api/queries`를 그대로 부른다. 라우팅·여러 작업 실행·공개 결과 투영까지 앱과 같다. 사용자의 앱(8765)이나 그 자료함은 건드리지 않는다.
- 앱 코드에는 평가용 스위치가 없다. 비교군은 실행 중에만 엔진 구성 요소를 바꿔 끼운다(`harness/arms.py`).

## 폴더

| 경로 | 내용 | 커밋 |
|---|---|---|
| `docs.json` | 기본 평가 문서 6개(D1-D5 개발, D6 검증)와 PDF 해시 | O |
| `packs/<이름>/` | 문서별 공개 주소와 해시, 평가에 사용할 라벨(선택) | PDF 제외 |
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

## 문서 팩으로 교체하기

`--pack`을 생략하면 기존 `eval/docs.json`과 `eval/labels/`를 쓴다.
[diverse_h1_h6](packs/diverse_h1_h6/README.md)는 질문·주장·표 셀이 있는 6종이고,
[heldout_u2_u8](packs/heldout_u2_u8/README.md)는 라벨 없이 시각 요소와 스캔 쪽을 확인하는 4종이다.

1. 새 폴더에 `docs.json`을 만든다. 문서 키마다 `file`(목록 파일 기준 상대 경로), `split`, `url`, `sha256`을 적는다. 게시물 주소가 있으면 `source_url`에도 적는다. PDF는 로컬 `pdfs/`에만 둔다.
2. 필요한 파일만 `labels/`에 둔다. `questions.jsonl`, `claims.jsonl`, `table_cells.jsonl`, `figures.jsonl`의 문서 키를 새 목록과 맞춘다. 빠진 라벨은 기본 팩에서 가져오지 않는다.
3. 아래처럼 실행과 채점에 같은 팩을 지정한다. 두 스크립트 모두 `--docs`, `--questions`, `--claims`, `--cells`, `--figures`를 주면 해당 경로만 바꾼다. 실행기에서 `--extractor`와 `--run-id`는 명령 앞에 둔다.

```bash
python eval/run_eval.py --pack eval/packs/diverse_h1_h6 check
python eval/run_eval.py --pack eval/packs/diverse_h1_h6 --extractor pymupdf --run-id h tables --arm ours
python eval/run_eval.py --pack eval/packs/diverse_h1_h6 --extractor pymupdf --run-id h retrieval
python eval/score.py all eval/runs/h --pack eval/packs/diverse_h1_h6
```

같은 팩의 `tables --arm ours`, `retrieval`, `agent`, `claims`에 같은 `--extractor`와 `--run-id`를 쓴다.
`--library`를 지정했다면 그 경로도 맞춘다. 자료함 `eval/.library/<추출기>/`에 SHA-256이 같은 PDF가 있으면 다시 추출하지 않는다.
추출기나 문서 구성이 바뀌면 새 실행 폴더를 쓴다. `--run-id`를 생략하면 날짜와 커밋 뒤에 팩 이름을 붙인다.
`pymupdf`는 평문 기준선이다. 표와 그림을 추출한 자료함을 평가할 때는 해당 자료함의 추출기를 지정한다.

첫 실행 때 `pack_identity.json`에 팩 이름과 경로, 전체 문서 키와 문서별 SHA-256을 저장한다.
팩으로 실행한 결과는 이어서 실행하거나 채점할 때도 같은 `--pack`과 `--docs`를 사용한다. 팩이나 문서 키, 해시가 다르면 결과를 쓰기 전에 멈춘다.
팩 없이 실행한 경우 문서 목록은 참고용이다. 채점할 때 `--docs`를 생략할 수 있고, 기록 파일이 없는 이전 실행도 경고 후 처리한다.
팩의 일부 문서만 확인하려면 `--only U2`처럼 문서 키를 지정한다. `tables`는 같은 비교군의 덤프를 교체하므로 일부만 실행할 때는 별도 실행 이름을 쓴다.

### 시각 요소와 통합 채점

`docs.json`의 문서 항목에 `"visual_type_pages": {"chart": [2], "workflow": [5]}, "scan_pages": [6]`처럼
PDF 첫 쪽을 1로 세어 적는다. 키워드와 개체명까지 확인하려면 `labels/figures.jsonl`에 한 줄씩 추가한다.

```json
{"doc":"A","page":2,"visual_type":"chart","keywords":[["증가율","증감률"],"2025"],"entities":["서울"]}
```

`tables --arm ours`는 표 셀과 함께 자료함의 그림 관찰값·설명, 표, 영역, OCR 텍스트를 저장한다.
`score.py figures`는 시각 요소만, `score.py tables`는 표와 시각 요소를, `score.py all`은 여기에 검색·주장 검증·답변·인용 결과까지 모아 채점한다.
채점에는 실행 폴더의 기록 파일과 JSONL, 팩만 필요하다. PDF를 열거나 모델을 호출하지 않는다.

- `doc_ids`에는 실행 폴더에 결과가 있는 문서만 표시한다. 팩 채점에서 문서나 쪽의 결과가 없으면 `missing_doc_ids`, `missing_pages`에 기록하고 채점 대상(`n`)과 실패율 계산에서 뺀다. `missing_count`는 표에서는 누락된 정답 셀 수, 시각 요소에서는 누락된 쪽 수다. 팩 없이 표를 채점할 때는 기존 방식대로 문서 결과가 있으면 누락된 쪽의 셀도 분모에 넣는다.
- 결과가 있는 쪽에서만 `failure_count`를 센다. 표에서는 정답 값을 찾지 못한 셀 수다. 시각 요소에서는 비어 있지 않은 구조화 블록이 하나도 없는 쪽 수다. 일반 본문과 빈 그림 표시는 블록으로 세지 않는다. 같은 문서의 같은 쪽은 한 번만 센다. 블록이 있는 쪽의 비율은 `block_coverage`, 없는 쪽의 비율은 `failure_rate`다. `failed_pages`에는 실패한 쪽을 기록한다. `by_type`은 유형별로 같은 기준을 적용한다.
- `keyword_coverage`와 `entity_coverage`는 해당 쪽에서 찾은 용어 묶음의 비율이다. 안쪽 배열은 하나만 맞아도 된다. 라벨이 없으면 두 값은 `null`이다. 블록 생성률만으로 내용의 정확도를 판단할 수 없다.
- 팩을 쓰면 보고서와 `scores.json`, `summary.json`에 `pack_name`, `pack_dir`(저장소 상대 경로 또는 외부 폴더 이름), `doc_ids`를 남긴다. `all`은 결과가 있는 항목만 `tables`, `figures`, `retrieval`, `verification`, `agent`에 담는다. 개별 채점은 그 항목으로 JSON을 다시 쓰므로 통합 결과는 마지막에 `all`로 만든다.

## 실행

모델이 필요한 실험은 `--provider`·`--model`을 준다. Cloud 모델은 공개 문서에만 쓴다(`OLLAMA_API_KEY` 또는 앱에 저장한 키).

```bash
# 실험 02: 검색·문맥·재검색 추적 (기본 BM25는 모델 불필요, 1분 이내)
python eval/run_eval.py --run-id final retrieval

# 같은 질문을 하이브리드 검색으로 비교 (임베딩 모델 필요)
python eval/run_eval.py --run-id final --tag hybrid --retrieval-mode hybrid --reranker-mode lexical retrieval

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
- `retrieval`·`agent` 앞에 `--retrieval-mode {bm25,dense,hybrid}`와 `--reranker-mode {none,lexical,ollama,cross_encoder}`를 지정할 수 있다. 생략하면 `REPORTANCHOR_RETRIEVAL_MODE`(기본 `bm25`)와 `REPORTANCHOR_RERANKER_MODE`(기본 `lexical`)를 따른다. 같은 실행 폴더에서 설정을 비교할 때는 `--tag`를 다르게 준다.
- 두 실험의 `meta.json`에는 실행별로 `retrieval_mode`, `reranker_mode`, `embed_model`, `dense_fallback_count`를 기록한다. 이번 실행에서 밀집 검색 대신 BM25를 사용한 질문을 반복별로 한 번씩 센다. 진단용으로만 실행한 확장 검색은 제외한다.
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
| 02 | 근거 = (쪽, 용어 묶음). 후보 기준(Hit@k, Evidence Recall@k, MRR)과 N-03에 넘어가는 문맥 기준(필수 근거 확보율)을 따로. 재검색은 실행률·구제율·표현 바꾸기 격차 |
| 03 | 실제 답변: 사람 라벨(S/U) × 공개 여부 → Unsupported Claim Rate, 과잉 보류율. 통제 쌍: T-04 판정 Macro-F1, 변형 유형별 탐지율 |
| 04 | 결과를 정답/오답/맞는 보류/과잉 보류로 나눠 Coverage, Selective Accuracy, Abstention Accuracy. 도구별 지표, 쪽 단위 인용 정확도, T-03 값별 인용, Citation Coverage, 지연 p50/p95 |

신뢰구간은 질문 단위 bootstrap 95%(1,000회, 시드 고정), 짝지은 비교는 McNemar 정확 검정이다. 반복 없는 성공률에는 Wilson 95% 구간을 함께 적는다.

### 채점 규칙 버전 2 (`SCORER_VERSION = 2`)

보고서와 `scores.json`에 버전을 적는다. 규칙을 바꾸면 버전을 올리고 전후 점수를 함께 보고한다.

| 지표 | 정의 |
|---|---|
| Hit@k | 상위 k개 후보에 필수 근거가 하나라도 있는 질문의 비율. **버전 1 표의 `Recall@k`와 같은 값이며 이름만 바꿨다.** 근거 하나만 찾아도 1이므로 재현율이 아니다 |
| Evidence Recall@k | 질문마다 필수 근거 중 상위 k개에서 찾은 비율을 구해 평균한다. 같은 근거를 여러 후보가 맞혀도 한 번만 센다 |
| all@k | 필수 근거를 상위 k개에서 모두 찾았는가 |
| 문서 일치 | 후보 청크 ID의 `doc_<PDF sha256 앞 16자>`를 `docs.json`으로 문서 키(D1…)로 바꾼다. 근거에 `doc`이 있으면 그 문서, 없으면 질문의 `doc_ids` 문서여야 맞힌 것으로 센다. 문서를 모르는 청크는 문서를 보지 않는다 |
| `gold_number_presence` (T-03) | 정답 숫자가 답변 글에 모두 나오는가. 버전 1의 `numbers_correct`와 같은 값이다. 부정문·다른 연도도 통과하므로 '정답'이 아니라 '존재' 지표다 |
| `value_citation_ok` (T-03) | 비교 문장에 나온 원문 정답 숫자마다, 그 문장의 인용 중 정답 문서·정답 쪽이면서 인용문에 그 숫자가 든 것이 있는가. 근거 용어에 없는 계산값(차이)은 보지 않는다. 비교 블록이 없으면 `None` |
| T-03 엄격 통과 | 쪽 precision·recall이 1.0이고 `value_citation_ok`가 참. `value_citation_ok`가 `None`이면 버전 1처럼 `quote_recall` 1.0을 요구한다 |
| Citation Coverage | 답한 결과에서 숫자가 든 답변 문장 중 인용이 하나 이상 붙은 비율. 비교 블록의 `차이는`·`증감률은` 계산 문장은 뺀다 |

숫자 경계 검사(`_numbers_present`, `value_citation_ok`)는 공백을 한 칸으로 남긴 채 찾는다. 공백을 지우면 표 한 줄 `2,607 2,638`이 `26072638`로 붙어 `2,638`을 찾지 못한다.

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

- PDF는 `docs.json`의 공개 링크에서 확보하고 같은 해시를 확인한다. D2-D5는 이번 실험 범위 밖으로, 파일을 임의로 대체하지 않는다. 행정안전부 PDF는 D6이다.
- 그림에만 `matplotlib`이 필요하며 제품 의존성에는 추가하지 않는다. 모의 실행은 별도 `smoke` 폴더에 남긴다.
- Docling 추출기 실측은 다음 명령의 형식을 따른다. Docling 사용 실패로 `pymupdf`로 돌아간 산출물은 구조 비교의 성공으로 계산하지 않는다.

```bash
HF_HUB_OFFLINE=1 python scripts/ingest_uploaded_pdf.py --extractor table-figure \
  --pdf eval/pdfs/D6_mois_2025_plan.pdf --out /tmp/ra-d6-docling --vlm-timeout 390
```

기존 `harness.tracing.engine_table_dump`에 출력 디렉터리의 chunks JSONL을 넣는다. 제품 앱에 검증 우회 옵션은 추가되지 않았다.
