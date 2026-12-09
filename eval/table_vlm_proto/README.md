# 안 B 표·그림 벤치마크

저장소 루트에서 PowerShell을 열고 `.venv-vlm\Scripts\python.exe`로 실행한다. 벤치마크 의존성은 이 Python 3.12 가상 환경에 설치한다. `requirements.txt`의 안내에 따라 CPU용 PyTorch를 먼저 설치한다.

```powershell
uv venv .venv-vlm --python 3.12
uv pip install --python .venv-vlm/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-vlm/Scripts/python.exe -r eval/table_vlm_proto/requirements.txt
```

## 코퍼스와 실행

`fetch_corpus --tier`에 사용할 티어를 지정하면 공개 문서와 벤치마크 입력을 `data/raw/bench/`에 받는다. 처음 실행할 때 Docling 모델도 필요하다. `standard`와 `full`의 KoPub 실험은 QA·annotations 파일을 로컬에서 읽고, corpus의 `text` 열과 후보 쪽 이미지에 필요한 row group을 원격 parquet에서 읽어 캐시한다.
코퍼스 다운로드는 영구 HTTP 실패를 `fetch_report.json`에 기록하고, 다음 실행에서 유효한 캐시가 없으면 다시 요청한다. `--skip-failed`를 지정하면 직전 보고서에서 파일 경로와 URL이 같은 영구 HTTP 실패를 건너뛰며, 건너뛴 항목이 있으면 종료 코드 1을 반환한다.

```powershell
.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.fetch_corpus --tier quick
.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.fetch_corpus --tier standard
.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.fetch_corpus --tier full

.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.runner --tier quick --mock-vlm
.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.runner --tier standard --mock-vlm
.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.runner --tier full --mock-vlm --out data/raw/bench/runs/full_mock
```

- `quick`은 지정된 공개 문서 쪽과 소형 KDoc·KoOCR 표본을 처리한다. `standard`는 문서 쪽과 표본을 확대하고, 기본값으로 KoPub 도메인당 20문항과 K-DTCBench 범주당 20문항을 평가한다. `full`은 해당 티어의 문서 전체 쪽과 데이터셋 전체를 평가한다.
- `--only-docs`에 쉼표로 구분한 문서 ID를 지정할 수 있다. `--max-kdoc`과 `--max-koocr`로 각각 KDoc PDF와 KoOCR 이미지 수를 줄일 수 있다.
- `--kopub-per-domain N`은 도메인당 질문 수, `--kopub-top-k K`는 질문당 후보 쪽 수(기본 10), `--kdtc-per-category N`은 범주당 문항 수를 지정한다. 질문·문항 수는 `0`이면 해당 실험을 끄고 `-1`이면 티어 기본값을 사용한다.
- `--mock-vlm`은 실행 흐름을 확인하기 위한 모의 응답을 쓴다. 모드 옵션을 생략하면 VLM 응답 캐시만 쓴다. `--dry-run`은 캐시에 없는 VLM 요청을 `dry_run_requests.jsonl`에 기록한다. 실제 Ollama Cloud 호출은 `--live-vlm`을 명시한 경우에만 수행한다.
- `--think off`(기본값)는 Ollama의 thinking을 끈다. `--think on`은 thinking을 켜고, `--think default`는 서버 기본 설정을 따른다. `--num-predict N`은 최대 생성 토큰 수를 지정하며 기본값은 `16384`다.
- `--concurrency N`으로 1계층 VLM 작업, KoOCR, 합성 이미지 표·차트, K-DTCBench, KoPub 쪽 메타데이터의 작업 스레드 수를 지정한다. 기본값은 `3`이고 `1`이면 순차 실행한다. 1계층의 Docling 변환은 직렬로 처리한다.

### Standard-Compact

`standard`에서 KoPub 도메인당 10문항과 질문당 후보 10쪽을 사용한다. VLM 요청은 약 1,200회로 예상하며, 실제 호출 수는 캐시 적중과 후보 쪽 중복에 따라 달라진다. `--concurrency 3`은 Ollama Cloud의 동시 요청 한도에 맞추며 1계층에도 적용된다.

```powershell
.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.runner --tier standard --kopub-per-domain 10 --kopub-top-k 10 --concurrency 3 --live-vlm --out data/raw/bench/runs/standard_compact
```

VLM 지시문은 영어로 작성된다. 프롬프트가 응답 캐시 키에 포함되므로 영어 프롬프트로 보내는 첫 요청은 이전 한국어 프롬프트의 응답 캐시를 재사용할 수 없다.

### KoPub 검색 지표

VLM 후보는 질문별 글자 BM25 검색에서 점수가 양수인 상위 최대 K쪽이다. 후보 재현율은 이 후보에 포함된 정답 쪽의 비율이다. 쪽 메타데이터 캐시는 질문 간에 공유하며, 재검색에는 해당 질문의 후보 메타데이터만 적용한다.

글자만, 글자+관찰값, 글자+관찰값+설명 조건마다 양수 점수 쪽 뒤에 0점 쪽을 문서 순서대로 붙여 전체 쪽의 순위를 구한다. Recall@1·@3·@5는 각 순위 범위 안에 든 서로 다른 정답 쪽의 비율이며, MRR은 첫 정답 쪽 순위의 역수를 문항별로 구해 평균한 값이다.

보고서는 전체와 질문 유형(cross/text/visual)별로 성공 항목 기준 및 예정 전체 기준 점수를 보여 준다. 예정 전체 기준은 계산된 지표에 대해 실패·누락 항목에 0점을 적용한다. 후보가 5쪽 이하이면 Recall@5에 후보 안 재정렬 효과가 가려지므로 Recall@1, Recall@3, MRR로 순위 개선을 확인한다.

## 재개와 출력

중단한 명령을 같은 `--out`과 입력·모델 옵션으로 다시 실행하면 저장된 작업 단위를 재사용한다. `--retry-errors`를 붙이면 실패·부분 실패 단위를 다시 계산한다. 성공한 하위 VLM 응답은 요청 캐시에서 재사용한다. 첫 실행과 같은 대상 범위를 쓴다. 대상 또는 모델 설정을 바꿀 때는 새 `--out`을 지정한다.

영어 프롬프트 전환 전에 만든 실행(예: `full_live`)은 일반 재실행과 `--retry-errors` 모두 재개할 수 없다. `run_plan.json`에 VLM 프롬프트 해시가 없거나 현재 해시와 다르면 새 `--out` 폴더에서 시작한다. 다음 예시는 새 `standard_compact` 실행을 시작하고 같은 설정으로 실패 항목을 재시도한다.

```powershell
.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.runner --tier standard --kopub-per-domain 10 --kopub-top-k 10 --concurrency 3 --live-vlm --out data/raw/bench/runs/standard_compact
.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.runner --tier standard --kopub-per-domain 10 --kopub-top-k 10 --concurrency 3 --live-vlm --retry-errors --out data/raw/bench/runs/standard_compact
```

`--report-only`는 영어 프롬프트 전환 전에 만든 실행에도 사용할 수 있다. 기존 출력의 `run_plan.json`과 `unit_fingerprints.jsonl`을 사용해 보고서를 다시 만든다. 현재 매니페스트나 입력 인덱스를 다시 읽거나 모델을 호출하지 않는다. fingerprint가 불일치하는 체크포인트는 보고서에 표시한다.

```powershell
.\.venv-vlm\Scripts\python.exe -m eval.table_vlm_proto.runner --report-only --out data/raw/bench/runs/full_live
```

KoPub 요약 체크포인트(`l3_kopub_summary/run`)의 fingerprint에 지표 버전을 포함한다. 재개 가능한 실행에서 지표 버전이 바뀌면 요약을 다시 계산하고 성공한 쪽 메타데이터 체크포인트와 가용한 VLM 응답 캐시를 재사용한다. 이전 체크포인트를 `--report-only`로 읽을 때 새 지표는 `-`로 표시한다.

기본 출력 폴더는 `data/raw/bench/runs/<tier>_<mode>/`이다.

- `metrics.json`, `report.md`에 계층별 지표, 예정·완료·실패·누락 수, 계산·재사용 단위 수를 기록한다. `progress.log`에는 실행 진행 상황을, `vlm_stats_total.json`에는 이 출력 폴더에서 실행한 VLM 작업 통계의 누적 합계를 저장한다.
- `units/`에 작업 단위별 체크포인트를, `docs/`에 문서별 JSON·Markdown·근거 JSONL을 저장한다. `layer2_items.json`과 `layer3_kopub_rows.json`은 해당 평가의 항목별 결과를 담는다.
- 2계층 보고서는 이미지 표와 합성 차트에서 응답 성공 항목의 점수와 전체 평가 대상의 점수를 함께 보여 준다. 응답이 없거나 실패한 표에는 TEDS 0점을 부여하고, 숫자 일치율의 분모에는 해당 표의 정답 숫자 칸을 포함한다.
- Docling 쪽 캐시는 `data/raw/bench/cache/docling/`, VLM 응답 캐시는 `data/raw/bench/cache/vlm/`에 저장한다. `--cache-dir`로 VLM 캐시 위치를 지정할 수 있다. KoPub의 로컬 캐시는 `data/raw/bench/datasets/sds_kopub_vdr/`의 `text_rg/`와 `images/`에 저장한다.
