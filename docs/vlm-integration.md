# NW 문서 추출과 JM RAG 통합

기준 커밋은 JM `587b334`, NW `1767801`이다. PDF 전체에서 PyMuPDF 블록과 기존 청크를 만들고, NW의 Docling·표/그림 영역 선택·선택적 OCR/VLM 결과를 별도의 검색 청크로 추가한다. 일부 페이지만 NW로 분석해도 나머지 페이지의 기본 검색 데이터가 유지된다.

| 단계 | 처리 |
| --- | --- |
| PDF 추출 | NW의 `run_pipeline.py`가 영역·원본 좌표·추출 결과를 보존한다. 기존 데모는 기본으로 PyMuPDF를 사용하며 실행 시 `--extractor vlm`을 선택하면 통합 추출을 사용한다. |
| 청킹·검색 | 선택 레코드를 같은 PDF SHA-256으로 연결하고, 검색 화면에서 NW 표·도식과 기본 PyMuPDF 청크를 함께 BM25로 검색한다. 웹 질의·정량 비교의 답변 후보는 원문 청크를 우선 조회하고, 보완 후보는 별도 결과로 표시한다. |
| 근거 조회 | 페이지·블록·좌표·추출 검토 상태를 N-02와 웹에 전달한다. 기본 원문 청크를 확장할 때는 미검증 보완 블록을 섞지 않는다. |
| 판정 | T-01·T-02의 주장과 T-03의 값이 미검증 보완 근거를 인용하면 확정을 보류한다. 답변 화면에서 해당 원문 후보로 이동해 확인할 수 있다. |

## FastAPI·React 앱에서 PDF 추출 설정

기본 `auto`는 PyMuPDF로 원문 텍스트를 추출하고, 원문 텍스트가 없는 이미지 지면만 로컬 Tesseract OCR로 처리한다. `kor+eng`에 해당하는 언어 데이터를 설치하고, 자동 탐색이 실패하면 `REPORTANCHOR_OCR_TESSDATA`에 `*.traineddata` 파일이 있는 폴더를 지정한다. OCR 청크는 검색할 수 있고 결과에 원문 대조 안내가 표시된다.

표·그림에 NW 파이프라인을 적용하려면 루트 `.env`에 아래 값을 지정하고 앱을 다시 시작한다. `REPORTANCHOR_VLM_PYTHON`은 PyMuPDF·Docling·EasyOCR가 포함된 환경이며, 실행기는 기본 Python 환경을 준비한다.

```dotenv
REPORTANCHOR_PDF_EXTRACTOR=vlm
REPORTANCHOR_VLM_PYTHON=/path/to/vlm-env/bin/python
REPORTANCHOR_VLM_MODEL=qwen3-vl:4b
```

`REPORTANCHOR_VLM_MODEL`을 지정하면 NW 보완 모델은 로컬 Ollama(`127.0.0.1:11434`)에서 실행된다. 모델명을 생략하면 문서 분석과 선택적 OCR을 수행한다. 기본 제한은 auto에서 180초, NW에서 900초다. 필요하면 `REPORTANCHOR_INGEST_TIMEOUT`으로 바꾼다. 일부 영역의 VLM 추출이 실패하면 화면에 미완료 영역 수를 표시하고, NW 전체가 실패하면 기본 PDF 추출로 등록을 시도한다.

## 기존 통합 데모 열기

아래 명령은 이미 준비된 공개 KISTEP 샘플을 열고 새 PDF 업로드에도 NW 추출을 연결한다. 문서 이미지와 모델 입력은 로컬 Ollama로 보낸다. 먼저 `python3 scripts/setup_runtime.py`로 체크아웃 안에 Python 3.11의 `.venv`를 만든다. 이전 설치가 다른 폴더의 환경을 가리키는 링크라면 `--replace-links`를 추가한다. Docling과 EasyOCR 모델은 최초 실행 시 다운로드할 수 있다.

```bash
.venv/bin/python scripts/run_rag_demo.py \
  --port 8766 --model qwen2.5:3b \
  --chunks data/processed/vlm/kistep_integrated/search/chunks.jsonl \
  --blocks data/processed/vlm/kistep_integrated/search/blocks.jsonl \
  --pdf data/raw/kistep_2025_plan.pdf \
  --extractor vlm --ingest-timeout 3600 \
  --vlm-arg=--run-vlm --vlm-arg=--model --vlm-arg=qwen3-vl:4b \
  --vlm-arg=--max-vlm-calls --vlm-arg=2 \
  --vlm-arg=--timeout --vlm-arg=260
```

- 113쪽 보완 근거를 검토하려면 `검색만`에서 **차입금 상환 2025년 400**을 검색한다. `추출 검토 필요` 결과를 선택하면 원문 PDF와 해당 영역을 확인할 수 있다.
- 자료 메뉴의 **추출 근거 검토**에서 승인할 추출 줄을 고르고, 초록색 원문 영역 안에서 행이나 셀을 드래그할 수 있다. 승인한 위치는 그 줄을 근거로 인용할 때 강조한다. 위치를 지정하지 않은 인용은 기존 추출 영역을 표시한다.
- 새 PDF 업로드는 Docling 처리와 선택된 영역의 VLM 응답을 기다린 다음 검색에 등록한다. 장문 표 추출은 수 분이 걸릴 수 있다.

## 다른 추출 결과 연결

NW의 `document_result.json`이 들어 있는 폴더와 같은 PDF의 PyMuPDF 추출 결과를 사용한다. 출력에 `search/blocks.jsonl`, `search/chunks.jsonl`, `search/source_records.jsonl`과 집계가 생성된다.

```bash
.venv/bin/python -m rag.ingest.vlm_dataset \
  --input path/to/nw-output --native-dir path/to/pymupdf-output \
  --output data/processed/vlm/new_dataset
```

## 자동 테스트

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s vlm/reportanchor_pipeline/tests
.venv/bin/python -m unittest discover -s vlm/chunk_embedding -p 'test_*.py'
```

결과 평가는 선택·연결·원문 위치·확정 보류를 대상으로 한다. 표 전체의 셀 정확도와 다른 보고서 유형의 일반화는 별도 평가 항목이다.
