# ReportAnchor 릴리스 감사

감사 기준은 원격 `master` `450ced4bba5ce5a20701c82174867d8ff2612073`이다. 기존 평가 PR #73의 `de20d1e`는 같은 제품 코드 위에 평가 도구와 D1 초안만 추가했다. 별도 후보 브랜치 `codex/release-evaluation`에 평가 보강과 재현된 결함 수정을 모았다. 출시 판정은 보류다. 실모델에서 거짓 지지와 업무 오분류가 재현됐으며, 원문 라벨의 독립 검수도 남아 있다.

- 입력 자료는 Obsidian 「성능 평가 설계」, 「작업 로그 2026-12-11」, 「평가 라벨 검토 - D1」, 저장소 `idea-backlog.md` 4.14절, 작업별 설계서, 실제 실행 코드이다.
- #55(진성) 표·그림, #62(NW) 셀 출처 작성, #69(JM) RAG 셀 단위 반영, #70 복수 작업·문서와 재검색, #72 충돌 해결은 기준 master에 포함된다. #73은 감사 시작 당시 OPEN이었다. 공개 자료의 기준점과 P0 재현 근거는 [평가 결과](benchmark-results.md)에 있다.
- 기본 실행은 `prototype/start-local.sh` → `reportanchor` FastAPI → React 정적 파일이다. 백엔드의 `rag_adapter.py`가 N-10과 워크플로를 연결하고 `public_view.py`가 N-11 역할을 한다.

## 구현 상태

| 구성 | 상태 | 판단 근거와 제한 |
|---|---|---|
| PDF 파싱·업로드·색인 | VERIFIED | `pdf_extract.py`, `scripts/ingest_uploaded_pdf.py`, `rag/web/workspace.py`. 실제 HTTP 서버에서 D6 19쪽 업로드 완료. 실제 두 PDF로 검색·질의를 실행했다. |
| OCR | PARTIAL | #60 저텍스트 스캔 경로는 자동 회귀 통과. 이번 두 문서로 스캔 원문 OCR CER와 한국어 OCR 확대 평가는 하지 않았다. |
| Docling·표·그림·셀 출처 | PARTIAL | #55·#62·#69. `rag/ingest/table_figure`, NW `table_context`. Docling 실제 두 PDF에서 표 111개·셀 1,460개를 추출했다. VLM OFF 실험이며 차트 품질·스캔 교차 검증은 별도이다. |
| 셀 단위 | PARTIAL | #69 `rag/nodes/check_comparability.py` 및 `table_context.cells`. 자동 회귀 통과. 최신 두 PDF 30셀 평가의 단위 측정 분모는 단위가 있는 16셀이다. 미확보가 남았다. |
| 청킹·Kiwi·BM25·N-01 | VERIFIED | `rag/ingest`, `rag/retrieval/bm25.py`, `retrieve_evidence.py`. 공개 PDF 29문항 실제 후보를 추적했다. 검색 성공과 최종 답변 성공을 별도로 보고한다. |
| N-02 원문 문맥 | VERIFIED | `get_source_context.py`, `test_get_source_context.py` 범위·버전 회귀 및 29건 문맥 추적. 표 전체 일반화는 확인하지 않았다. |
| 검색어 확장·재검색 | PARTIAL | `rag/retrieval/query_expansion.py`, #70. T-01 빈 후보와 T-02 근거 부족 조건 경로가 있다. 실측 T-01 추적에서는 트리거 0/29였다. |
| N-03 주장 검증 | BUG | `verify_grounding.py`, `_claim_guards.py`. 실제 N-03 30건에서 거짓 지지 2건 발견. 후보판에서 단위·비율 기준 보류 검사를 추가했다. |
| N-04 / T-01 | BUG | `draft_answer.py`, `document_qa.py`. 실모델에서 잘못 라우팅된 기준 문장을 사실로 확정한 사례가 있다. 후보판의 공개 응답과 잔여 오류를 [평가 결과](benchmark-results.md)에 기록했다. |
| N-05·N-06 / T-02 | PARTIAL | `structure_criteria.py`, `evaluate_criterion.py`, `criteria_review.py`. 체크리스트·조건별 재검색 구조와 회귀 확인. 실제 모델의 응답 오류·누락을 재현했다. |
| N-07·N-08·N-09 / T-03 | PARTIAL | `define_comparison.py`, `check_comparability.py`, `build_comparison.py`. 단위 환산·0/음수 기준값·반올림 회귀 통과. 자연어 라우팅·피연산자 확보는 불안정하다. |
| T-04 주장 검증 | PARTIAL | `claim_verification.py`; N-03 + 공개 3단계 판정. 인용된 사용자 주장 추출을 후보판에서 보완했다. 전체 E2E 검증은 미달이다. |
| T-05 전체 요약 | PARTIAL | `document_summary.py`, `rag_adapter.py`. 추출형 요약은 실제 요청에서 실행된다. 문서 커버리지와 핵심 사실 포함률은 다르게 집계한다. |
| N-10 라우팅·복수 작업·두 PDF 비교 | BUG / PARTIAL | `router.py`, `rag_adapter.py`, #70. 복수 실행과 비교 경로의 자동 검증은 있다. 실모델 N-10 자연어 오분류가 빈번하고 이번 두 PDF 교차 비교 성능은 별도 측정하지 않았다. |
| N-11 인용·시각 근거 | PARTIAL | `public_view.py`, `app.py`, #68. 페이지·원본 크롭 회귀와 API 결과를 확인했다. 실제 사용자 브라우저에서 시각 근거 클릭까지는 확인하지 않았다. |
| 프런트·백엔드·자료함 | VERIFIED / PARTIAL | React TypeScript/Vite 빌드, FastAPI 실제 HTTP, PDF 업로드와 저장 경로를 확인했다. 사용자 설정 지속성은 모의 회귀에 한정된다. |
| 모델·배포·운영 경계 | PARTIAL | 로컬 Ollama 실측. 사내망 실제 서버, Windows 원클릭 설치, 전 프로세스 네트워크 격리와 사용자 자료 마이그레이션은 미검증이다. |
| Dense·Hybrid·Reranker·Zoro 제품 연결 | OUT_OF_SCOPE | 이번 마감의 기능 동결 범위이다. 평가용 오프라인 Zoro 결과는 일반 RAG 평가에 합산하지 않는다. |

## 기존 평가 자산과 판정 범위

| 자산 | 대상·채점·모델 | 재사용과 한계 |
|---|---|---|
| `vlm/chunk_embedding/evaluate_search.py`, `embedding_test.py` | 검색 결과의 문서·쪽·용어 루브릭, 임베딩 및 순위 실험 | 용어 묶음과 근거 단위를 재사용. 과거 임베딩 결과는 현재 BM25나 전체 업무 정확도에 합산하지 않는다. |
| `embedding_rubric_v16.json`, `embedding_rubric_v19.json` | v19 질문 10개, 근거 그룹 16개, PDF 2종 | 하니스의 `import-rubric`으로 변환 가능. 동일 해시의 양쪽 PDF 미확보로 이번 점수에서 제외했다. |
| `vlm/reportanchor_pipeline/{benchmark_docling,extraction_audit,source_text_audit}.py`, `tools/` | Docling·VLM 추출, 저장 셀·원문 추적, 실제 추출과 별개 검사기 | 기존 추출 CLI와 셀 픽스처 재사용. 이번 Docling 실험 VLM OFF. |
| `docs/reports/{n02,n04,t02}-validation.json` | 노드별 계약·기존 시나리오 출력 | 오류 유형과 하드 게이트 선택에 활용. 현 제품·모델 결과 분모에는 넣지 않았다. |
| `scripts/zoro_baseline.py`, `scripts/zoro_labels.py`, `docs/zoro-labels{,-heldout}/` | Zoro 실측과 후보 우선순위 비교, 사전 등록 77건 | 데이터 선고정·분리 방식을 재사용했다. 다른 작업과 정답 기준이다. |
| `tests/`, `prototype/backend/tests/`, `vlm/**/tests`, `eval/tests/` | 기본 코드·회귀·가짜 모델 연결 | 실행 가능한 결정적 Hard Gate를 골랐다. 모의 모델 성능은 정량 E2E 표에서 제외했다. |

## 출시 차단

1. **P0 거짓 지지와 인용 불충분.** 같은 입력의 실제 모델에서 재현된 오류와 후보 수정을 각각 보존한다. 확정 출력에 대한 정답·출처·판정 재검증과 잔여 방향 반전 오류 수정이 필요하다.
2. **P0 실제 모델 T-01~T-05 경로·응답 품질.** 사용자 자연어를 입력해 주요 작업마다 성공 사례와 올바른 보류를 증명해야 한다. 1회 측정은 현재 품질의 탐색적 결과이다.
3. **P0 근거 라벨·운영 경계.** 사람이 독립 검수할 때까지 탐색적 수치이다. 실제 유출 차단은 코드 정책 회귀와 운영 환경의 송신 관찰을 따로 검증한다.

코드·서버와 자료함을 분리해 평가했다. 사용자의 기존 브랜치에 변경을 적용하거나 원격 릴리스를 발행하지 않았다.
