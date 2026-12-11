# 평가 결과: qwen-release-final

- exp04_agent / full: 엔진 `fc4d25a0dfec`, 모델 local/qwen2.5:3b, 추출기 pymupdf, 반복 1, 2026-12-11T07:53:09+09:00

신뢰구간: 질문 단위 bootstrap 95% (1,000회). 비율은 %.

## 실험 04. 전체 업무 수행

### full (질문 38개 × 1회)

| 지표 | 값 [95% CI] | 반복 간 평균±SD |
|---|---|---|
| Routing Accuracy | 81.6 [68.4–94.7] | 81.6 ± 0.0 |
| Coverage (답한 비율) | 48.4 [32.3–64.5] | – |
| Selective Accuracy (답한 것 중 정답) | 60.0 [33.3–86.7] | – |
| Abstention Accuracy (답 없음에서 보류) | 57.1 [14.3–85.7] | – |
| Task Success Rate | 21.1 [10.5–34.2] | 21.1 ± 0.0 |
| Citation precision / recall (쪽 단위) | 57.3 / 69.2 | n=13 |

결과 분포: correct 9, correct_abstain 4, failed 1, over_abstain 15, wrong 9

| 대상 | n | 핵심 지표 | 값 | Latency p50 / p95 (초) |
|---|---|---|---|---|
| T-01 | 22 | Answer Accuracy | 40.9 [18.2–63.6] | 14.9 / 19.3 |
| T-02 | 3 | Verdict Macro-F1 (조건 단위) | 25.0 (met 50.0, not_met 0.0, undetermined –) | 27.2 / 32.1 |
| T-03 | 4 | Numerical Accuracy (보류 정답 포함) | 25.0 [0.0–75.0] | 14.8 / 17.5 |
| T-04 | 4 | Verification Macro-F1 | 83.3 (supported 100.0, contradicted 66.7, insufficient –) | 7.3 / 10.5 |
| T-05 | 2 | Key Fact Coverage / Page Coverage | 6.2 / 99.1 | 2.4 / 2.5 |
| multi | 1 | 요청 순서대로 모두 실행 / 전체 완료 | 0.0 / 0.0 | 1.3 / 1.3 |
| ambiguous | 1 | Routing Accuracy | 0.0 | 2.1 / 2.1 |
| unsupported | 1 | Routing Accuracy | 0.0 | 2.3 / 2.3 |

- dev: 정답(보류 정답 포함) 30.8 (실행 26건)

- heldout: 정답(보류 정답 포함) 41.7 (실행 12건)

