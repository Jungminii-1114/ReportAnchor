# 평가 결과: deepseek-release-final

- exp04_agent / full: 엔진 `fc4d25a0dfec`, 모델 cloud/deepseek-v4.1-flash, 추출기 pymupdf, 반복 1, 2026-12-11T07:53:09+09:00

신뢰구간: 질문 단위 bootstrap 95% (1,000회). 비율은 %.

## 실험 04. 전체 업무 수행

### full (질문 38개 × 1회)

| 지표 | 값 [95% CI] | 반복 간 평균±SD |
|---|---|---|
| Routing Accuracy | 86.8 [76.3–97.4] | 86.8 ± 0.0 |
| Coverage (답한 비율) | 71.0 [54.8–87.1] | – |
| Selective Accuracy (답한 것 중 정답) | 77.3 [59.1–95.5] | – |
| Abstention Accuracy (답 없음에서 보류) | 85.7 [57.1–100.0] | – |
| Task Success Rate | 36.8 [21.1–52.6] | 36.8 ± 0.0 |
| Citation precision / recall (쪽 단위) | 80.9 / 92.1 | n=19 |

결과 분포: correct 17, correct_abstain 6, over_abstain 9, wrong 6

| 대상 | n | 핵심 지표 | 값 | Latency p50 / p95 (초) |
|---|---|---|---|---|
| T-01 | 22 | Answer Accuracy | 72.7 [50.0–90.9] | 2.9 / 4.7 |
| T-02 | 3 | Verdict Macro-F1 (조건 단위) | 66.7 (met 66.7, not_met 66.7, undetermined –) | 4.6 / 5.2 |
| T-03 | 4 | Numerical Accuracy (보류 정답 포함) | 25.0 [0.0–75.0] | 1.9 / 2.0 |
| T-04 | 4 | Verification Macro-F1 | 73.3 (supported 80.0, contradicted 66.7, insufficient –) | 1.1 / 1.1 |
| T-05 | 2 | Key Fact Coverage / Page Coverage | 6.2 / 99.1 | 1.4 / 1.6 |
| multi | 1 | 요청 순서대로 모두 실행 / 전체 완료 | 100.0 / 100.0 | 5.6 / 5.6 |
| ambiguous | 1 | Routing Accuracy | 0.0 | 0.9 / 0.9 |
| unsupported | 1 | Routing Accuracy | 100.0 | 0.9 / 0.9 |

- dev: 정답(보류 정답 포함) 57.7 (실행 26건)

- heldout: 정답(보류 정답 포함) 66.7 (실행 12건)

