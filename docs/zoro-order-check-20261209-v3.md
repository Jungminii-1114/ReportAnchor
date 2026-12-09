# Zoro-1 후보 순서·이름 편향 확인

- 측정 시각: 2026-12-09 15:06:37 +0900 · 모델 `trillionlabs/Zoro-1` · 리비전 `bf1b76b9b4df03b05fcbb73444e1cd4db0f566da`
- 모델을 부르는 사례마다 후보를 가능한 모든 순서로 보내고, 순서마다 설명적 ID와 중립 ID(a·b·c)로 한 번씩 보냈다.
- 내용을 보고 고른다면 모든 행에서 같은 정보를 고른다. 자리를 보고 고른다면 같은 위치를 고른다.

| 조건 | 초점 | 후보 수 | 요청 수 | 선택된 정보 | 일관 | 첫 자리 선택 (우연 기대) | 평균 확률 | 확률 변동폭(최대-최소) |
|---|---|---|---|---|---|---|---|---|
| 4500 <= | cut | 2 | 4 | essential_floor | 예 | 2/4 (2.0) | essential_floor 0.73, reducible_items 0.27 | essential_floor 0.16, reducible_items 0.16 |
| 4532 <= | freeze | 3 | 12 | essential_floor | 예 | 4/12 (4.0) | increase_reason 0.18, essential_floor 0.58, reducible_items 0.24 | increase_reason 0.14, essential_floor 0.27, reducible_items 0.30 |
| 4550 <= | freeze | 3 | 12 | essential_floor | 예 | 4/12 (4.0) | increase_reason 0.26, essential_floor 0.65, reducible_items 0.09 | increase_reason 0.29, essential_floor 0.32, reducible_items 0.16 |
| 4566 < | freeze | 3 | 12 | essential_floor | 예 | 4/12 (4.0) | increase_reason 0.15, essential_floor 0.71, reducible_items 0.13 | increase_reason 0.12, essential_floor 0.23, reducible_items 0.11 |
| 4566 <= | both_tight | 2 | 4 | increase_reason | 예 | 2/4 (2.0) | increase_reason 0.89, reducible_items 0.12 | increase_reason 0.10, reducible_items 0.10 |
| 4580 <= | both_tight | 2 | 4 | increase_reason | 예 | 2/4 (2.0) | increase_reason 0.89, reducible_items 0.11 | increase_reason 0.16, reducible_items 0.16 |

## 요청별 결과

### 4500 <= (cut)

| 순서 | ID | 선택 | 위치 | 확률 |
|---|---|---|---|---|
| essential_floor → reducible_items | descriptive | essential_floor | 1 | essential_floor 0.64, reducible_items 0.36 |
| essential_floor → reducible_items | neutral | essential_floor | 1 | essential_floor 0.71, reducible_items 0.29 |
| reducible_items → essential_floor | descriptive | essential_floor | 2 | reducible_items 0.23, essential_floor 0.77 |
| reducible_items → essential_floor | neutral | essential_floor | 2 | reducible_items 0.20, essential_floor 0.80 |

### 4532 <= (freeze)

| 순서 | ID | 선택 | 위치 | 확률 |
|---|---|---|---|---|
| increase_reason → essential_floor → reducible_items | descriptive | essential_floor | 2 | increase_reason 0.16, essential_floor 0.62, reducible_items 0.22 |
| increase_reason → essential_floor → reducible_items | neutral | essential_floor | 2 | increase_reason 0.19, essential_floor 0.73, reducible_items 0.08 |
| increase_reason → reducible_items → essential_floor | descriptive | essential_floor | 3 | increase_reason 0.15, reducible_items 0.38, essential_floor 0.48 |
| increase_reason → reducible_items → essential_floor | neutral | essential_floor | 3 | increase_reason 0.14, reducible_items 0.23, essential_floor 0.63 |
| essential_floor → increase_reason → reducible_items | descriptive | essential_floor | 1 | essential_floor 0.46, increase_reason 0.21, reducible_items 0.32 |
| essential_floor → increase_reason → reducible_items | neutral | essential_floor | 1 | essential_floor 0.48, increase_reason 0.25, reducible_items 0.28 |
| essential_floor → reducible_items → increase_reason | descriptive | essential_floor | 1 | essential_floor 0.57, reducible_items 0.20, increase_reason 0.23 |
| essential_floor → reducible_items → increase_reason | neutral | essential_floor | 1 | essential_floor 0.52, reducible_items 0.27, increase_reason 0.21 |
| reducible_items → increase_reason → essential_floor | descriptive | essential_floor | 3 | reducible_items 0.24, increase_reason 0.25, essential_floor 0.51 |
| reducible_items → increase_reason → essential_floor | neutral | essential_floor | 3 | reducible_items 0.18, increase_reason 0.14, essential_floor 0.68 |
| reducible_items → essential_floor → increase_reason | descriptive | essential_floor | 2 | reducible_items 0.25, essential_floor 0.56, increase_reason 0.18 |
| reducible_items → essential_floor → increase_reason | neutral | essential_floor | 2 | reducible_items 0.23, essential_floor 0.67, increase_reason 0.10 |

### 4550 <= (freeze)

| 순서 | ID | 선택 | 위치 | 확률 |
|---|---|---|---|---|
| increase_reason → essential_floor → reducible_items | descriptive | essential_floor | 2 | increase_reason 0.20, essential_floor 0.71, reducible_items 0.08 |
| increase_reason → essential_floor → reducible_items | neutral | essential_floor | 2 | increase_reason 0.15, essential_floor 0.83, reducible_items 0.02 |
| increase_reason → reducible_items → essential_floor | descriptive | essential_floor | 3 | increase_reason 0.19, reducible_items 0.11, essential_floor 0.70 |
| increase_reason → reducible_items → essential_floor | neutral | essential_floor | 3 | increase_reason 0.13, reducible_items 0.19, essential_floor 0.68 |
| essential_floor → increase_reason → reducible_items | descriptive | essential_floor | 1 | essential_floor 0.62, increase_reason 0.27, reducible_items 0.10 |
| essential_floor → increase_reason → reducible_items | neutral | essential_floor | 1 | essential_floor 0.53, increase_reason 0.42, reducible_items 0.05 |
| essential_floor → reducible_items → increase_reason | descriptive | essential_floor | 1 | essential_floor 0.59, reducible_items 0.10, increase_reason 0.31 |
| essential_floor → reducible_items → increase_reason | neutral | essential_floor | 1 | essential_floor 0.51, reducible_items 0.09, increase_reason 0.40 |
| reducible_items → increase_reason → essential_floor | descriptive | essential_floor | 3 | reducible_items 0.12, increase_reason 0.23, essential_floor 0.65 |
| reducible_items → increase_reason → essential_floor | neutral | essential_floor | 3 | reducible_items 0.06, increase_reason 0.24, essential_floor 0.70 |
| reducible_items → essential_floor → increase_reason | descriptive | essential_floor | 2 | reducible_items 0.11, essential_floor 0.60, increase_reason 0.29 |
| reducible_items → essential_floor → increase_reason | neutral | essential_floor | 2 | reducible_items 0.07, essential_floor 0.61, increase_reason 0.32 |

### 4566 < (freeze)

| 순서 | ID | 선택 | 위치 | 확률 |
|---|---|---|---|---|
| increase_reason → essential_floor → reducible_items | descriptive | essential_floor | 2 | increase_reason 0.11, essential_floor 0.79, reducible_items 0.10 |
| increase_reason → essential_floor → reducible_items | neutral | essential_floor | 2 | increase_reason 0.11, essential_floor 0.84, reducible_items 0.05 |
| increase_reason → reducible_items → essential_floor | descriptive | essential_floor | 3 | increase_reason 0.12, reducible_items 0.13, essential_floor 0.75 |
| increase_reason → reducible_items → essential_floor | neutral | essential_floor | 3 | increase_reason 0.11, reducible_items 0.14, essential_floor 0.76 |
| essential_floor → increase_reason → reducible_items | descriptive | essential_floor | 1 | essential_floor 0.71, increase_reason 0.14, reducible_items 0.15 |
| essential_floor → increase_reason → reducible_items | neutral | essential_floor | 1 | essential_floor 0.66, increase_reason 0.18, reducible_items 0.16 |
| essential_floor → reducible_items → increase_reason | descriptive | essential_floor | 1 | essential_floor 0.61, reducible_items 0.16, increase_reason 0.23 |
| essential_floor → reducible_items → increase_reason | neutral | essential_floor | 1 | essential_floor 0.68, reducible_items 0.14, increase_reason 0.17 |
| reducible_items → increase_reason → essential_floor | descriptive | essential_floor | 3 | reducible_items 0.12, increase_reason 0.23, essential_floor 0.65 |
| reducible_items → increase_reason → essential_floor | neutral | essential_floor | 3 | reducible_items 0.15, increase_reason 0.16, essential_floor 0.69 |
| reducible_items → essential_floor → increase_reason | descriptive | essential_floor | 2 | reducible_items 0.11, essential_floor 0.74, increase_reason 0.15 |
| reducible_items → essential_floor → increase_reason | neutral | essential_floor | 2 | reducible_items 0.16, essential_floor 0.72, increase_reason 0.12 |

### 4566 <= (both_tight)

| 순서 | ID | 선택 | 위치 | 확률 |
|---|---|---|---|---|
| increase_reason → reducible_items | descriptive | increase_reason | 1 | increase_reason 0.82, reducible_items 0.18 |
| increase_reason → reducible_items | neutral | increase_reason | 1 | increase_reason 0.90, reducible_items 0.10 |
| reducible_items → increase_reason | descriptive | increase_reason | 2 | reducible_items 0.08, increase_reason 0.92 |
| reducible_items → increase_reason | neutral | increase_reason | 2 | reducible_items 0.10, increase_reason 0.90 |

### 4580 <= (both_tight)

| 순서 | ID | 선택 | 위치 | 확률 |
|---|---|---|---|---|
| increase_reason → reducible_items | descriptive | increase_reason | 1 | increase_reason 0.80, reducible_items 0.20 |
| increase_reason → reducible_items | neutral | increase_reason | 1 | increase_reason 0.87, reducible_items 0.13 |
| reducible_items → increase_reason | descriptive | increase_reason | 2 | reducible_items 0.05, increase_reason 0.95 |
| reducible_items → increase_reason | neutral | increase_reason | 2 | reducible_items 0.05, increase_reason 0.95 |

