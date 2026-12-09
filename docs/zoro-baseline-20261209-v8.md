# Zoro-1 파일럿 기준선 측정

- 측정 시각: 2026-12-09 15:06:37 +0900 · 모델 `trillionlabs/Zoro-1` · 리비전 `bf1b76b9b4df03b05fcbb73444e1cd4db0f566da` · 서버 `http://127.0.0.1:30001/v1/systemone`
- PDF SHA-256: `0530d100e08517b60bb2acb9504d7ead70107f0c23a586738fb37e2191d1add8`
- 후보는 '다음에 확인할 정보'(초점은 코드가 정함). 정답 라벨은 아직 없어 선택 분포만 기록한다.

## 의사결정 지원

- 문서 문맥: 변동 사유 ‘신규인력(5명) 복리후생비 및 공공요금 등 증액’ (p.109)
- 제약 위반 0 · 반복 간 불일치 0
- 모델 호출 사례 6/10(나머지는 후보 1개라 코드 규칙으로 결정) · 약한 판단 0 (최고 확률 < 0.5 또는 1·2위 차 < 0.1)
- 지연(왕복, 모델 호출만) p50 636 ms · p95 765 ms · n=30

| 조건 | 통과 가정 | 초점 | 후보 | 결정 | 선택 | 확률 | 약한 판단 | 입력 토큰 |
|---|---|---|---|---|---|---|---|---|
| 4500 <= | 없음 | cut | essential_floor, reducible_items | model | essential_floor | essential_floor 0.59, reducible_items 0.41 |  | 181 |
| 4532 <= | freeze | freeze | increase_reason, essential_floor, reducible_items | model | essential_floor | increase_reason 0.16, essential_floor 0.75, reducible_items 0.09 |  | 180 |
| 4550 <= | freeze | freeze | increase_reason, essential_floor, reducible_items | model | essential_floor | increase_reason 0.23, essential_floor 0.75, reducible_items 0.01 |  | 181 |
| 4566 < | freeze | freeze | increase_reason, essential_floor, reducible_items | model | essential_floor | increase_reason 0.28, essential_floor 0.70, reducible_items 0.02 |  | 180 |
| 4566 <= | maintain, freeze | both_tight | increase_reason, reducible_items | model | increase_reason | increase_reason 0.90, reducible_items 0.10 |  | 182 |
| 4580 <= | maintain, freeze | both_tight | increase_reason, reducible_items | model | increase_reason | increase_reason 0.91, reducible_items 0.09 |  | 183 |
| 5000 <= | maintain, freeze | both_ample | increase_reason | rule | increase_reason | - |  | - |
| 4550 >= | maintain | maintain | increase_reason | rule | increase_reason | - |  | - |
| 4600 >= | 없음 | raise | increase_basis | rule | increase_basis | - |  | - |
| 4520 >= | maintain, freeze | both_tight | increase_reason | rule | increase_reason | - |  | - |

## VLM 내부 평가

- 실제 NW 감사: 표 영역 104개 중 허용 플래그가 있는 영역 0개 → 실제 호출 0건. 감사 코드 {'model_reported_issues': 1}
- 부하 측정: 실제 표 crop에 경계 플래그를 **주입**해 화소 한도별로 실행(결과의 정확도 평가는 아님)

| 화소 한도 | 쪽 | 영역 | 상태 | 조치 | 확률 | 입력 토큰 | crop 크기 | ms |
|---|---|---|---|---|---|---|---|---|
| 200704 | 109 | p0109_policy_001 | scored | manual_review | retry_expanded_crop 0.50, manual_review 0.50 | 499 | (464, 133) | 2379 |
| 200704 | 109 | p0109_policy_002 | scored | manual_review | retry_expanded_crop 0.44, manual_review 0.56 | 493 | (464, 110) | 1073 |
| 200704 | 111 | p0111_policy_001 | scored | manual_review | retry_expanded_crop 0.47, manual_review 0.53 | 509 | (465, 169) | 1117 |
| 200704 | 111 | p0111_policy_002 | scored | retry_expanded_crop | retry_expanded_crop 0.60, manual_review 0.40 | 521 | (463, 216) | 1162 |
| 200704 | 112 | p0112_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.62, manual_review 0.38 | 651 | (465, 226) | 1535 |
| 200704 | 112 | p0112_policy_002 | scored | retry_expanded_crop | retry_expanded_crop 0.63, manual_review 0.37 | 620 | (464, 165) | 1289 |
| 200704 | 114 | p0114_policy_001 | scored | manual_review | retry_expanded_crop 0.47, manual_review 0.53 | 624 | (927, 1253) | 1396 |
| 200704 | 115 | p0115_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.72, manual_review 0.28 | 700 | (466, 554) | 1519 |
| 802816 | 109 | p0109_policy_001 | scored | manual_review | retry_expanded_crop 0.50, manual_review 0.50 | 499 | (464, 133) | 1069 |
| 802816 | 109 | p0109_policy_002 | scored | manual_review | retry_expanded_crop 0.44, manual_review 0.56 | 493 | (464, 110) | 1048 |
| 802816 | 111 | p0111_policy_001 | scored | manual_review | retry_expanded_crop 0.47, manual_review 0.53 | 509 | (465, 169) | 1124 |
| 802816 | 111 | p0111_policy_002 | scored | retry_expanded_crop | retry_expanded_crop 0.60, manual_review 0.40 | 521 | (463, 216) | 1171 |
| 802816 | 112 | p0112_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.62, manual_review 0.38 | 651 | (465, 226) | 1372 |
| 802816 | 112 | p0112_policy_002 | scored | retry_expanded_crop | retry_expanded_crop 0.63, manual_review 0.37 | 620 | (464, 165) | 1281 |
| 802816 | 114 | p0114_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.55, manual_review 0.45 | 1200 | (927, 1253) | 2903 |
| 802816 | 115 | p0115_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.81, manual_review 0.19 | 775 | (466, 554) | 1705 |

### 사용자 안내 문장

- **4500 <=** 두 예산 수준 가정 모두 기준값을 넘어 추가 절감이 필요해요. 절감 가능성을 보려면 먼저 이 정보를 요청해 보세요 — 경상운영비 가운데 줄이거나 미룰 수 없는 필수 지출(이미 맺은 계약, 법정·의무 지출 등) 내역. 기준값까지 줄여도 필수 운영이 가능한지 판단하는 근거가 돼요.
- **4532 <=** 기준 연도 예산 수준 동결안이 조건을 충족해요. 이 안을 검토하려면 먼저 이 정보를 요청해 보세요 — 경상운영비 가운데 줄이거나 미룰 수 없는 필수 지출(이미 맺은 계약, 법정·의무 지출 등) 내역. 기준 연도 예산 수준 동결안(4,532백만원)에서도 필수 운영이 가능한지 판단하는 근거가 돼요.
- **4550 <=** 기준 연도 예산 수준 동결안이 조건을 충족해요. 이 안을 검토하려면 먼저 이 정보를 요청해 보세요 — 경상운영비 가운데 줄이거나 미룰 수 없는 필수 지출(이미 맺은 계약, 법정·의무 지출 등) 내역. 기준 연도 예산 수준 동결안(4,532백만원)에서도 필수 운영이 가능한지 판단하는 근거가 돼요.
- **4566 <** 기준 연도 예산 수준 동결안이 조건을 충족해요. 이 안을 검토하려면 먼저 이 정보를 요청해 보세요 — 경상운영비 가운데 줄이거나 미룰 수 없는 필수 지출(이미 맺은 계약, 법정·의무 지출 등) 내역. 기준 연도 예산 수준 동결안(4,532백만원)에서도 필수 운영이 가능한지 판단하는 근거가 돼요.
- **4566 <=** 두 예산 수준 가정이 모두 조건을 충족하지만 최근 예산 수준 유지안은 기준값까지 여유가 없어요. 두 안을 모두 열어 두고, 먼저 이 정보를 요청해 보세요 — 문서에 적힌 증가 사유(‘신규인력(5명) 복리후생비 및 공공요금 등 증액’)의 항목별 금액. 증가분 34백만원 가운데 줄이기 어려운 비용이 얼마인지 알면 유지안과 동결안 중 어느 쪽이 타당한지 판단할 수 있어요.
- **4580 <=** 두 예산 수준 가정이 모두 조건을 충족하지만 최근 예산 수준 유지안은 기준값까지 여유가 14백만원뿐이에요. 두 안을 모두 열어 두고, 먼저 이 정보를 요청해 보세요 — 문서에 적힌 증가 사유(‘신규인력(5명) 복리후생비 및 공공요금 등 증액’)의 항목별 금액. 증가분 34백만원 가운데 줄이기 어려운 비용이 얼마인지 알면 유지안과 동결안 중 어느 쪽이 타당한지 판단할 수 있어요.
- **5000 <=** 두 예산 수준 가정이 모두 조건을 충족해 조건이 선택을 가르지 않아요. 현행 예산안(최근 예산 수준 유지안)을 기준으로 검토하되, 먼저 이 정보를 요청해 보세요 — 문서에 적힌 증가 사유(‘신규인력(5명) 복리후생비 및 공공요금 등 증액’)의 항목별 금액. 증가분 34백만원 가운데 줄이기 어려운 비용이 얼마인지 알면 현행 예산안이 타당한지 판단할 수 있어요.
- **4550 >=** 최근 예산 수준 유지안이 조건을 충족해요. 이 안을 검토하려면 먼저 이 정보를 요청해 보세요 — 문서에 적힌 증가 사유(‘신규인력(5명) 복리후생비 및 공공요금 등 증액’)의 항목별 금액. 증가분 34백만원 가운데 줄이기 어려운 비용이 얼마인지 알면 현행 예산안이 타당한지 판단할 수 있어요.
- **4600 >=** 두 예산 수준 가정 모두 하한에 못 미쳐 증액이 필요해요. 증액 가능성을 보려면 먼저 이 정보를 요청해 보세요 — 하한을 맞추는 데 필요한 추가 소요의 근거와 재원. 하한까지 부족한 34백만원을 늘릴 수 있는지 판단하는 근거가 돼요.
- **4520 >=** 두 예산 수준 가정이 모두 조건을 충족하지만 기준 연도 예산 수준 동결안은 기준값까지 여유가 12백만원뿐이에요. 두 안을 모두 열어 두고, 먼저 이 정보를 요청해 보세요 — 문서에 적힌 증가 사유(‘신규인력(5명) 복리후생비 및 공공요금 등 증액’)의 항목별 금액. 증가분 34백만원 가운데 줄이기 어려운 비용이 얼마인지 알면 유지안과 동결안 중 어느 쪽이 타당한지 판단할 수 있어요.

state 한도 7552토큰. 이 서버의 입력 토큰은 자르기 전 길이(이미지 포함)다.
