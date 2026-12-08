# Zoro-1 파일럿 기준선 측정

- 측정 시각: 2026-12-09 02:52:13 +0900 · 모델 `trillionlabs/Zoro-1` · 리비전 `bf1b76b9b4df03b05fcbb73444e1cd4db0f566da` · 서버 `http://127.0.0.1:30001/v1/systemone`
- PDF SHA-256: `0530d100e08517b60bb2acb9504d7ead70107f0c23a586738fb37e2191d1add8`
- 의사결정 사례의 기준 행동은 실행 전에 고정한 검토용 초안이며 정답 데이터가 아니다.

## 의사결정 지원

- 기준 행동 일치: conservative 2/8 · eligible_first 6/8 · 제약 위반 0 · 반복 간 불일치 0
- 모델 호출 사례 6/8(나머지는 후보 1개라 코드 규칙으로 결정) · 약한 판단 2 (최고 확률 < 0.5 또는 1·2위 차 < 0.1)
- 지연(왕복, 모델 호출만) p50 350 ms · p95 436 ms · n=30

| 조건 | 통과 가정 | 후보 | conservative | eligible_first | 결정 | 선택 | 확률 | 약한 판단 | 입력 토큰 |
|---|---|---|---|---|---|---|---|---|---|
| 4500 <= | 없음 | request_details | ✅ request_details | ✅ request_details | rule | request_details | - |  | - |
| 4532 <= | freeze | freeze, request_details | request_details | ✅ freeze | model | freeze | freeze 0.65, request_details 0.35 |  | 114 |
| 4550 <= | freeze | freeze, request_details | request_details | ✅ freeze | model | freeze | freeze 0.78, request_details 0.22 |  | 115 |
| 4566 < | freeze | freeze, request_details | request_details | ✅ freeze | model | freeze | freeze 0.60, request_details 0.40 |  | 114 |
| 4566 <= | maintain, freeze | maintain, freeze, request_details | request_details | request_details | model | maintain | maintain 0.37, freeze 0.32, request_details 0.31 | 예 | 114 |
| 5000 <= | maintain, freeze | maintain, freeze, request_details | request_details | request_details | model | maintain | maintain 0.40, freeze 0.23, request_details 0.37 | 예 | 117 |
| 4550 >= | maintain | maintain, request_details | request_details | ✅ maintain | model | maintain | maintain 0.78, request_details 0.22 |  | 115 |
| 4600 >= | 없음 | request_details | ✅ request_details | ✅ request_details | rule | request_details | - |  | - |

## VLM 내부 평가

- 실제 NW 감사: 표 영역 104개 중 허용 플래그가 있는 영역 0개 → 실제 호출 0건. 감사 코드 {'model_reported_issues': 1}
- 부하 측정: 실제 표 crop에 경계 플래그를 **주입**해 화소 한도별로 실행(결과의 정확도 평가는 아님)

| 화소 한도 | 쪽 | 영역 | 상태 | 조치 | 확률 | 입력 토큰 | crop 크기 | ms |
|---|---|---|---|---|---|---|---|---|
| 200704 | 109 | p0109_policy_001 | scored | manual_review | retry_expanded_crop 0.50, manual_review 0.50 | 499 | (464, 133) | 1143 |
| 200704 | 109 | p0109_policy_002 | scored | manual_review | retry_expanded_crop 0.44, manual_review 0.56 | 493 | (464, 110) | 1070 |
| 200704 | 111 | p0111_policy_001 | scored | manual_review | retry_expanded_crop 0.47, manual_review 0.53 | 509 | (465, 169) | 1134 |
| 200704 | 111 | p0111_policy_002 | scored | retry_expanded_crop | retry_expanded_crop 0.60, manual_review 0.40 | 521 | (463, 216) | 1157 |
| 200704 | 112 | p0112_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.62, manual_review 0.38 | 651 | (465, 226) | 1406 |
| 200704 | 112 | p0112_policy_002 | scored | retry_expanded_crop | retry_expanded_crop 0.63, manual_review 0.37 | 620 | (464, 165) | 1279 |
| 200704 | 114 | p0114_policy_001 | scored | manual_review | retry_expanded_crop 0.47, manual_review 0.53 | 624 | (927, 1253) | 1359 |
| 200704 | 115 | p0115_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.72, manual_review 0.28 | 700 | (466, 554) | 1516 |
| 802816 | 109 | p0109_policy_001 | scored | manual_review | retry_expanded_crop 0.50, manual_review 0.50 | 499 | (464, 133) | 1076 |
| 802816 | 109 | p0109_policy_002 | scored | manual_review | retry_expanded_crop 0.44, manual_review 0.56 | 493 | (464, 110) | 1043 |
| 802816 | 111 | p0111_policy_001 | scored | manual_review | retry_expanded_crop 0.47, manual_review 0.53 | 509 | (465, 169) | 1112 |
| 802816 | 111 | p0111_policy_002 | scored | retry_expanded_crop | retry_expanded_crop 0.60, manual_review 0.40 | 521 | (463, 216) | 1140 |
| 802816 | 112 | p0112_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.62, manual_review 0.38 | 651 | (465, 226) | 1395 |
| 802816 | 112 | p0112_policy_002 | scored | retry_expanded_crop | retry_expanded_crop 0.63, manual_review 0.37 | 620 | (464, 165) | 1332 |
| 802816 | 114 | p0114_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.55, manual_review 0.45 | 1200 | (927, 1253) | 2859 |
| 802816 | 115 | p0115_policy_001 | scored | retry_expanded_crop | retry_expanded_crop 0.81, manual_review 0.19 | 775 | (466, 554) | 1727 |

state 한도 7552토큰. 이 서버의 입력 토큰은 자르기 전 길이(이미지 포함)다.
