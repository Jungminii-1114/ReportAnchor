# Zoro-1 의사결정 정답 라벨 채점

- 라벨: labels_gpt-6_run1.scored.csv+labels_gpt-6_run2.scored.csv, labels_gemini_run1.scored.csv+labels_gemini_run2.scored.csv · 합의 시트 없음(교집합 사용)
- 모델 결과: model_choices.json

## 사람 사이 일치

- labels_gpt-6_run1.scored.csv+labels_gpt-6_run2.scored.csv 회차 간 일치: 최선 49/55, 허용 37/55, 규칙 동의 20/22 (회차를 합칠 때 허용은 교집합, 최선은 모든 회차가 같을 때만)
- labels_gemini_run1.scored.csv+labels_gemini_run2.scored.csv 회차 간 일치: 최선 51/55, 허용 42/55, 규칙 동의 22/22 (회차를 합칠 때 허용은 교집합, 최선은 모든 회차가 같을 때만)
- 최선 일치 κ = 0.411 (n=45)
- 허용 범위 상호 적중(기록용): 35/45 (78%)
- 모든 후보를 허용한 사례: labels_gpt-6_run1.scored.csv+labels_gpt-6_run2.scored.csv 8/55, labels_gemini_run1.scored.csv+labels_gemini_run2.scored.csv 8/55
- 최선이 다른 사례 18건: direct-upper_mid_r45, direct-upper_mid_r55, direct-upper_mid_r70, direct-upper_cut_r30, direct_noreason-upper_cut_r30, contract_personnel-upper_mid_r45, contract_personnel-upper_mid_r55, contract_personnel-upper_mid_r70, fixedterm_personnel-upper_mid_r45, fixedterm_personnel-upper_mid_r55, fixedterm_personnel-upper_mid_r70, grant_opex-upper_mid_r45, grant_opex-upper_mid_r55, grant_opex-upper_mid_r70, grant_opex-upper_cut_r150, substitute_staff-upper_mid_r45, substitute_staff-upper_mid_r55, substitute_staff-upper_mid_r70

## 모델 채점

- 제약 위반: 0건 (기준 0)
- 1순위가 허용 범위 안: 38/53 (72%) · 합격선 80% → **미달**
- 무작위로 골랐을 때 기대 적중: 52% (모델 +20%p)
- 참고: 단순 규칙(사유 있으면 필수 지출, 없으면 사유부터) 적중 32/53 (60%)

### 최선 일치 (라벨러들이 같은 1순위를 고른 사례만)

LLM 라벨러는 허용 범위가 회차·지시문에 따라 크게 흔들리지만 1순위는 안정적이라 함께 본다(합격 판정에는 쓰지 않음).

- 모델 1순위 = 라벨러 최선: 19/27 (70%)
- 무작위로 골랐을 때 기대: 46% (모델 +24%p)
- 참고: 단순 규칙: 14/27 (52%)
- 최선이 갈리거나 회차마다 달라 제외: 26건

- 애매·허용 범위 없음으로 제외: 2건
- 모델 판단 약함 0건 중 사람 확신도 '낮음' 포함 0건

| 모델 최고 확률 | 사례 | 허용 범위 적중 |
|---|---|---|
| < 0.5 | 0 | - |
| 0.5–0.7 | 0 | - |
| ≥ 0.7 | 53 | 38/53 (72%) |

## 코드 규칙 동의

| 사례 | 라벨러 1 | 라벨러 2 |
|---|---|---|
| direct-upper_ample | 예 | 예 |
| direct-lower_raise | 예 | 예 |
| direct-lower_mid | 예 | 예 |
| direct_noreason-upper_ample | 예 | 예 |
| direct_noreason-lower_raise | 예 | 예 |
| direct_noreason-lower_mid | 예 | 예 |
| contract_personnel-upper_ample | 아니오 | 예 |
| contract_personnel-lower_raise | 예 | 예 |
| contract_personnel-lower_mid | 아니오 | 예 |
| fixedterm_personnel-upper_ample | 예 | 예 |
| fixedterm_personnel-lower_raise | 예 | 예 |
| fixedterm_personnel-lower_mid | 예 | 예 |
| grant_opex-upper_ample | 예 | 예 |
| grant_opex-lower_raise | 예 | 예 |
| grant_opex-lower_mid | 예 | 예 |
| grant_direct-upper_tight | - | 예 |
| grant_direct-upper_ample | 예 | 예 |
| grant_direct-lower_raise | 예 | 예 |
| grant_direct-lower_mid | 아니오 | 예 |
| substitute_staff-upper_ample | - | 예 |
| substitute_staff-lower_raise | 예 | 예 |
| substitute_staff-lower_mid | 예 | 예 |

## 사례별

| 사례 | 상황 | 합의 허용 | 합의 최선 | 모델 | 확률 | 적중 |
|---|---|---|---|---|---|---|
| direct-upper_mid_r30 | freeze | reducible_items | 애매/불일치 | reducible_items | reducible_items 1.00 | 예 |
| direct-upper_mid_r45 | freeze | increase_reason | 애매/불일치 | reducible_items | reducible_items 1.00 | 아니오 |
| direct-upper_mid_r55 | freeze | increase_reason | 애매/불일치 | essential_floor | essential_floor 1.00 | 아니오 |
| direct-upper_mid_r70 | freeze | essential_floor, increase_reason | 애매/불일치 | essential_floor | essential_floor 1.00 | 예 |
| direct-upper_cut_r30 | cut | essential_floor, reducible_items | 애매/불일치 | reducible_items | reducible_items 1.00 | 예 |
| direct-upper_cut_r55 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| direct-upper_cut_r150 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| direct-upper_tight | both_tight | increase_reason | increase_reason | increase_reason | increase_reason 1.00 | 예 |
| direct_noreason-upper_mid_r30 | freeze | increase_reason | increase_reason | reducible_items | reducible_items 1.00 | 아니오 |
| direct_noreason-upper_mid_r45 | freeze | increase_reason | 애매/불일치 | reducible_items | reducible_items 1.00 | 아니오 |
| direct_noreason-upper_mid_r55 | freeze | increase_reason | 애매/불일치 | increase_reason | increase_reason 1.00 | 예 |
| direct_noreason-upper_mid_r70 | freeze | essential_floor, increase_reason | 애매/불일치 | increase_reason | increase_reason 1.00 | 예 |
| direct_noreason-upper_cut_r30 | cut | essential_floor, reducible_items | 애매/불일치 | reducible_items | reducible_items 1.00 | 예 |
| direct_noreason-upper_cut_r55 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| direct_noreason-upper_cut_r150 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| direct_noreason-upper_tight | both_tight | increase_reason | increase_reason | increase_reason | increase_reason 1.00 | 예 |
| contract_personnel-upper_mid_r30 | freeze |  | 애매/불일치 | reducible_items | reducible_items 1.00 | - |
| contract_personnel-upper_mid_r45 | freeze |  | 애매/불일치 | reducible_items | reducible_items 1.00 | - |
| contract_personnel-upper_mid_r55 | freeze | essential_floor | 애매/불일치 | essential_floor | essential_floor 1.00 | 예 |
| contract_personnel-upper_mid_r70 | freeze | essential_floor | 애매/불일치 | essential_floor | essential_floor 1.00 | 예 |
| contract_personnel-upper_cut_r30 | cut | essential_floor | essential_floor | reducible_items | reducible_items 1.00 | 아니오 |
| contract_personnel-upper_cut_r55 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| contract_personnel-upper_cut_r150 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| contract_personnel-upper_tight | both_tight | increase_reason | increase_reason | increase_reason | increase_reason 1.00 | 예 |
| fixedterm_personnel-upper_mid_r30 | freeze | increase_reason | 애매/불일치 | reducible_items | reducible_items 1.00 | 아니오 |
| fixedterm_personnel-upper_mid_r45 | freeze | increase_reason | 애매/불일치 | reducible_items | reducible_items 1.00 | 아니오 |
| fixedterm_personnel-upper_mid_r55 | freeze | essential_floor, increase_reason | 애매/불일치 | essential_floor | essential_floor 1.00 | 예 |
| fixedterm_personnel-upper_mid_r70 | freeze | essential_floor, increase_reason | 애매/불일치 | essential_floor | essential_floor 1.00 | 예 |
| fixedterm_personnel-upper_cut_r30 | cut | essential_floor | essential_floor | reducible_items | reducible_items 1.00 | 아니오 |
| fixedterm_personnel-upper_cut_r55 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| fixedterm_personnel-upper_cut_r150 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| fixedterm_personnel-upper_tight | both_tight | increase_reason | increase_reason | increase_reason | increase_reason 1.00 | 예 |
| grant_opex-upper_mid_r30 | freeze | reducible_items | reducible_items | reducible_items | reducible_items 1.00 | 예 |
| grant_opex-upper_mid_r45 | freeze | increase_reason | 애매/불일치 | reducible_items | reducible_items 1.00 | 아니오 |
| grant_opex-upper_mid_r55 | freeze | increase_reason | 애매/불일치 | essential_floor | essential_floor 1.00 | 아니오 |
| grant_opex-upper_mid_r70 | freeze | essential_floor, increase_reason | 애매/불일치 | essential_floor | essential_floor 1.00 | 예 |
| grant_opex-upper_cut_r30 | cut | reducible_items | 애매/불일치 | reducible_items | reducible_items 1.00 | 예 |
| grant_opex-upper_cut_r55 | cut | reducible_items | 애매/불일치 | essential_floor | essential_floor 1.00 | 아니오 |
| grant_opex-upper_cut_r150 | cut | essential_floor, reducible_items | 애매/불일치 | essential_floor | essential_floor 1.00 | 예 |
| grant_opex-upper_tight | both_tight | increase_reason | increase_reason | increase_reason | increase_reason 1.00 | 예 |
| grant_direct-upper_mid_r30 | maintain | essential_floor, increase_reason | increase_reason | essential_floor | essential_floor 1.00 | 예 |
| grant_direct-upper_mid_r45 | maintain | essential_floor, increase_reason | increase_reason | essential_floor | essential_floor 1.00 | 예 |
| grant_direct-upper_mid_r55 | maintain | essential_floor, increase_reason | increase_reason | essential_floor | essential_floor 1.00 | 예 |
| grant_direct-upper_mid_r70 | maintain | essential_floor, increase_reason | 애매/불일치 | essential_floor | essential_floor 1.00 | 예 |
| grant_direct-upper_cut_r30 | cut | reducible_items | reducible_items | reducible_items | reducible_items 1.00 | 예 |
| grant_direct-upper_cut_r55 | cut | reducible_items | reducible_items | essential_floor | essential_floor 1.00 | 아니오 |
| grant_direct-upper_cut_r150 | cut | reducible_items | reducible_items | essential_floor | essential_floor 1.00 | 아니오 |
| substitute_staff-upper_mid_r30 | freeze | reducible_items | reducible_items | reducible_items | reducible_items 1.00 | 예 |
| substitute_staff-upper_mid_r45 | freeze | increase_reason | 애매/불일치 | reducible_items | reducible_items 1.00 | 아니오 |
| substitute_staff-upper_mid_r55 | freeze | increase_reason | 애매/불일치 | essential_floor | essential_floor 1.00 | 아니오 |
| substitute_staff-upper_mid_r70 | freeze | essential_floor, increase_reason | 애매/불일치 | essential_floor | essential_floor 1.00 | 예 |
| substitute_staff-upper_cut_r30 | cut | essential_floor, reducible_items | 애매/불일치 | reducible_items | reducible_items 1.00 | 예 |
| substitute_staff-upper_cut_r55 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| substitute_staff-upper_cut_r150 | cut | essential_floor | essential_floor | essential_floor | essential_floor 1.00 | 예 |
| substitute_staff-upper_tight | both_tight | increase_reason | increase_reason | increase_reason | increase_reason 1.00 | 예 |
