"""Zoro-1 model path for the offline budget-decision evaluations (not used by the app).

2026-12-09부터 앱의 예산 의사결정 지원은 코드 규칙(decision_support.rule_choice)만 쓴다. 모델이 후보 가운데
하나를 고르는 경로는 평가 스크립트(zoro_baseline·zoro_labels·zoro_order_check)를 위해 여기로 옮겼다.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "prototype" / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rag.llm.zoro import ZoroClient, ZoroError  # noqa: E402
from reportanchor.decision_support import BudgetRequest, Options  # noqa: E402

# 모델 판단이 약한 기준(초안). 라벨 세트로 다시 맞춘다. 해당하면 제안을 보이되 근거가 약하다고 알린다.
LOW_CONFIDENCE_TOP = 0.5
LOW_CONFIDENCE_MARGIN = 0.1
NEUTRAL_IDS = "abc"  # 모델에 보내는 후보 이름. 최대 후보 수만큼 있다.


DECISION_QUESTION = ("확인된 예산 조건과 검토 초점에서 다음 결정을 위해 가장 먼저 확인할 정보를 하나 고르세요. "
                     "운영 효과와 예산 변동 사유는 문서에서 아직 확인되지 않았습니다.")
# 문서에 사유가 적혀 있으면 질문도 그렇게 말한다. 예전에는 늘 '사유 미확인'이라고 해 상태(stated)와 어긋났다.
DECISION_QUESTION_STATED = ("확인된 예산 조건과 검토 초점에서 다음 결정을 위해 가장 먼저 확인할 정보를 하나 고르세요. "
                            "예산 변동 사유는 문서에 적혀 있지만 항목별 금액은 확인되지 않았고, "
                            "운영 효과는 아직 확인되지 않았습니다.")


def decision_question(state: dict[str, Any]) -> str:
    stated = state.get("document_context", {}).get("change_reason", {}).get("status") == "stated"
    return DECISION_QUESTION_STATED if stated else DECISION_QUESTION


@dataclass(frozen=True)
class Decision:
    action: str | None  # 확인할 정보. 후보가 없으면(두 연도 금액이 같고 모두 충족) None
    decided_by: str  # "rule": 후보가 하나 이하라 모델을 부르지 않음 · "model": Zoro-1이 고름
    probabilities: dict[str, float] | None = None
    input_tokens: int | None = None

    @property
    def low_confidence(self) -> bool:
        if self.decided_by != "model" or not self.probabilities:
            return False
        ranked = sorted(self.probabilities.values(), reverse=True) + [0.0]
        return ranked[0] < LOW_CONFIDENCE_TOP or ranked[0] - ranked[1] < LOW_CONFIDENCE_MARGIN


def decide(client: ZoroClient | None, state: dict[str, Any], allowed: dict[str, str]) -> Decision:
    """Pick what to confirm next. One candidate or none needs no model; otherwise Zoro-1 chooses."""
    if len(allowed) <= 1:
        return Decision(next(iter(allowed), None), "rule")
    if client is None:
        raise ZoroError("not_configured")
    # 후보 ID는 중립 이름(a·b·c)으로 보낸다. 설명적 ID('essential_floor' 등)가 설명문과 별개로 선택을 끌어당기는
    # 것을 확인했다(docs/zoro-order-check-20261209.md). 응답은 원래 ID로 되돌린다.
    names = dict(zip(NEUTRAL_IDS, allowed))
    choice = client.choose(state, decision_question(state), {name: allowed[info] for name, info in names.items()})
    return Decision(names[choice.action], "model", {names[name]: p for name, p in choice.probabilities.items()},
                    choice.input_tokens)


def model_state(request: BudgetRequest, options: Options) -> dict[str, Any]:
    return {"metric": request.metric, "unit": request.unit, "operator": request.operator,
            "user_bound": str(request.limit), "scenarios": options.scenarios, "focus": options.focus,
            "change_between_years": str(options.change),
            # 문서에서 인용으로 확인한 사실만 넣는다. 필수 비용 내역은 아직 읽지 않는다.
            "document_context": {
                "change_reason": ({"status": "stated", "text": options.reason.text, "page": options.reason.page}
                                  if options.reason else {"status": "unknown"}),
                "essential_costs": {"status": "unknown"}},
            "operational_impact": "unknown"}
