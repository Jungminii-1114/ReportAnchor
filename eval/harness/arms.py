"""비교군(arm). 앱 코드에는 평가 스위치를 넣지 않고, 실행 중에만 엔진 구성 요소를 바꿔 끼운다.

- full: 현재 코드 그대로.
- no-n03: N-03 근거 검증을 끈다. 근거 참조가 있는 모든 주장을 '지지'로 넘긴다. N-03 앞뒤의 코드 규칙
  (공개 투영의 근거 참조 확인 등)은 그대로 남으므로 "모델 검증 단계만 뺀 구성"이다.
- 12-10 이전 정책은 arm이 아니라 `--repo`로 그 커밋의 체크아웃을 지정해 돌린다(같은 하니스, 다른 엔진).
"""
from __future__ import annotations

from contextlib import contextmanager

ARMS = ("full", "no-n03")


@contextmanager
def arm(name: str):
    if name not in ARMS:
        raise ValueError(f"arm은 {ARMS} 중 하나여야 합니다.")
    if name == "full":
        yield
        return
    import rag.nodes.verify_grounding as vg

    original = vg.VerifyGroundingNode.run

    def run_without_verification(self, request_ref, draft, evidence_bundle):
        checks = [vg.ClaimVerification(claim.claim_id, vg.Verdict.SUPPORTED, "N-03 disabled for evaluation",
                                       list(claim.evidence_refs))
                  for claim in draft.claims if claim.evidence_refs]
        return self._build_report(request_ref, checks=checks, failed_items=[], diagnostics={},
                                  eligible_count=len(checks))

    vg.VerifyGroundingNode.run = run_without_verification
    try:
        yield
    finally:
        vg.VerifyGroundingNode.run = original
