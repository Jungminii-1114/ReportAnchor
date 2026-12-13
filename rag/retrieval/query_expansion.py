"""질문 표현과 원문 단어가 다를 때 한 번 더 찾기 위한 동의어·약칭 확장(이슈 #59).

확장은 첫 검색 결과가 비었을 때 한 번만 쓰며,
찾은 근거는 그대로 N-02·N-03 검증을 거치므로 확장어가 답의 내용을 바꾸지는 않는다.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from types import MappingProxyType


@dataclass(frozen=True)
class SynonymProfile:
    """질문에 있는 표현별로 덧붙일 검색어를 정한다. 사전 순서가 확장 순서다."""

    name: str
    glossary: Mapping[str, tuple[str, ...]]


# 공공·연구기관 보고서의 기존 검색 어휘. 관련 검색어가 같은 사실을 뜻한다고 가정하지 않는다.
PUBLIC_BUDGET = SynonymProfile("public_budget", MappingProxyType({
    "감사": ("지적사항", "시정조치", "재발방지"),
    "지적": ("지적사항", "시정조치", "개선조치"),
    "대응": ("조치", "대책", "조치결과"),
    "개선": ("개선조치", "개선방안", "보완"),
    "예산": ("사업비", "편성", "재원"),
    "사업비": ("예산", "총사업비"),
    "인건비": ("인력비", "보수", "급여"),
    "집행률": ("집행실적", "집행액"),
    "실적": ("성과", "달성"),
    "성과": ("실적", "성과지표", "달성도"),
    "목표": ("목표치", "목표값"),
    "인력": ("인원", "정원", "현원"),
    "인원": ("인력", "정원", "현원"),
    "출연금": ("정부출연금", "출연"),
    "R&D": ("연구개발",),
    "연구개발": ("R&D",),
}))
NEUTRAL = SynonymProfile("neutral", MappingProxyType({}))
_PROFILES = {profile.name: profile for profile in (PUBLIC_BUDGET, NEUTRAL)}


def expand_query(question: str, profile: SynonymProfile | None = None) -> str | None:
    """확장어를 붙인 검색어. 붙일 말이 없으면 None.

    직접 지정한 프로필이 우선이다. 생략하면 REPORTANCHOR_SYNONYM_PROFILE을 읽고,
    미설정 시 기존 public_budget을 쓴다. neutral이나 알 수 없는 이름은 확장을 끈다.
    """
    if profile is None:
        name = os.getenv("REPORTANCHOR_SYNONYM_PROFILE", PUBLIC_BUDGET.name)
        profile = _PROFILES.get(name, NEUTRAL)
    extra = []
    for term, synonyms in profile.glossary.items():
        if term in question:
            extra.extend(s for s in synonyms if s not in question and s not in extra)
    return f"{question} {' '.join(extra)}" if extra else None
