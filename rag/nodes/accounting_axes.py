"""공공 회계 자료에서 수치 성격, 집계 범위, 표시 단위를 해석하는 기준.

상위 성격을 요청하면 하위 성격도 충족한다. 반면 두 원문 중 하나만 하위 성격을
명시한 경우에는 같은 기준인지 확정할 수 없다. 집계 범위는 같은 축 안에서만
서로 배타적이다. 원문 표기와 비교용 이름을 구분해 근거에는 원문을 남긴다.
"""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ValueNature:
    aliases: tuple[str, ...] = ()
    parent: str | None = None


BUDGET = "예산"
ACCOUNTING_NATURE_AXES = {
    BUDGET: ValueNature(),
    "본예산": ValueNature(("당초예산",), parent=BUDGET),
    "추경": ValueNature(("추가경정", "추가경정예산", "추경예산", "수정예산"), parent=BUDGET),
    "정부안": ValueNature(parent=BUDGET),
    "요구안": ValueNature(parent=BUDGET),
    "결산": ValueNature(),
    "실적": ValueNature(("집행 실적",)),
    "전망": ValueNature(),
    "잠정": ValueNature(),
    "추정": ValueNature(),
    "계획": ValueNature(),
}
_NATURE_LABELS = {
    label: name
    for name, nature in ACCOUNTING_NATURE_AXES.items()
    for label in (name, *nature.aliases)
}
NATURE_NAMES = {label.replace(" ", ""): name for label, name in _NATURE_LABELS.items()}
# 긴 표기를 먼저 읽어 상위 이름이 하위 이름의 일부로 다시 잡히지 않게 한다.
NATURE_WORDS = re.compile("|".join(
    r"\s*".join(map(re.escape, label.split()))
    for label in sorted(_NATURE_LABELS, key=len, reverse=True)
))


def is_subtype(value: str, parent: str) -> bool:
    nature = ACCOUNTING_NATURE_AXES.get(value)
    return nature is not None and nature.parent == parent


EXPENDITURE = "지출"
EXPENDITURE_PLAN = EXPENDITURE + "계획"
AGGREGATION_AXES = {
    "budget_account": (EXPENDITURE, "수입"),
    "consolidation": ("연결", "별도"),
    "organization": ("기관전체", "세부항목", "하위항목"),
}
SCOPE_ALIASES = {
    **{account + suffix: account for account in AGGREGATION_AXES["budget_account"]
       for suffix in ("계획", BUDGET)},
    **{scope + "기준": scope for scope in AGGREGATION_AXES["consolidation"]},
    "기관전체합계": "기관전체",
}
_ACCOUNT = "(?:" + "|".join(AGGREGATION_AXES["budget_account"]) + ")"
PLAN_SCOPE = re.compile(_ACCOUNT + r"\s*계획(?![가-힣])")
SCOPE_WORDS = re.compile(
    r"(?:집계\s*범위|포함\s*범위)\s*[:：]\s*([^;|\n()]+)|"
    r"기관\s*전체(?:\s*합계)?|연결(?:\s*기준)?|별도(?:\s*기준)?|"
    r"부서\s+[A-Za-z가-힣0-9]+|(?:세부|하위)\s*항목|"
    + _ACCOUNT + rf"\s*(?:계획|{BUDGET})(?![가-힣])"
)


def scope_axis(scope: str) -> str | None:
    if scope.startswith("부서"):
        return "organization"
    return next((axis for axis, members in AGGREGATION_AXES.items() if scope in members), None)


# 평탄화된 표에서 허용하는 단위와 (차원, 10의 지수). 원화 검증에는 원화 배율만 노출한다.
DECLARED_UNITS = {
    "원": ("krw", 0), "천원": ("krw", 3), "백만원": ("krw", 6), "억원": ("krw", 8),
    "USD": ("usd", 0), "US$": ("usd", 0), "%": ("percent", 0), "명": ("people", 0),
    "건": ("count", 0), "일": ("days", 0), "개": ("items", 0),
}
WON_SCALE = {unit: 10 ** power for unit, (dimension, power) in DECLARED_UNITS.items() if dimension == "krw"}
WON_PATTERN = "|".join(map(re.escape, WON_SCALE))
OTHER_UNIT_PATTERN = "|".join(re.escape(unit) for unit in DECLARED_UNITS if unit not in WON_SCALE)

# 다른 통화가 함께 표기됐는지 확인하는 용도다. 환산을 허용하는 단위에는 추가하지 않는다.
CURRENCY_NAMES = {
    "KRW": ("원", "원화", "won"),
    "USD": ("달러", "달러화", "미달러", "미화", "dollar", "dollars"),
    "EUR": ("유로", "유로화", "euro", "euros"),
    "JPY": ("엔", "엔화", "yen"),
    "CNY": ("위안", "위안화", "인민폐", "RMB", "yuan", "renminbi"),
    "GBP": ("파운드", "파운드화", "pound", "pounds", "sterling"),
    "CHF": ("스위스프랑", "프랑", "franc"),
    "CAD": ("캐나다달러",),
    "AUD": ("호주달러",),
    "NZD": ("뉴질랜드달러",),
    "HKD": ("홍콩달러",),
    "SGD": ("싱가포르달러",),
    "INR": ("루피", "rupee", "rupees"),
    "VND": ("베트남동", "dong"),
}
_CURRENCY_LABELS = [name for code, names in CURRENCY_NAMES.items() for name in (code, *names)]
CURRENCY_PATTERN = "|".join(map(re.escape, _CURRENCY_LABELS))
# '지원금'의 '원'처럼 한 글자 통화명은 단어 안에서 통화로 단정하지 않는다.
EMBEDDED_CURRENCY_PATTERN = "|".join(re.escape(name) for name in _CURRENCY_LABELS if len(name) > 1)
