"""N-03이 지지한 주장을 확정하기 전에 코드로 확인하는 조건. 판정을 올리지 않고 보류만 한다."""
from __future__ import annotations

import re

from rag.contracts import EvidenceItem
from rag.nodes._table_evidence import table_year_rows, two_digit_century

_FOUR_DIGIT = re.compile(r"(?<![\d,.])((?:19|20)\d{2})\s*년")
_TWO_DIGIT = re.compile(r"[’'‘](\d{2})(?=\s*(?:년|예산|실적))")
_CLAIM_YEAR = re.compile(r"(?<![\d,.])((?:19|20)\d{2})\s*년|[’'‘](\d{2})\s*년?")
_AMOUNT = re.compile(r"(?<![\d,.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?=\s*(?:조|억|백만|천)?원)")
_WHOLE_DOCUMENT = re.compile(
    r"(?:문서|보고서|자료|사업\s*계획|계획서|\d+\s*(?:쪽|페이지))\s*(?:의\s*)?(?:전체|전반|전부)|"
    r"전체\s*(?:핵심\s*)?(?:내용|요약)|전체(?:를|을)\s*요약")
_WHOLE_REQUEST = re.compile(r"전체|모두|전부|모든\s*(?:쪽|페이지|절)")
_SUMMARY_REQUEST = re.compile(r"요약|핵심\s*내용|누락")
_PERIOD_AMOUNT = re.compile(
    r"((?:19|20)\d{2}|[’'‘]\d{2})\s*년(?:도)?[^\d]{0,30}?(\d{1,3}(?:,\d{3})+|\d+)\s*(백만원|천원|억원|원)")


# 질문·요청 문장은 사실 주장이 아니다. '맞아?', '알려줘', '요약해 줘'처럼 끝나는 문장.
_QUESTION_END = re.compile(
    r"(?:[?？]|(?:맞아|맞지|맞나|맞나요|맞습니까|맞는지|사실이야|사실인가요|인가요|일까|는가|나요)\s*[?？]?|"
    r"(?:알려|적어|요약해|보여|확인해|정리해|찾아|비교해|계산해|설명해|구분해)\s*(?:줘|주세요|줄래|줄래요|봐)\s*[.!]?)\s*$")


def is_request_not_statement(claim_text: str) -> bool:
    """질문·요청 어미를 검사한다. 질문 속에 인용된 평서문은 허용한다."""
    return bool(_QUESTION_END.search(claim_text.strip()))


def asserted_fact(claim_text: str) -> str:
    """T-02는 기준 원문과 판정을 함께 넘긴다. 원문에 대한 사실 주장 부분만 확인한다."""
    return claim_text.rsplit("판단 근거 사실:", 1)[-1].strip()


def _years_in(items):
    text = "\n".join(item.context_text for item in items)
    years = {int(y) for y in _FOUR_DIGIT.findall(text)}
    century = two_digit_century(text)
    short = {int(y) for y in _TWO_DIGIT.findall(text)}
    return years | {century * 100 + y for y in short}


def withhold_reason(claim_text: str, items: list[EvidenceItem]) -> str | None:
    """지지 판정을 유지할 수 없는 이유. 문제가 없으면 None."""
    fact = asserted_fact(claim_text)
    if is_request_not_statement(fact):
        return "질문이나 요청 문장을 주장으로 옮긴 것이라 사실로 확정할 수 없다."
    if _WHOLE_DOCUMENT.search(fact):
        return "검색한 일부 근거로 문서 전체에 대한 주장을 확정할 수 없다."
    available = _years_in(items)
    for four, two in _CLAIM_YEAR.findall(fact):
        known = int(four) in available if four else any(y % 100 == int(two) for y in available)
        if not known:
            return "주장의 연도를 인용한 근거에서 확인할 수 없다."
    compact = "".join(fact.split())
    rows = [row for item in items for row in table_year_rows(item)]
    for amount in _AMOUNT.findall(fact):
        owners = [row for row in rows if amount in row["year_values"].values()]
        if not owners:
            continue
        in_rows = sum(list(row["year_values"].values()).count(amount) for row in owners)
        text = "\n".join(item.context_text for item in items)
        everywhere = len(re.findall(r"(?<![\d,.])" + re.escape(amount) + r"(?!\d|,\d|\.\d)", text))
        # 금액이 특정 표의 행에만 있으면 주장에도 그 행의 이름이 있어야 한다.
        if everywhere <= in_rows and not any("".join(row["row_label"].split()) in compact for row in owners):
            return "금액이 속한 표의 행 이름이 주장에 없어 어느 항목의 값인지 확정할 수 없다."
    return None


# 값의 성격. 본예산과 추경처럼 성격이 명시적으로 다른 두 금액은 모순이 아니다(이슈 #59).
_VALUE_KIND = re.compile(r"추가경정(?:예산)?|추경(?:예산)?|수정예산|본예산|당초예산|결산|집행\s*실적|정부안|요구안")
_KIND_CANON = {"추가경정": "추경", "추가경정예산": "추경", "추경예산": "추경", "수정예산": "추경",
               "당초예산": "본예산", "집행실적": "결산"}


def _value_kind(text: str) -> str | None:
    """문장이 밝힌 값의 성격 하나. 없거나 둘 이상이면 None(성격을 모름)."""
    kinds = {_KIND_CANON.get("".join(m[0].split()), "".join(m[0].split())) for m in _VALUE_KIND.finditer(text)}
    return next(iter(kinds)) if len(kinds) == 1 else None


def conflicting_claims(claims: list[tuple[str, str]]) -> set[str]:
    """같은 항목·연도·단위에 다른 금액을 주장하는 claim_id.

    두 문장이 서로 다른 성격(예: 본예산과 추경)을 각각 밝혔으면 모순으로 보지 않는다. 한쪽이라도 성격을
    밝히지 않았으면 같은 값을 말하는지 알 수 없으므로 지금처럼 모순으로 본다.
    """
    seen = {}
    for claim_id, text in claims:
        subject = re.sub(r"^(?:(?:19|20)\d{2}|[’'‘]\d{2})\s*년(?:도)?\s*", "", text.strip())
        subject = re.split(r"(?:은|는|이|가|의)\s", subject, maxsplit=1)[0]
        subject = _VALUE_KIND.sub("", "".join(subject.split())).removesuffix("총액")
        if "아니라" in text:
            continue
        kind = _value_kind(text)
        for year, amount, unit in _PERIOD_AMOUNT.findall(text):
            seen.setdefault((subject, year[-2:], unit), []).append((int(amount.replace(",", "")), kind, claim_id))
    conflicts = set()
    for entries in seen.values():
        for n, (amount, kind, claim_id) in enumerate(entries):
            for other_amount, other_kind, other_id in entries[n + 1:]:
                if amount != other_amount and not (kind and other_kind and kind != other_kind):
                    conflicts.update((claim_id, other_id))
    return conflicts


def asks_for_whole_document(question: str) -> bool:
    return bool(_WHOLE_REQUEST.search(question) and _SUMMARY_REQUEST.search(question))
