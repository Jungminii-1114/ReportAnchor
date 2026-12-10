"""Route a single web question to an existing ReportAnchor workflow."""

import re

from rag.nodes._claim_guards import asks_for_whole_document, is_request_not_statement
from rag.web.conversation import evidence_question
from rag.workflows.document_summary import split_summary_and_amounts


_SEARCH_PREFIX = re.compile(r"^검색(?:\s*만)?\s*[:：]\s*")
_SEARCH_SUFFIX = re.compile(
    r"\s*(?:관련\s*)?(?:(?:원문|근거|출처|페이지|검색\s*결과)\s*만|검색\s*만)"
    r"(?:\s*(?:검색|찾아|보여|알려|해)\s*(?:줘|주세요|줄래요?))?\s*[.!?？]*$"
)
_NO_ANSWER = re.compile(r"(?:답변|생성|요약)(?:은|는|을)?\s*(?:빼고|없이|하지\s*말고)")
_CLAIM_PREFIX = re.compile(
    r"^(?:(?:다음\s*)?(?:주장|문장)(?:을)?\s*(?:검증(?:해\s*(?:줘|주세요))?)?"
    r"|검증(?:해\s*(?:줘|주세요))?)\s*[:：]\s*"
)
_CLAIM_SUFFIX = re.compile(
    r"\s*(?:이\s*주장(?:을)?\s*)?(?:원문(?:으로|과\s*대조해)\s*)?검증\s*해\s*(?:줘|주세요|줄래요?)\s*[.!?？]*$"
)
_CONFIRMATION = re.compile(
    r"\s*(?:맞아(?:요)?|맞지|맞나요|맞나|맞습니까|사실이야|사실인가요|맞는지\s*확인해\s*(?:줘|주세요))\s*[.!?？]*"
    r"(?:\s*원문으로\s*확인해\s*(?:줘|주세요)\s*[.!?？]*)?$"
)
_QUOTATIVE = re.compile(r"(?:이?라는|는)\s*(?:말|주장|설명)(?:이|은|는)?$|이?라고\s*(?:했는데|하는데)?$")
_QUANTITY = r"\d\s*(?:백만\s*원|천\s*원|억\s*원|원|%|건|명|개)"
_CRITERIA_REQUEST = re.compile(
    r"기준(?:을|에|과)?\s*(?:충족|부합|맞|만족|검토)"
    r"|(?:이어야|여야|해야|돼야|되어야)[^.!?\n]{0,30}(?:충족|부합|만족|기준)"
    r"|(?:평가|검토)\s*기준[^.!?\n]{0,24}(?:충족|부합|만족|맞)"
)
_THRESHOLD_REQUEST = re.compile(
    _QUANTITY + r"\s*(?:(?:이상|이하|초과|미만)인지"
    r"|(?:을|를)?\s*(?:넘는지|웃도는지|밑도는지))\s*(?:검토|확인|알려|판정)"
)
_FACT = re.compile(_QUANTITY + r"|[가-힣]다[.]?$")
_QUANTITY_END = re.compile(_QUANTITY + "$")
# "4,566백만원이 맞아?" leaves a subject particle after the amount; drop it before closing the sentence.
_QUOTED_CLAIM = re.compile(
    r'^\s*(?:다음\s*)?(?:주장|문장)(?:이|가)?\s*(?:원문과\s*)?맞는지\s*'
    r'(?:검증|확인)\s*해\s*(?:줘|주세요)\s*[:：]\s*["“](?P<claim>.+?)["”]\s*[.!?？]*$'
)
_CRITERIA_END = re.compile(
    r'(?:인지(?:를)?\s*)?(?:각각\s*)?(?:검토|판정)\s*해\s*(?:줘|주세요)\s*[.!?？]*$'
)
_CRITERIA_BOUND = re.compile(r"(?:" + _QUANTITY + r"|\d\s*월)\s*(?:이상|이하|초과|미만|이내)")
_SEPARATE_TASK = re.compile(r"요약|비교\s*해|정리\s*한\s*뒤|알려\s*주고|계산\s*한\s*뒤")

_QUANTITY_PARTICLE = re.compile("(" + _QUANTITY + r")\s*(?:이|가)$")
# "출연금 찾아줘" keeps only the subject as search keywords.
_SEARCH_VERB = re.compile(r"\s*(?:을|를)?\s*(?:찾아|검색해|보여|알려)\s*(?:줘|주세요|줄래요?)\s*[.!?？]*$")
_COMPARISON = re.compile(
    r"비교\s*(?:해|부탁|하고\s*싶|[?？.!]*$)"
    r"|(?:증감률|변화율|증감액|차액|차이|증감)(?:을|를|은|는|가)?\s*(?:얼마|계산|알려|보여)"
    r"|(?:증감률|변화율|증감액)\s*[?？.!]*$|전년\s*대비[^.\n]{0,30}(?:얼마나|어떻게)"
    r"|몇\s*(?:퍼센트|%)|얼마나\s*차이"
)
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}\s*년|[’'‘]\d{2}\s*년")
_CHANGE = re.compile(r"대비|차이|차액|증감|늘었|줄었|증가|감소|변화|나란히")
_DOCUMENT_SUMMARY = re.compile(
    r"(?:문서|보고서|계획서|자료)(?:를|을|의)?\s*(?:한눈에\s*)?(?:요약|핵심\s*(?:내용|요약|정리))"
    r"|(?:문서|보고서|계획서|자료)에\s*(?:대해(?:서)?|관해(?:서)?)\s*(?:간단히|간략히)\s*(?:설명|정리|소개)"
    r"|^(?:간단히\s*)?요약(?:해\s*(?:줘|주세요|줄래요?))?\s*[.!?？]*$"
)


def route_question(query: str) -> tuple[str, str]:
    """Choose one workflow and its input, keeping the question for QA and comparisons."""
    text = query.strip()
    if evidence_question(text) is not None:
        return "qa", text

    prefix = _SEARCH_PREFIX.search(text)
    suffix = _SEARCH_SUFFIX.search(text)
    if prefix or suffix or _NO_ANSWER.search(text):
        keywords = _SEARCH_PREFIX.sub("", text)
        keywords = _SEARCH_SUFFIX.sub("", _NO_ANSWER.sub("", keywords)).strip(" ,，:：")
        keywords = _SEARCH_VERB.sub("", keywords).strip(" ,，:：")
        if not keywords:
            raise ValueError("검색할 항목이나 키워드를 함께 적어 주세요.")
        return "search", keywords

    if split_summary_and_amounts(text):
        return "qa", text

    if (statement := claim_request(text)) is not None:
        return "claim_verification", statement
    if criteria_request(text):
        return "criteria_review", text

    summary = asks_for_whole_document(text) or _DOCUMENT_SUMMARY.search(text)
    comparison = _COMPARISON.search(text) or (len(set(_YEAR.findall(text))) >= 2 and _CHANGE.search(text))
    if summary and comparison:
        return "clarification", text
    if summary:
        return "summary", text
    if comparison:
        return "comparison", text
    return "qa", text


def criteria_request(text: str) -> bool:
    """Recognize explicit review of a bounded criterion while leaving separate tasks to the router."""
    return bool(_CRITERIA_REQUEST.search(text) or _THRESHOLD_REQUEST.search(text)
                or (_CRITERIA_END.search(text) and _CRITERIA_BOUND.search(text)
                    and not _SEPARATE_TASK.search(text)))


def claim_request(text: str) -> str | None:
    """Extract the user's statement while keeping criteria questions on T-02."""
    text = text.strip()
    if quoted := _QUOTED_CLAIM.fullmatch(text):
        return quoted["claim"].strip()
    if _CLAIM_PREFIX.search(text) or _CLAIM_SUFFIX.search(text):
        return _CLAIM_SUFFIX.sub("", _CLAIM_PREFIX.sub("", text)).strip(" ,，:：")
    if criteria_request(text):
        return None
    confirmation = _CONFIRMATION.search(text)
    if not confirmation:
        return None
    statement = _QUOTATIVE.sub("", text[:confirmation.start()].strip(" ,，\"“”")).strip()
    if not _FACT.search(statement) or is_request_not_statement(statement):
        return None
    statement = _QUANTITY_PARTICLE.sub(r"\1", statement)
    return statement + "이다." if _QUANTITY_END.search(statement) else statement
