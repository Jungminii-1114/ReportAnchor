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
    r"\s*(?:맞아(?:요)?|맞죠|맞지요|맞는\s*거(?:지|야|죠|예요)?|맞지|맞나요|맞나|맞습니까|사실이야|사실인가요|맞는지\s*확인해\s*(?:줘|주세요))\s*[.!?？]*"
    r"(?:\s*원문으로\s*확인해\s*(?:줘|주세요)\s*[.!?？]*)?$"
)
# 문장 앞의 출처 표현("관광 보고서에서", "H4 문서에 따르면")만 벗긴다. 출처 이름은 숫자 없는 단어 두 개까지이고
# 문서를 가리키는 말(보고서·문서·자료·가이드라인·안내서·파일, 또는 H4 같은 식별자)로 끝나야 한다.
# "2024년 서울 조사에서", "국내 조사에서", "조사에서는"처럼 연도·지역·조건이 담긴 말은 주장의 일부로 남긴다.
_SOURCE_PREFIX = re.compile(
    r"^(?:(?:[가-힣A-Za-z·]+\s+){0,2}?"
    r"(?:[가-힣A-Za-z·]*(?:보고서|문서|자료|가이드라인|안내서|파일)|(?<![A-Za-z0-9])[A-Za-z]{1,3}\d{1,3}(?:\s*(?:문서|보고서|자료|파일))?)"
    r"|조사)"  # 꾸밈말 없는 "조사에는"은 출처 표현이다
    r"\s*(?:에서|에\s*따르면|에\s*의하면|에는|엔|상으로는|기준으로)(?![가-힣])\s*[,，]?\s*"
)
_QUOTATIVE = re.compile(
    r"(?:이?라는|는)\s*(?:말|주장|설명)(?:이|은|는)?$|이?라고\s*(?:했는데|하는데)?$"
    r"|이?라는데$"
)
_CATEGORICAL = re.compile(r"무조건\s*[^.!?？\n]+(?:야|인가요|예요|에요|죠)\s*[?？]+$")
_QUANTITY = r"(?:\d\s*(?:백만\s*원|천\s*원|억\s*원|원|%|건|명|개|일|달러)|[$€£₩]\s*\d+(?:,\d{3})*(?:\.\d+)?)"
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
_VERIFICATION = re.compile(r"검증|검토|확인|주장|사실|맞|충족|부합|만족")
_QUOTED = re.compile(r'["“]([^"“”\n]+)["”]')
_QUANTITY_END = re.compile(_QUANTITY + "$")
# "4,566백만원이 맞아?" leaves a subject particle after the amount; drop it before closing the sentence.
_QUANTITY_PARTICLE = re.compile("(" + _QUANTITY + r")\s*(?:이|가|(?:이?라는|인)\s*(?:게|것이|거))$")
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

    if split_summary_and_amounts(text) or yes_no_question(text):
        return "qa", text

    if (statement := claim_request(text)) is not None:
        return "claim_verification", statement
    if _CRITERIA_REQUEST.search(text) or _THRESHOLD_REQUEST.search(text):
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


def quoted_statement(text: str) -> str | None:
    """Return the only quoted statement; a quoted term, a question, or two statements stay unclear."""
    statements = [q.strip() for q in _QUOTED.findall(text)]
    if len(statements) != 1 or not _FACT.search(statements[0]) or is_request_not_statement(statements[0]):
        return None
    return statements[0]


def is_plain_question(text: str) -> bool:
    """A question or request that does not ask to verify a claim or check a criterion."""
    return is_request_not_statement(text) and not _VERIFICATION.search(text)


def yes_no_question(text: str) -> bool:
    """Keep informal non-numeric confirmations in QA, including the original question."""
    text = text.strip()
    # 문서 식별자(H1)와 연도(2025년)는 수량이 아니다. 그것을 뺀 뒤에도 숫자가 있으면 수량 확인으로 본다.
    numeric = re.sub(r"(?<![A-Za-z0-9])[A-Za-z]{1,3}\d{1,3}(?![A-Za-z0-9])|(?<!\d)(?:19|20)\d{2}\s*년(?:도)?", " ", text)
    if (re.search(r"\d", numeric) or _CLAIM_PREFIX.search(text) or _CLAIM_SUFFIX.search(text)
            or _CRITERIA_REQUEST.search(text) or _THRESHOLD_REQUEST.search(text)):
        return False
    return bool(_CONFIRMATION.search(text) or _CATEGORICAL.search(text))


def claim_request(text: str) -> str | None:
    """Extract the user's statement while keeping criteria questions on T-02."""
    text = text.strip()
    if _CLAIM_PREFIX.search(text) or _CLAIM_SUFFIX.search(text):
        return _CLAIM_SUFFIX.sub("", _CLAIM_PREFIX.sub("", text)).strip(" ,，:：")
    if _CRITERIA_REQUEST.search(text) or _THRESHOLD_REQUEST.search(text):
        return None
    confirmation = _CONFIRMATION.search(text)
    if not confirmation:
        return None
    statement = _SOURCE_PREFIX.sub("", text[:confirmation.start()]).strip(" ,，\"“”")
    statement = _QUOTATIVE.sub("", statement).strip()
    if not _FACT.search(statement) or is_request_not_statement(statement):
        return None
    statement = _QUANTITY_PARTICLE.sub(r"\1", statement)
    return statement + "이다." if _QUANTITY_END.search(statement) else statement
