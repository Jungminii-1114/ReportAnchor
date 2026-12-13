"""후속 맥락 처리(설계 초안 5-3절). N-10 앞뒤에서 코드로 판단하는 순수 함수만 둔다.

- `followup_kind`: none | scope_correction | format_change | confusion | complaint
- `output_format`: 요약·형식 변경 요청에서 읽은 출력 형식(form·length·max_sentences)
- `by_page_request`: "각 페이지 개요"처럼 전체 쪽을 한 행씩 보는 요청(T-05 by_page)
- `document_overview_request`: "H5 문서에 대해 알려줘"처럼 문서 전체를 설명해 달라는 요청(T-05 overview)

일상 대화("고마워", "안녕")는 어느 후속 종류에도 걸리지 않는다. 직전 턴이 없으면 후속으로 보지 않는다.
"""

from __future__ import annotations

import re
from typing import Any

from rag.nodes._claim_guards import is_request_not_statement
from rag.retrieval.tokenizer import EXCLUDED_TAGS, kiwi
from rag.web.query_router import claim_request, yes_no_question

FOLLOWUP_KINDS = ("none", "scope_correction", "format_change", "confusion", "complaint")
FORMS = ("sentences", "bullets", "table", "outline")
LENGTHS = ("short", "normal", "detailed")

# 형식 변경: 새 사실을 묻지 않고 직전 결과의 모양만 바꾸는 짧은 요청.
_FORM_PATTERNS = (
    ("table", re.compile(r"(?<![가-힣])표(?:로|형식|형태)|\btable\b", re.IGNORECASE)),
    ("bullets", re.compile(r"불릿|글머리|목록(?:으로|형)|항목별로|\bbullet", re.IGNORECASE)),
    ("outline", re.compile(r"개요(?:로|형)|목차(?:로|형)|\boutline\b", re.IGNORECASE)),
    ("sentences", re.compile(r"문장(?:형|으로)|서술형|줄글|\bsentences?\b", re.IGNORECASE)),
)
_SHORT_RE = re.compile(r"짧게|간단히|간략히|한\s*줄로|한두\s*문장|요점만|핵심만|\bshort(?:er)?\b|\bbrief\b", re.IGNORECASE)
# 줄 수 지정: "3줄로", "세 문장으로", "핵심 3줄만". 줄 수는 1-10만 받는다.
_LINE_COUNT_RE = re.compile(r"(?<![가-힣\d])(\d{1,2}|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*(?:줄|문장)(?![가-힣]*(?:바꿈|간격))"
                            r"(?:\s*(?:로|으로|만|이내|정도|안으로|안에|짜리|컷))*")
_ENGLISH_LINE_COUNT = re.compile(r"\b(10|[1-9])[\s-]*(?:lines?|sentences?)\b", re.IGNORECASE)
_KOREAN_COUNTS = {"한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9, "열": 10}
# 줄이기 요청: "너무 길어", "줄여 줘". 길이 단서(short)로 읽는다.
# "비용을 줄이는 법"처럼 내용을 묻는 말은 줄이기 요청이 아니다. 직전 답을 줄여 달라는 말만 받는다.
_SHORTEN_RE = re.compile(r"줄여\s*(?:줘|주세요|줄래|봐|달라)|짧게\s*줄|너무\s*길(?:어|다|네|잖|군)|길어서|길어요")
_DETAILED_RE = re.compile(r"자세히|자세하게|자세한|길게|상세히|상세하게|상세한|구체적으로\s*(?:설명|정리|풀어)|\bdetail", re.IGNORECASE)

# 범위 정정: 직전 답변이 다른 문서를 다뤘다는 지적.
_SCOPE_CORRECTION_RE = re.compile(
    r"(?:이|그|저|방금|위)\s*(?:문서|자료|파일|답변|내용|거|건|게)\S*\s*.{0,20}?(?:이야기|얘기|내용|문서)\s*"
    r"(?:인데|잖아|이잖|아니|아냐|같은데|이던데|이네)"
    r"|(?:문서|자료)\s*(?:가|를)?\s*(?:잘못|틀리게)\s*(?:가져|골라|봤|인용|찾)"
    r"|(?:다른|엉뚱한)\s*(?:문서|자료|파일)\s*(?:내용|이야기|얘기)?\s*(?:인데|잖아|이네|가져|을|를|이)"
)
# "H5가 아니라 H1"처럼 부정한 이름 뒤에 바로잡는 이름이 오는 표현. 문서 이름이 확인될 때만 범위 정정으로 본다
# (사실값 정정 "30원이 아니라 20원"은 범위 정정이 아니다).
_NEGATION_RE = re.compile(r"(?:가|이|은|는)?\s*(?:아니라|아니고|말고)\s*")
# 이해하지 못했다는 반응. "?" 하나만 보낸 경우도 포함한다.
_CONFUSION_RE = re.compile(
    r"^\s*[?？]+\s*$|모르겠|이해가?\s*(?:안|잘\s*안)|무슨\s*(?:말|소리|뜻)|그러니까\s*(?:무슨|뭐|어떤)"
    r"|무슨\s*문서(?:인데|야|냐|예요|에요)|뭔\s*소리|헷갈"
)
# 결과 품질에 대한 불만.
_COMPLAINT_RE = re.compile(
    r"뜬구름|두루뭉술|애매(?:해|하|한)|엉터리|이상(?:해|하|한데)|틀렸|틀린\s*(?:것|거|답)|잘못\s*(?:됐|된|나왔)"
    r"|별로(?:야|네|다)|쓸모\s*없|도움이?\s*안|대충|왜\s*이래|성의\s*없"
)
_SMALL_TALK_RE = re.compile(r"^\s*(?:고마워|감사|땡큐|thank|안녕|반가|좋아|굿|ㅇㅋ|오케이|ok|okay|알겠)\S*\s*[.!\x7e]*\s*$",
                            re.IGNORECASE)
# 수락: 긍정 표현과 허용한 종결어미·문장부호만 전체 일치한다("예산은?" 같은 새 질문은 수락이 아니다).
_AFFIRMATIVE_RE = re.compile(
    r"^\s*(?:응|웅|네|넵|예|그래|맞아|좋아|ㅇㅇ|yes|yep|ok|okay|오케이|부탁해|다시\s*해|그렇게\s*해)"
    r"(?:요|용|줘|\s*줘|주세요|\s*주세요|봐|\s*봐\s*줘)?\s*[.!\x7e]*\s*$", re.IGNORECASE)

# 전체 쪽 개요: "각 페이지", "매 쪽", "페이지별", "페이지마다". 특정 쪽 번호가 있으면 부분 범위(T-01)다.
# "모든 페이지를 요약해줘"는 쪽별 나열이 아니라 문서 전체 요약(T-05 overview)이므로 넣지 않는다.
_BY_PAGE_RE = re.compile(r"(?:각|매)\s*(?:페이지|쪽)|(?:페이지|쪽)\s*(?:별|마다)|\bper\s+page\b|\beach\s+page\b",
                         re.IGNORECASE)
_PAGE_NUMBER_RE = re.compile(r"\d+\s*(?:-\s*\d+\s*)?(?:쪽|페이지|p\b)|\bp\.?\s*\d+", re.IGNORECASE)
_DOCUMENT_NOUN = re.compile(r"(?:문서|보고서|자료|파일)")
# 문서 전체 설명: "문서에 대해 알려줘", "무슨 문서야", "어떤 문서인지", "문서 설명해 줘".
_OVERVIEW_RE = re.compile(
    rf"{_DOCUMENT_NOUN.pattern}\s*(?:에\s*대해(?:서)?|에\s*관해(?:서)?|를|을)?\s*(?:좀\s*)?(?:알려|설명|소개|정리|요약)"
    r"|(?:무슨|어떤)\s*(?:문서|보고서|자료|내용)(?:인지|야|냐|예요|에요|인가|인데)"
    r"|(?:문서|보고서|자료)\s*(?:가|는|이)?\s*(?:뭐야|뭔지|무엇)"
)


def by_page_request(question: str) -> bool:
    return bool(_BY_PAGE_RE.search(question)) and not _PAGE_NUMBER_RE.search(question)


def document_overview_request(question: str) -> bool:
    return bool(_OVERVIEW_RE.search(question))


def small_talk(question: str) -> bool:
    return bool(_SMALL_TALK_RE.match(question))


def affirmative(question: str) -> bool:
    return bool(_AFFIRMATIVE_RE.match(question))


def negation_parts(question: str) -> tuple[str, str] | None:
    """"A가 아니라 B"이면 (부정한 앞부분, 바로잡는 뒷부분). 없으면 None."""
    match = _NEGATION_RE.search(question)
    if not match or not question[:match.start()].strip() or not question[match.end():].strip():
        return None
    return question[:match.start()], question[match.end():]


def line_count(question: str, *, digits_only: bool = False) -> int | None:
    """"3줄로", "세 문장으로"처럼 요청한 줄 수(1-10). 없거나 범위 밖이면 None."""
    match = _LINE_COUNT_RE.search(question) or _ENGLISH_LINE_COUNT.search(question)
    if not match or (digits_only and not match[1].isdigit()):
        return None
    word = match.group(1)
    count = int(word) if word.isdigit() else _KOREAN_COUNTS[word]
    return count if 1 <= count <= 10 else None


def output_format(question: str) -> dict[str, Any] | None:
    """질문에 직접 나타난 형식 단서만으로 출력 형식을 정한다."""
    return merge_output_format(question, None)


def merge_output_format(question: str, model_output_format: object) -> dict[str, Any] | None:
    """N-10이 정한 형식에서 명시한 항목만 덮어쓰고 나머지는 마지막에 기본값을 채운다."""
    result = clean_output_format(model_output_format) or {}
    form = next((name for name, pattern in _FORM_PATTERNS if pattern.search(question)), None)
    if form:
        result["form"] = form
    if _SHORT_RE.search(question) or _SHORTEN_RE.search(question):
        result["length"] = "short"
    elif _DETAILED_RE.search(question):
        result["length"] = "detailed"
    if count := line_count(question):
        result["max_sentences"] = count
    return clean_output_format(result)


def _format_only(question: str, *, strict: bool = False) -> bool:
    """형식 단서를 빼면 남는 내용어가 거의 없는 짧은 요청인지. 새 질문을 형식 변경으로 오인하지 않는다."""
    text = _ENGLISH_LINE_COUNT.sub(" ", question)
    for _, pattern in _FORM_PATTERNS:
        text = pattern.sub(" ", text)
    text = _SHORT_RE.sub(" ", _DETAILED_RE.sub(" ", _SHORTEN_RE.sub(" ", _LINE_COUNT_RE.sub(" ", text))))
    text = re.sub(r"너무|핵심(?:만|으로)?|요점|내용|중요한\s*것|길어|길다", " ", text)
    text = re.sub(r"(?:다시|좀|더|한\s*번|만|으로|로|해\s*줘|해\s*주세요|줘|주세요|정리|보여|바꿔|써|만들어|알려|부탁|요약)",
                  " ", text)
    if strict:
        return not re.search(r"\w", text)
    return len(re.sub(r"[\s.,!?\x7e]+", "", text)) <= 6


# 반응·정정·형식 요청에 흔히 쓰는 말(이 말로 시작하는 어절은 새 질문의 내용어로 세지 않는다).
_REACTION_STEMS = (
    "무슨", "뭔", "뭐", "말", "소리", "뜻", "이해", "쉬운", "쉽", "다시", "설명", "풀어", "알기", "자세",
    "줄여", "요약", "정리", "그게", "그거", "그건", "그걸", "이게", "이거", "이건", "저거", "문서", "자료", "파일", "답변",
    "내용", "해", "줘", "얘기", "이야기", "아니", "아냐", "맞지", "맞아", "맞죠", "직전", "방금",
    "위에", "앞에", "좀", "더", "다", "제발", "그냥", "있잖아", "초등학생", "어린이", "누구나",
    "모르", "잘", "주실", "주세", "알려", "자꾸", "계속", "이러", "엉뚱", "핵심", "간단", "짧", "길", "표로",
    "목록", "문장", "글머리", "한줄", "보여",
)
_REACTION_WORD = re.compile(r"(?:세요|래요|줘요?|해요|할래|볼래|줄래)$|^(?:\d+|한|두|세|네|다섯)\s*(?:줄|문장|단락)")
_PAGE_OR_FIGURE = re.compile(r"\d+\s*(?:쪽|페이지)|(?<![A-Za-z])p\.?\s*\d+", re.IGNORECASE)
_CORRECTION_LEAD = re.compile(r"^\s*(?:아닌데|아니(?:야|고|요|지)?|그게\s*아니라|ㄴㄴ|노노)\s*[,.!]?\s*")
_ASKS = re.compile(r"[?？]|맞(?:아|지|죠|나|는지|습니까)|뭐(?:야|예요|에요|지|가|를)|무엇|얼마|몇|어떻게|어떤|어디|언제|왜"
                   r"|알려|설명|요약|정리|보여|찾아|비교|확인")
_TOPIC_WORD = re.compile(r"[가-힣A-Za-z0-9%]{2,}")
_DOCUMENT_ID = re.compile(r"^[A-Za-z]{1,3}\d{1,3}(?:[가-힣]{0,3})$")
_QUOTED_TEXT = re.compile(r'''"[^"\n]+"|'[^'\n]+'|“[^”\n]+”|‘[^’\n]+’|「[^」\n]+」|『[^』\n]+』''')


def _failed_understanding(tokens) -> bool:
    """이해 서술어에 걸린 부정만 읽는다. 다른 절이나 명사구의 부정은 제외한다."""
    understanding = False
    for index, token in enumerate(tokens):
        if token.tag == "VV" and (token.form == "모르" or token.form.startswith("헷갈")):
            return True
        if token.tag == "MAG" and token.form in ("안", "못"):
            if understanding or (index + 1 < len(tokens) and tokens[index + 1].form == "이해"):
                return True
        if token.tag == "NNG" and token.form == "이해":
            understanding = True
            continue
        if not understanding:
            continue
        if (token.tag == "VX" and token.form in ("않", "못하")) or (token.tag == "VA" and token.form == "없"):
            return True
        # 연결 어미 중 보조 용언을 잇는 '-지'만 같은 서술어로 본다.
        if token.tag == "EC" and token.form == "지":
            continue
        if token.tag not in ("MAG", "XSV", "VV", "ETM", "NNB", "JKS", "JKC", "JX", "EP"):
            understanding = False
    return False


def _has_reaction_signal(question: str) -> bool:
    """N-10의 반응 판정을 유지할 단서. 문서 자체를 수식하는 지시사는 제외한다."""
    tokens = kiwi.tokenize(question)
    if all(token.tag == "IC" or token.tag in EXCLUDED_TAGS for token in tokens):
        return True
    if _failed_understanding(tokens) or _COMPLAINT_RE.search(question):
        return True
    for index, token in enumerate(tokens):
        if token.form in ("방금", "직전"):
            return True
        if token.tag == "NP" and re.fullmatch(r"[이그저][거것]", token.form):
            return True
        if token.tag == "MM" and token.form in ("이", "그", "저") and index + 1 < len(tokens):
            head = tokens[index + 1]
            if head.tag.startswith("NN") and not _DOCUMENT_NOUN.fullmatch(head.form):
                return True
    return False


def _asks_about_document(question: str) -> bool:
    """문서 지칭 뒤의 명사구·의문 대명사·질문 어미를 확인한다. 물음표는 생략할 수 있다."""
    reference = _DOCUMENT_NOUN.search(question)
    if not reference or _SCOPE_CORRECTION_RE.search(question):
        return False
    tokens = [token for token in kiwi.tokenize(question) if token.start >= reference.end() and token.tag != "SF"]
    nouns = ("NNG", "NNP", "SL", "SH")
    if not any(token.tag in nouns and token.form not in _REACTION_STEMS for token in tokens):
        return False
    last = tokens[-1]
    if last.tag in (*nouns, "JX"):
        return True
    # Kiwi는 긍정·부정 서술어의 활용형에서 의문 어미를 분리한다.
    if last.tag in ("EF", "EC") and re.fullmatch(r"(?:[ᆫ는]가|나|[ᆯ을]까|[ᆸ습]니까)요?", last.form):
        return True
    if any(token.tag == "NP" for token in tokens) and last.tag in ("NP", "EF"):
        return True
    return is_request_not_statement(question) and not _COMPLAINT_RE.search(question)


def has_new_question(question: str) -> bool:
    """정정·반응 말 외에 새로 묻는 내용이 있는지. 예: "아닌데 식약처 의료기기 등급 얘기하는건데 다 C등급 맞지?",
    "청소년 문서에서 %p 감소라는데 그게 무슨 뜻이에요? 쉽게 설명해 주세요." 문서 식별자(H1)는 내용어가 아니다."""
    rest = _CORRECTION_LEAD.sub("", question)
    if _asks_about_document(rest):
        return True
    if not _ASKS.search(rest):
        return False
    words = [word for word in _TOPIC_WORD.findall(rest)
             if not word.startswith(_REACTION_STEMS) and not _DOCUMENT_ID.match(word)
             and not _REACTION_WORD.search(word)]
    if len(words) >= 2:
        return True
    # "H4 말고 H1 등급은?", "H1에서 1쪽 내용은?"처럼 문서·쪽을 짚고 내용어 하나를 물어도 새 질문이다.
    targeted = any(_DOCUMENT_ID.match(word) for word in _TOPIC_WORD.findall(rest)) or _PAGE_OR_FIGURE.search(rest)
    return bool(words or _PAGE_OR_FIGURE.search(rest)) and bool(targeted)


def counted_revision(question: str) -> bool:
    """숫자로 줄 수만 지정한 요청은 N-10을 기다리지 않고 직전 요약에 적용한다."""
    if line_count(question, digits_only=True) is None:
        return False
    if new_inquiry_signal(question) or has_new_question(question):
        return False
    return _format_only(_CORRECTION_LEAD.sub("", question), strict=True)


def classify_followup(question: str, *, has_previous: bool) -> str:
    """모델을 사용할 수 없을 때만 후속 종류를 추정한다."""
    if not has_previous or small_talk(question):
        return "none"
    if _failed_understanding(kiwi.tokenize(question)):
        return "confusion"
    if has_new_question(question) or new_inquiry_signal(question):
        # 문서 정정과 함께 쪽이나 수치를 지정해도 새 질문으로 처리한다.
        return "none"
    if _SCOPE_CORRECTION_RE.search(question):
        return "scope_correction"
    # 새 질문 내용이 없으면(위에서 걸렀다) 길게 말한 혼란·불만도 후속 반응이다.
    if _COMPLAINT_RE.search(question):
        return "complaint"
    if _CONFUSION_RE.search(question):
        return "confusion"
    if len(question.strip()) <= 40 and output_format(question) is not None and _format_only(question):
        return "format_change"
    return "none"


def new_inquiry_signal(question: str) -> bool:
    """줄 수와 문서 식별자의 숫자를 사실값과 구별한다. 내용어 개수만으로는 새 질문으로 보지 않는다."""
    rest = _ENGLISH_LINE_COUNT.sub(" ", _LINE_COUNT_RE.sub(" ", question))
    if _PAGE_NUMBER_RE.search(rest) or _QUOTED_TEXT.search(question) or claim_request(question) is not None:
        return True
    targeted = False
    for word in re.findall(r"\w+|[%％]", rest):
        if _DOCUMENT_ID.fullmatch(word):
            targeted = True
        elif re.search(r"[\d%％]", word):
            return True
    return (targeted or yes_no_question(rest)) and has_new_question(rest)


# N-10이 문서 내용 조회·검토·비교·검증으로 보낸 질문은 그 자체로 새 사실 질문이다.
_FACT_ROUTES = ("T-01", "T-02", "T-03", "T-04")


def accept_model_followup(model_kind: object, question: str, *, has_previous: bool,
                          model_output_format: object = None, model_route: object = None,
                          effective_route: str | None = None) -> str:
    """N-10이 선택한 후속 요청에서 새 사실 질문을 걸러낸다."""
    if not has_previous or model_kind not in FOLLOWUP_KINDS or model_kind == "none":
        return "none"
    if small_talk(question) or len(question.strip()) > 120:
        return "none"
    if model_route in _FACT_ROUTES:
        return "none"
    if model_kind in ("confusion", "complaint"):
        if model_route == "T-05":
            return "none"
        # 대화 경로는 문서 언급만으로도 T-01로 보정된다. 반응 단서가 있으면 새 질문보다 우선한다.
        document_fallback = effective_route == "T-01" and model_route in ("general_chat", "unsupported_request")
        if (effective_route not in _FACT_ROUTES or document_fallback) and _has_reaction_signal(question):
            return str(model_kind)
        if yes_no_question(question):
            return "none"
    if new_inquiry_signal(question) or effective_route in _FACT_ROUTES:
        return "none"
    if model_kind in ("scope_correction", "confusion", "complaint") and has_new_question(question):
        return "none"
    if model_kind == "format_change" and clean_output_format(model_output_format) is None:
        if output_format(question) is None:
            return "none"
        # 형식만 코드로 추론할 때는 그 표현을 빼도 독립된 질문이 남는지 확인한다.
        for _, pattern in _FORM_PATTERNS:
            if pattern.search(question) and has_new_question(pattern.sub(" ", question)):
                return "none"
    return str(model_kind)


def clean_output_format(value: object) -> dict[str, Any] | None:
    """N-10 출력의 output_format을 허용 값만 남겨 정리한다."""
    if not isinstance(value, dict):
        return None
    form, length = value.get("form"), value.get("length")
    form = form if form in FORMS else None
    length = length if length in LENGTHS else None
    count = value.get("max_sentences")
    count = count if isinstance(count, int) and not isinstance(count, bool) and 1 <= count <= 10 else None
    if form is None and length is None and count is None:
        return None
    result: dict[str, Any] = {"form": form or "sentences", "length": length or ("short" if count else "normal")}
    if count:
        result["max_sentences"] = count
    return result
