"""N-03이 지지한 주장을 확정하기 전에 코드로 확인하는 조건. 판정을 올리지 않고 보류만 한다."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re

from rag.contracts import EvidenceItem, is_table_figure_layer
from rag.nodes._table_evidence import table_year_rows, two_digit_century
from rag.web.document_scope import match_document_names

_FOUR_DIGIT = re.compile(r"(?<![\d,.])((?:19|20)\d{2})\s*년")
_TWO_DIGIT = re.compile(r"[’'‘](\d{2})(?=\s*(?:년|예산|실적))")
_BARE_YEAR = re.compile(r"(?:19|20)\d{2}")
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


def _pair(bounds) -> bool:
    return (isinstance(bounds, (list, tuple)) and len(bounds) == 2
            and all(type(x) is int for x in bounds) and 0 <= bounds[0] < bounds[1])


def _anchored_headers(item, positions):
    # N-02 maps each rendered header to one exact slice of its stored block.
    mapped_ranges = {(span.context_start, span.context_end) for span in item.context_spans}
    for fact in positions:
        for bounds in (*fact.get("row_headers", []), *fact.get("column_headers", [])):
            # 형식이 어긋난 위치는 근거로 쓰지 않는다(예외로 N-03을 멈추지 않는다).
            if _pair(bounds) and tuple(bounds) in mapped_ranges:
                start, end = bounds
                yield item.context_text[start:end].strip()


def is_table_figure_item(item: EvidenceItem) -> bool:
    return any(is_table_figure_layer(ref) for ref in item.source_refs)


def _years_in(items):
    prose, headers = [], []
    for item in items:
        if item.search_only:
            continue
        if not is_table_figure_item(item):
            # 기존 NW 근거는 331bb9e와 같이 렌더링된 문맥 전체에서 연도를 찾는다.
            prose.append(item.context_text)
            continue
        positions = (item.table_context or {}).get("exact_cell_positions")
        # 칸 위치를 잃은 table-figure 표 창은 값 칸과 머리 칸을 구분할 수 없으므로 연도 근거로 쓰지 않는다.
        if positions and not item.review_required:
            headers.extend(_anchored_headers(item, positions))
    # Keep legacy prose matching and stop a year token from spanning header cells.
    text = " / ".join(["\n".join(prose), *headers])
    years = {int(y) for y in _FOUR_DIGIT.findall(text)}
    years.update(int(header) for header in headers if _BARE_YEAR.fullmatch(header))
    century = 19 if headers and {year // 100 for year in years} == {19} else two_digit_century(text)
    short = {int(y) for y in _TWO_DIGIT.findall(text)}
    short.update(int(y) for header in headers for y in _SHORT_YEAR.findall(header))
    return years | {century * 100 + y for y in short}


# ---- table-figure 표 금액 확인 -------------------------------------------------------------
# 주장 속 금액마다 원문 칸의 값·단위·행·연도를 확인한다.
_NUMBER_TOKEN = re.compile(r"(?:([-−△▲▼+])\s*)?(\d+(?:,\d{3}(?!\d))*(?:\.\d+)?)")
_SHORT_YEAR = re.compile(r"[’'‘](\d{2})(?!\d)")
_FACT_NUMBER = re.compile(rf"{_SHORT_YEAR.pattern}|{_NUMBER_TOKEN.pattern}")
_CURRENCY_UNIT = r"(?:조|억|백만|천만|천|만)?\s*원"
_PARTICLE_END = re.compile(
    r"(?:은|는|이|가|의|을|를|과|와|도|만|에|에서|으로|로|이다|이며|이고|예요|이에요|입니다|였|이었)(?![가-힣A-Za-z])"
)
_VALUE_END = re.compile(
    rf"{_PARTICLE_END.pattern}|(?:이었다|였습니다|으로는|로는|만큼|정도|가량|"
    r"(?:집계|기록)(?:됐|되|했|한)[가-힣]*|(?:달했|나타났)[가-힣]*)(?![가-힣A-Za-z])"
)
_OTHER_UNIT = (r"(?:명|인|개|건|곳|회|대|부|장|권|세|살|월|일|주|개월|시간|분|초|점|배|톤|킬로그램|리터|미터|"
               r"퍼센트|%p?|℃|㎡|㎥|mm|cm|km|kg|mg|mL|g|m|L)")
_UNIT = re.compile(rf"\s*(?:{_CURRENCY_UNIT}|{_OTHER_UNIT})"
                   rf"(?=$|[^가-힣A-Za-z0-9]|{_VALUE_END.pattern}|당|per(?![A-Za-z]))")
_ATTACHED_UNIT = re.compile(r"[가-힣A-Za-z%℃㎡㎥]+")
_RATE_DENOMINATOR = rf"\s*(?:(?:\d+\s*)?[가-힣A-Za-z%℃㎡㎥]+?(?=$|[^가-힣A-Za-z]|{_PARTICLE_END.pattern}))?"
_RATE_SUFFIX = re.compile(rf"(?:\s*/|\s*per(?![A-Za-z])){_RATE_DENOMINATOR}|\s*당", re.IGNORECASE)
# 본문 근거는 한 문장 안에서만 금액·항목·연도를 묶는다(소수점은 문장 끝이 아니다).
_BODY_SENTENCE = re.compile(r"(?<!\d)[.!?。](?!\d)|\n")
_BODY_YEAR = re.compile(rf"(?<![\d,.])((?:19|20)\d{{2}})\s*년|{_SHORT_YEAR.pattern}")
_SEPARATOR = r"[,/]|(?:및|와|과|그리고)(?![가-힣A-Za-z])"
_LIST_SEPARATOR = re.compile(rf"\s*(?:{_SEPARATOR})")
_FILLER = re.compile(rf"(?:[\s:=]|{_SEPARATOR}|은|는|이|가|의|에|에서|도|총|모두|이고|이며)*")
_YEAR_TEXT = re.compile(rf"(?:{_SHORT_YEAR.pattern}|(?<!\d)(?:19|20)\d{{2}}(?!\d))(?:\s*년(?:도)?)?")
_YEAR_SUFFIX = re.compile(r"\s*년(?:도)?")
_TRAILING_YEAR = re.compile(rf"\s*[(,]?\s*{_YEAR_TEXT.pattern}")
_RESPECTIVELY = re.compile(r"(?<![가-힣A-Za-z])각각(?![가-힣A-Za-z])")
_NEGATIVE = "-−△▼"
_UNPOSITIONED_REASON = "칸 위치를 확인할 수 없는 표에서 온 숫자라 주장의 연도·항목을 확정할 수 없다."
_TABLE_BINDING_REASON = "표 칸 하나에 금액의 값·단위·연도·항목을 함께 연결할 수 없다."


def is_table_check_reason(reason: str) -> bool:
    return reason in (_UNPOSITIONED_REASON, _TABLE_BINDING_REASON)


def _signed(sign: str | None, digits: str) -> str:
    whole, _, decimal = digits.replace(",", "").partition(".")
    whole = whole.lstrip("0") or "0"
    decimal = decimal.rstrip("0")
    prefix = "-" if sign and sign in _NEGATIVE and (whole != "0" or decimal) else ""
    return prefix + (f"{whole}.{decimal}" if decimal else whole)


def _unit_at(text: str) -> tuple[str | None, int]:
    unit = _UNIT.match(text)
    if unit is None and not _VALUE_END.match(text):
        unit = _ATTACHED_UNIT.match(text)
    if unit is None:
        return None, 0
    rate = _RATE_SUFFIX.match(text, unit.end())
    end = rate.end() if rate else unit.end()
    return "".join(text[:end].split()), end


def _cell_value(text: str):
    """칸 원문에서 (부호 있는 값, 단위). 숫자 하나와 선택적 원 단위만 있는 칸이어야 한다."""
    text = text.strip()
    match = _NUMBER_TOKEN.match(text)
    if not match:
        return None, None
    rest = text[match.end():]
    unit, end = _unit_at(rest) if re.match(rf"\s*{_CURRENCY_UNIT}", rest) else (None, 0)
    if rest[end:].strip():
        return None, None
    return _signed(match[1], match[2]), unit


def _table_unit(text: str | None) -> str | None:
    text = text or ""
    found = re.search(_CURRENCY_UNIT, text)
    return _unit_at(text[found.start():])[0] if found else None


def _table_cells(items):
    """N-02가 고정한 table-figure 칸: (값, 단위, 행 머리들, 열 머리들)."""
    for item in items:
        if item.search_only or item.review_required or not is_table_figure_item(item):
            continue
        positions = (item.table_context or {}).get("exact_cell_positions")
        if not positions:
            continue
        mapped = {(span.context_start, span.context_end) for span in item.context_spans}

        def text(bounds):
            if not _pair(bounds) or tuple(bounds) not in mapped:
                return None
            return item.context_text[bounds[0]:bounds[1]].strip() or None

        for position in positions:
            value, unit = _cell_value(text(position.get("value")) or "")
            if value is None:
                continue
            rows = [t for bounds in position.get("row_headers", []) if (t := text(bounds))]
            columns = [t for bounds in position.get("column_headers", []) if (t := text(bounds))]
            yield value, unit or _table_unit(text(position.get("unit"))), rows, columns


def _unparsed_cell_numbers(items) -> set[str]:
    """N-02가 고정한 값 칸 중 금액으로 읽지 못한 칸(예: 백분율)의 숫자 정수부."""
    numbers = set()
    for item in items:
        if item.search_only or item.review_required or not is_table_figure_item(item):
            continue
        mapped = {(span.context_start, span.context_end) for span in item.context_spans}
        for position in (item.table_context or {}).get("exact_cell_positions") or []:
            bounds = position.get("value")
            if not _pair(bounds) or tuple(bounds) not in mapped:
                continue
            text = item.context_text[bounds[0]:bounds[1]]
            if _cell_value(text)[0] is None:
                numbers.update(_whole(_signed(*m.groups())) for m in _NUMBER_TOKEN.finditer(text))
    return numbers


def _whole(number: str) -> str:
    return number.lstrip("-").split(".")[0]


def _row_matches(row: str, fact: str):
    """낱말 경계에 있는 행 이름의 위치를 찾는다. 오른쪽에는 조사를 허용한다."""
    letters = [re.escape(ch) for ch in row if not ch.isspace()]
    if not letters:
        return
    for match in re.finditer(r"(?<![가-힣A-Za-z0-9])" + r"\s*".join(letters), fact):
        rest = fact[match.end():]
        if not re.match(r"[가-힣A-Za-z0-9]", rest) or _PARTICLE_END.match(rest):
            yield match


def _row_labels(rows: set[str], text: str) -> list[tuple[re.Match, str]]:
    matches = [(match, row) for row in rows for match in _row_matches(row, text)]
    matches.sort(key=lambda pair: (pair[0].start(), -pair[0].end(), pair[1]))
    labels = []
    for match, row in matches:
        # The last retained match ends farthest to the right, so it covers any nested label.
        if not labels or match.end() > labels[-1][0].end():
            labels.append((match, row))
    return labels


@dataclass
class _Amount:
    value: str
    unit: str | None
    segment: str
    years: list[str]


def _amounts(fact: str, header_years: set[str]):
    amounts = []
    start = 0
    years = []
    for match in _FACT_NUMBER.finditer(fact):
        if match.start() < start:
            continue
        short_year, sign, digits = match.groups()
        if short_year:
            years.append("'" + short_year)
            continue
        rest = fact[match.end():]
        unit, unit_length = _unit_at(rest)
        if not sign and _BARE_YEAR.fullmatch(digits):
            is_header_year = digits in header_years and unit is None and not _VALUE_END.match(rest.lstrip())
            if _YEAR_SUFFIX.match(rest) or is_header_year:
                years.append(digits)
                continue
        amounts.append(_Amount(_signed(sign, digits), unit, fact[start:match.start()], years))
        start = match.end() + unit_length
        years = []
    return amounts, years, fact[start:]


def _only_cell_context(text: str, headers: list[str]) -> bool:
    for header in sorted(headers, key=len, reverse=True):
        while match := next(_row_matches(header, text), None):
            text = text[:match.start()] + " " + text[match.end():]
    return bool(_FILLER.fullmatch(_YEAR_TEXT.sub(" ", text)))


def _header_years(headers: list[str]) -> set[str]:
    years = {y for header in headers for y in _FOUR_DIGIT.findall(header)}
    years.update(header for header in headers if _BARE_YEAR.fullmatch(header))
    years.update("'" + y for header in headers for y in _SHORT_YEAR.findall(header))
    return years


def _cell_supports(cell, amount: _Amount, year: str | None, row: str | None, label: re.Match | None) -> bool:
    value, unit, rows, columns = cell
    if amount.value != value or amount.unit != unit or (rows and row not in rows):
        return False

    headers = [*rows, *columns]
    header_years = _header_years(headers)
    if (header_years and year not in header_years) or any(y not in header_years for y in amount.years):
        return False
    if year is not None and not header_years:
        return False  # 연도 머리가 없는 칸(예: 증감)에 앞 금액의 연도를 붙이지 않는다.

    if label is not None:
        return _only_cell_context(amount.segment[label.end():], headers)
    # 알 수 없는 행 이름이나 설명이 이어지면 앞 금액의 행 이름을 물려받지 않는다.
    return not rows or _only_cell_context(amount.segment, headers)


def table_amount_withhold_reason(claim_text: str, items: list[EvidenceItem]) -> str | None:
    """각 금액을 위치가 있는 표 칸이나 인용한 본문 숫자에 연결한다."""
    cells = list(_table_cells(items))
    # 잘린 소수는 같은 정수부를 가진 숫자의 출처일 수도 있다.
    unpositioned = {_whole(_signed(*m.groups())) for item in items
                    if is_table_figure_item(item) and not item.search_only
                    and not (item.table_context or {}).get("exact_cell_positions")
                    for m in _NUMBER_TOKEN.finditer(item.context_text)}
    # 값 칸이지만 금액 형식으로 읽지 못한 칸(예: 4,532%)의 숫자도 확인할 수 없는 숫자로 둔다.
    unpositioned |= _unparsed_cell_numbers(items)
    if not cells and not unpositioned:
        return None

    rows = {row for _, _, row_headers, _ in cells for row in row_headers}
    headers = sorted(rows | {col for _, _, _, columns in cells for col in columns})
    header_years = _header_years(headers)
    amounts, trailing_years, trailing_text = _amounts(asserted_fact(claim_text), header_years)
    if not amounts:
        return None

    body_evidence = []
    for item in items:
        if item.search_only or is_table_figure_item(item):
            continue
        for sentence in _BODY_SENTENCE.split(item.context_text):
            body_tokens, _, _ = _amounts(sentence, set())
            body_amounts = {(token.value, token.unit) for token in body_tokens}
            body_rows = {name for _, name in _row_labels(rows, sentence)}
            body_years = {four or "'" + two for four, two in _BODY_YEAR.findall(sentence)}
            body_evidence.append((body_amounts, body_rows, body_years))

    if (len(amounts) > 1 and len(amounts[0].years) == len(amounts)
            and not any(amount.years for amount in amounts[1:]) and _RESPECTIVELY.search(amounts[0].segment)):
        for amount, year in zip(amounts, amounts[0].years):
            amount.years = [year]
        amounts[0].segment = _RESPECTIVELY.sub(" ", amounts[0].segment)

    for amount, following in zip(reversed(amounts[:-1]), reversed(amounts[1:])):
        if amount.unit is None and following.unit is not None:
            separator = _LIST_SEPARATOR.match(following.segment)
            if separator and _only_cell_context(following.segment[separator.end():], headers):
                amount.unit = following.unit

    labels_by_amount = []
    for amount in amounts:
        labels = _row_labels(rows, amount.segment)
        labels_by_amount.append(labels[-1] if labels else (None, None))

    row = year = None
    # 여러 행의 값을 나열할 때 인용한 칸의 연도가 하나뿐이면 그 연도를 함께 쓴 것으로 본다.
    explicit_rows = {name for _, name in labels_by_amount}
    if (None not in explicit_rows and len(explicit_rows) > 1 and len(header_years) == 1
            and not trailing_years and not any(amount.years for amount in amounts)):
        year, = header_years

    for amount, (label, explicit_row) in zip(amounts, labels_by_amount):
        if amount.years:
            year = amount.years[-1]
        if explicit_row is not None:
            row = explicit_row
        elif row is not None and not _only_cell_context(amount.segment, headers):
            # An intervening subject or description ends the previous row's list.
            row = None

        if amount is amounts[-1]:
            if year is None and trailing_years and _TRAILING_YEAR.match(trailing_text):
                year = trailing_years[-1]
            amount.years.extend(trailing_years)
        matching = [cell for cell in cells if cell[0] == amount.value]
        if any(_cell_supports(cell, amount, year, row, label) for cell in matching):
            continue
        if any(cell[1] == amount.unit for cell in matching):
            # 값·단위가 같은 칸이 있으면 그 칸의 연도·항목이 우선한다. 본문으로 다른 연도를 덮지 않는다.
            return _TABLE_BINDING_REASON
        # 본문은 한 문장 안에 같은 값·단위와 항목이 있어야 하고, 그 문장이 연도를 적었다면 같은 연도여야 한다.
        if any((amount.value, amount.unit) in body_amounts and (row is None or row in body_rows)
               and (year is None or not body_years or year in body_years)
               for body_amounts, body_rows, body_years in body_evidence):
            continue
        if matching:
            return _TABLE_BINDING_REASON
        if _whole(amount.value) in unpositioned:
            return _UNPOSITIONED_REASON
        return _TABLE_BINDING_REASON
    return None


# ---- 단위·증감 방향 확인 -------------------------------------------------------------------
# 같은 숫자가 원문에 다른 단위나 반대 방향으로만 있으면 보류한다. 확실한 어긋남만 본다.
_WON_SCALE = {"원": 1, "천원": 10**3, "만원": 10**4, "백만원": 10**6, "천만원": 10**7, "억원": 10**8, "조원": 10**12}
_WON = r"(?:조|억|천만|백만|만|천)?[ \t]*원"
_PLAIN = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_WON_AMOUNT = re.compile(rf"(?<![\d,.])({_PLAIN})[ \t]*({_WON})")
# `1억 2,000만원`처럼 단위를 이어 쓴 금액의 뒷부분은 따로 떼어 볼 수 없다.
_COMPOUND_HEAD = re.compile(r"\d[ \t]*(?:조|억|만)[ \t]*$")
_DECLARED_UNIT = re.compile(rf"\([ \t]*(?:단위[ \t]*[:：]?[ \t]*)?({_WON})[ \t]*\)|단위[ \t]*[:：][ \t]*({_WON})")
_BARE_NUMBER = re.compile(rf"(?<![\d,.])({_PLAIN})(?![\d,.]*\d)(?![ \t]*[가-힣A-Za-z%℃㎡㎥])")
_CLAIM_CHANGE = re.compile(
    rf"(?<![\d,.])({_PLAIN})[ \t]*[가-힣%]{{0,3}}?[ \t]*(?:(?:이|가|만큼|정도)[ \t]*)?"
    r"(?:(늘|증가|증액|상승)|(줄|감소|감액|하락))(?!지|리지|[가-힣]{0,3}지[ \t]*(?:않|못))")
_MINUS_BEFORE = re.compile(r"(?:[△▽▼−]|(?<![\d~])-)[ \t]*$")
_PLUS_BEFORE = re.compile(r"\+[ \t]*$")
_MINUS_AFTER = re.compile(r"[ \t]*[가-힣%]{0,3}?[ \t]*(?:감(?:소|액)?(?![가-힣])|감소|감액|줄)")
_PLUS_AFTER = re.compile(r"[ \t]*[가-힣%]{0,3}?[ \t]*(?:증(?:가|액)?(?![가-힣])|증가|증액|늘)")
_ROW_LABEL = re.compile(r"[가-힣A-Za-z][가-힣A-Za-z ·]*")
_LABEL_LINES = 4  # 표 한 행(항목·전년·금년·증감)이 줄마다 나뉜 경우까지 거슬러 올라간다.


def _plain(number: str) -> Fraction:
    return Fraction(number.replace(",", ""))


def _won(number: str, unit: str) -> Fraction:
    return _plain(number) * _WON_SCALE["".join(unit.split())]


def _unit_withhold_reason(fact: str, texts: list[str]) -> str | None:
    claimed = [(_plain(m[1]), _won(*m.groups())) for m in _WON_AMOUNT.finditer(fact)
               if not _COMPOUND_HEAD.search(fact[:m.start()])]
    if not claimed:
        return None
    printed = set()  # (숫자, 원 단위로 바꾼 값)
    for text in texts:
        printed.update((_plain(m[1]), _won(*m.groups())) for m in _WON_AMOUNT.finditer(text))
        units = [(m.end(), m[1] or m[2]) for m in _DECLARED_UNIT.finditer(text)]
        for m in _BARE_NUMBER.finditer(text):
            if unit := next((unit for end, unit in reversed(units) if end <= m.start()), None):
                printed.add((_plain(m[1]), _won(m[1], unit)))
    values = {value for _, value in printed}
    for number, value in claimed:
        if value not in values and any(number == other for other, _ in printed):
            return "주장의 금액 단위가 원문과 다르다."
    return None


def _row_label(text: str, position: int) -> str:
    lines = text[:position].split("\n")[-_LABEL_LINES:]
    for line in reversed(lines):
        if match := _ROW_LABEL.search(line):
            return "".join(match[0].split())
    return ""


def _direction_withhold_reason(fact: str, texts: list[str]) -> str | None:
    subject = "".join(fact.split())
    for change in _CLAIM_CHANGE.finditer(fact):
        rising, seen = bool(change[2]), set()
        for text in texts:
            for m in re.finditer(rf"(?<![\d,.])({_PLAIN})(?![\d,.]*\d)", text):
                label = _row_label(text, m.start())
                if _plain(m[1]) != _plain(change[1]) or len(label) < 2 or label not in subject:
                    continue
                line_start = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
                if _MINUS_BEFORE.search(line_start) or _MINUS_AFTER.match(text, m.end()):
                    seen.add("down")
                elif _PLUS_BEFORE.search(line_start) or _PLUS_AFTER.match(text, m.end()):
                    seen.add("up")
                else:
                    seen.add("unknown")
        if seen == {"down" if rising else "up"}:
            return "주장의 증감 방향이 원문과 다르다."
    return None


_PAGE_REFERENCE = re.compile(
    r"(?<![a-z0-9])(?P<pdf>PDF\s*)?(?P<prefix>p\.?\s*)?"
    r"(?P<start>[1-9][0-9]{0,3})(?:\s*-\s*(?P<end>[1-9][0-9]{0,3}))?"
    r"(?(prefix)(?![a-z0-9%년])(?:\s*(?:쪽|페이지))?|\s*(?:쪽|페이지))",
    re.IGNORECASE,
)
_PAGE_COUNT = re.compile(r"\s*(?:짜리|(?:의\s*)?분량)")


def _original_pages(item: EvidenceItem) -> set[int]:
    """이웃 문맥의 expanded_source_refs는 인용한 쪽이 아니다."""
    pages = set()
    for ref in item.source_refs:
        locator = ref.get("source_locator")
        if not isinstance(locator, dict):
            locator = {}
        page = locator.get("pdf_page")
        if type(page) is int and page > 0:
            pages.add(page)
        multiple = locator.get("pdf_pages", ref.get("pdf_pages"))
        if isinstance(multiple, (list, tuple)):
            pages.update(number for number in multiple if type(number) is int and number > 0)
    return pages


def evidence_location(item: EvidenceItem, document_names: dict[str, list[str]] | None) -> dict:
    names = (document_names or {}).get(item.document_id)
    location = {"pdf_pages": sorted(_original_pages(item))}
    if names:
        location["title"] = names[0][:40]
    return location


def scope_page_withhold_reason(
    claim_text: str, items: list[EvidenceItem], *,
    document_names: dict[str, list[str]] | None = None,
    page_labels: dict[tuple[str, int], str] | None = None,
) -> tuple[str, str] | None:
    """문서와 쪽을 원래 인용 위치에 대조한다. 인쇄 쪽 번호를 추측해 확정하지 않는다."""
    cited = {item.document_id for item in items}
    named = set()
    if document_names:
        for spelling, owners in match_document_names(claim_text, document_names):
            if owners.isdisjoint(cited):
                return "scope_mismatch", f"인용한 근거에 {spelling} 문서가 없습니다."
            named.update(owners)

    references = [match for match in _PAGE_REFERENCE.finditer(claim_text)
                  if not _PAGE_COUNT.match(claim_text, match.end())]
    if not references:
        return None
    locations = {
        (item.document_id, page)
        for item in items if not named or item.document_id in named
        for page in _original_pages(item)
    }
    labels = page_labels or {}
    ambiguous = None
    for match in references:
        start = int(match["start"])
        end = int(match["end"] or start)
        if any(start <= page <= end for _, page in locations):
            continue
        if not match["pdf"]:
            if any(labels.get(location) == str(start) for location in locations):
                continue
            # 같은 문서에서 해당 라벨이 이미 다른 쪽에 있으면 표지 오프셋으로 보지 않는다.
            labeled_docs = {doc for (doc, _), label in labels.items() if label == str(start)}
            if any(1 <= page - start <= 12 and doc not in labeled_docs and not labels.get((doc, page))
                   for doc, page in locations):
                ambiguous = "page_ambiguous", f"{match[0]}의 인쇄 쪽과 PDF 쪽의 대응을 확인할 수 없습니다."
                continue
        return "page_mismatch", f"주장에 적힌 {match[0]}에서 인용한 원문을 확인할 수 없습니다."
    return ambiguous


def withhold_reason(claim_text: str, items: list[EvidenceItem], *,
                    allow_whole_document: bool = False) -> str | None:
    """지지 판정을 유지할 수 없는 이유. 문제가 없으면 None."""
    fact = asserted_fact(claim_text)
    if is_request_not_statement(fact):
        return "질문이나 요청 문장을 주장으로 옮긴 것이라 사실로 확정할 수 없다."
    if not allow_whole_document and _WHOLE_DOCUMENT.search(fact):
        return "검색한 일부 근거로 문서 전체에 대한 주장을 확정할 수 없다."
    if reason := table_amount_withhold_reason(fact, items):
        return reason
    texts = [item.context_text for item in items]
    if reason := _unit_withhold_reason(fact, texts) or _direction_withhold_reason(fact, texts):
        return reason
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


def differing_value_claims(claims: list[tuple[str, str]]) -> set[str]:
    """같은 항목·연도·단위에 서로 다른 금액을 말하는 claim_id.

    이 검사는 원문 대조(N-03)를 통과한 문장에만 쓴다. 예전에는 이런 문장을 모두 숨겼지만, 목표 대 실적,
    본예산 대 추경, 연결 대 별도처럼 기준이 다른 값은 어느 문서에서나 함께 나온다(이슈 #59). 그래서 숨기지
    않고, 호출한 쪽이 두 값을 각 출처와 함께 보여 주며 기준을 확인하라고 안내한다.
    """
    seen = {}
    for claim_id, text in claims:
        subject = re.sub(r"^(?:(?:19|20)\d{2}|[’'‘]\d{2})\s*년(?:도)?\s*", "", text.strip())
        subject = re.split(r"(?:은|는|이|가|의)\s", subject, maxsplit=1)[0]
        subject = "".join(subject.split()).removesuffix("총액")
        if "아니라" in text:
            continue
        for year, amount, unit in _PERIOD_AMOUNT.findall(text):
            key = (subject, year[-2:], unit)
            seen.setdefault(key, {}).setdefault(int(amount.replace(",", "")), set()).add(claim_id)
    return {claim_id for values in seen.values() if len(values) > 1
            for ids in values.values() for claim_id in ids}


def asks_for_whole_document(question: str) -> bool:
    return bool(_WHOLE_REQUEST.search(question) and _SUMMARY_REQUEST.search(question))
