"""N-03이 지지한 주장을 확정하기 전에 코드로 확인하는 조건. 판정을 올리지 않고 보류만 한다."""
from __future__ import annotations

import re

from rag.contracts import TABLE_FIGURE_LAYER, EvidenceItem
from rag.nodes._table_evidence import table_year_rows, two_digit_century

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


def _is_table_figure_item(item) -> bool:
    return any(ref.get("layer") == TABLE_FIGURE_LAYER for ref in item.source_refs if isinstance(ref, dict))


def _years_in(items):
    prose, headers = [], []
    for item in items:
        if item.search_only:
            continue
        if not _is_table_figure_item(item):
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
    return years | {century * 100 + y for y in short}


# ---- table-figure 표 금액 확인 -------------------------------------------------------------
# 자유 문장을 해석하지 않는다. 주장 속 숫자를 모두 꺼내 한 칸의 값·머리 연도로 남김없이 설명되는지만 본다.
_NUMBER_TOKEN = re.compile(r"([-−△▲▼+]?)\s*(\d[\d,]*(?:\.\d+)?)")
_SHORT_YEAR = re.compile(r"[’'‘](\d{2})(?!\d)")
_UNIT = re.compile(r"^\s*((?:조|억|백만|천만|천|만)?)\s*원")
_PARTICLE_END = re.compile(r"(?:은|는|이|가|의|을|를|과|와|도|만|에|에서|으로|로|이다|이며|이고|예요|이에요|입니다|였|이었)")
_FILLER = re.compile(r"^(?:\s|[:=]|은|는|이|가|의|에|에서|도|총|모두)*$")
_NEGATIVE = "-−△▼"


def _signed(sign: str, digits: str) -> str | None:
    compact = digits.replace(",", "")
    if not re.fullmatch(r"\d+(?:\.\d+)?", compact):
        return None
    return ("-" if sign and sign in _NEGATIVE else "") + compact


def _cell_value(text: str):
    """칸 원문에서 (부호 있는 값, 단위). 숫자 하나와 선택적 원 단위만 있는 칸이어야 한다."""
    match = re.fullmatch(r"\s*([-−△▲▼+]?)\s*(\d[\d,]*(?:\.\d+)?)\s*((?:조|억|백만|천만|천|만)?\s*원)?\s*", text)
    if not match:
        return None, None
    unit = "".join((match[3] or "").split()) or None
    return _signed(match[1], match[2]), unit


def _table_unit(text: str | None) -> str | None:
    found = re.search(r"((?:조|억|백만|천만|천|만)?)\s*원", text or "")
    return (found[1] + "원") if found else None


def _table_cells(items):
    """N-02가 고정한 table-figure 칸: (값, 단위, 행 머리들, 열 머리들)."""
    for item in items:
        if item.search_only or item.review_required or not _is_table_figure_item(item):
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


def _whole(number: str) -> str:
    return number.lstrip("-").split(".")[0]


def _row_at(row: str, fact: str):
    """행 이름이 양쪽 낱말 경계로 있는 위치. 오른쪽은 조사만 허용한다('운영비지원금'은 아니다)."""
    letters = [re.escape(ch) for ch in row if not ch.isspace()]
    if not letters:
        return None
    for match in re.finditer(r"(?<![가-힣A-Za-z0-9])" + r"\s*".join(letters), fact):
        rest = fact[match.end():]
        if not rest or not re.match(r"[가-힣A-Za-z0-9]", rest) or _PARTICLE_END.match(rest):
            return match
    return None


def _cell_supports(cell, fact: str, tokens) -> bool:
    value, unit, rows, columns = cell
    headers = [*rows, *columns]
    four = {int(y) for y in _FOUR_DIGIT.findall(" / ".join(headers))}
    four.update(int(h) for h in headers if _BARE_YEAR.fullmatch(h))
    short = {y for h in headers for y in _SHORT_YEAR.findall(h)}
    amount_tokens, year_count = [], 0
    for match, signed in tokens:
        digits = match[2].replace(",", "")
        if not match[1] and "." not in digits and len(digits) == 4 and int(digits) in four:
            year_count += 1
        elif not match[1] and "." not in digits and len(digits) == 4 and digits[:2] in {"19", "20"}:
            return False  # 이 칸의 머리에 없는 연도(범위의 시작 연도 포함)
        else:
            amount_tokens.append((match, signed))
    claimed_short = _SHORT_YEAR.findall(fact)
    if any(y not in short for y in claimed_short):
        return False  # 2자리 연도는 칸 머리에 같은 표기로 있어야 한다(세기를 추론하지 않는다).
    year_count += len(claimed_short)
    if (four or short) and not year_count:
        return False
    if len(amount_tokens) != 1 or amount_tokens[0][1] != value:
        return False
    match = amount_tokens[0][0]
    claim_unit = _UNIT.match(fact[match.end():])
    claim_unit = (claim_unit[1] + "원") if claim_unit else None
    if (claim_unit or unit) and claim_unit != unit:
        return False
    if not rows:
        return True
    label = next((found for row in rows if (found := _row_at(row, fact)) and found.end() <= match.start()), None)
    if label is None:
        return False
    # 행 이름과 금액 사이에는 조사·연도·이 칸의 머리만 올 수 있다(다른 항목의 금액을 빌리지 않는다).
    between = fact[label.end():match.start()]
    for header in sorted(headers, key=len, reverse=True):
        between = between.replace(header, " ")
    between = _FOUR_DIGIT.sub(" ", _SHORT_YEAR.sub(" ", between))
    between = re.sub(r"(?:19|20)\d{2}|년(?:도)?", " ", between)
    return bool(_FILLER.match(between))


def _table_amount_binding(fact: str, items: list[EvidenceItem]) -> str | None:
    """table-figure 표 칸의 숫자를 쓴 주장은 한 칸의 값·단위·연도·행 이름으로 남김없이 확인되어야 한다."""
    cells = list(_table_cells(items))
    unpositioned = {_whole(m[2].replace(",", "")) for item in items
                    if _is_table_figure_item(item) and not item.search_only
                    and not (item.table_context or {}).get("exact_cell_positions")
                    for m in _NUMBER_TOKEN.finditer(item.context_text)}
    if not cells and not unpositioned:
        return None
    tokens = [(match, _signed(match[1], match[2])) for match in _NUMBER_TOKEN.finditer(fact)
              if not _SHORT_YEAR.match(fact, max(match.start() - 1, 0))]
    wholes = {_whole(signed) for _, signed in tokens if signed is not None}
    cell_wholes = {_whole(cell[0]) for cell in cells}
    years = {int(y) for y in _FOUR_DIGIT.findall(fact)}
    touched = {w for w in wholes if w in cell_wholes and not (len(w) == 4 and int(w) in years)}
    if any(w in unpositioned and not (len(w) == 4 and int(w) in years) for w in wholes):
        return "칸 위치를 확인할 수 없는 표에서 온 숫자라 연도·항목을 확정할 수 없다."
    if not touched:
        return None
    if not any(_cell_supports(cell, fact, tokens) for cell in cells if _whole(cell[0]) in touched):
        return "표 칸 하나의 값·단위·연도·항목으로 주장 속 숫자를 모두 확인할 수 없다."
    return None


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
    if reason := _table_amount_binding(fact, items):
        return reason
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


def conflicting_claims(claims: list[tuple[str, str]]) -> set[str]:
    """같은 항목·연도·단위에 다른 금액을 주장하는 claim_id."""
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
