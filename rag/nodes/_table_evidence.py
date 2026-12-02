"""Restore explicit year/row links from complete, simple two-year table blocks."""
import re
from collections import deque
from dataclasses import dataclass

from rag.contracts import EvidenceItem

_HEADER = re.compile(r"(?:(?:주요\s*사유|비\s*고)\n)?((?:[’'‘]\d{2}|20\d{2}|19\d{2})년)\n"
                     r"((?:[’'‘]\d{2}|20\d{2}|19\d{2})년)\n증\s*감")
_UNIT = re.compile(r"(?:예산|단위\s*[:：]?)?\s*\(?\s*(원|천원|백만원|억원)\s*\)?")
_SECTION = re.compile(r"[❍○◦]\s*([가-힣][가-힣\s·]{0,24})")
_AMOUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_ROW = re.compile(r"([가-힣A-Za-z][가-힣A-Za-z0-9 ()·/\-]{0,45})\n(" + _AMOUNT +
                  r")\n(" + _AMOUNT + r")\n([+−\-△]?" + _AMOUNT + r")(?:\s+[∘◦].*)?")


def table_year_rows(item: EvidenceItem) -> list[dict]:
    """Expose cells only for whole blocks following a unit, row header and year pair.

    Both original year labels and amounts are retained. The printed difference checks
    column order. Page breaks, partial blocks and unexplained text end the table.
    """
    rows = []
    preceding = deque(maxlen=3)
    active = None
    previous_end = 0
    page = None
    for span in item.context_spans:
        locator = span.source_locator
        span_page = locator.get("pdf_page")
        if (span_page != page or span.source_start != 0
                or span.block_length != span.context_end - span.context_start
                or not 0 <= span.context_start < span.context_end <= len(item.context_text)
                or item.context_text[previous_end:span.context_start].strip()):
            preceding.clear()
            active = None
        page = span_page
        previous_end = span.context_end
        if type(page) is not int or span.source_start != 0 or span.block_length != span.context_end - span.context_start:
            continue
        block = "\n".join(line.strip() for line in item.context_text[span.context_start:span.context_end].splitlines()
                          if line.strip())
        header = _HEADER.fullmatch(block)
        if header:
            units = [_UNIT.fullmatch(line) for line in preceding]
            units = [candidate[1] for candidate in units if candidate is not None]
            section = next((m[1] for line in reversed(preceding) if (m := _SECTION.fullmatch(line))), None)
            years = header.groups()
            if (section and len(units) == 1 and len(set(years)) == 2
                    and any("".join(line.split()) == "구분" for line in preceding)):
                active = (section, units[0], years)
            else:
                active = None
        elif active and (row := _ROW.fullmatch(block)):
            label, before, after, change = row.groups()
            difference = int(change.replace(",", "").replace("−", "-").replace("△", "-"))
            if int(after.replace(",", "")) - int(before.replace(",", "")) == difference:
                section, unit, years = active
                rows.append(dict(pdf_page=page, table_section=section,
                    row_label="".join(label.split()) if all(len(part) == 1 for part in label.split()) else label,
                    unit=unit, year_values=dict(zip(years, (before, after)))))
                if len(rows) >= 24:
                    break
            else:
                active = None
        else:
            active = None
        preceding.append(block)
    return rows


_CITATION_REQUEST = re.compile(
    r"(?:몇\s*페이지[, ]*\s*)?(?:어디에\s*있는지\s*)?(?:원문\s*)?근거(?:\s*페이지)?(?:와\s*함께|도|를|까지)?\s*(?:알려줘|보여줘|알려주세요)[.!?]?"
)
_LOOKUP_END = re.compile(r"(?:는|은|이|가)?\s*(?:얼마(?:인가요|인가|야|인지)?|몇\s*백만원|알려줘|알려주세요)?\s*[?？.]?$")
_QUERY_YEAR = re.compile(r"^((?:19|20)\d{2}|[’'‘]\d{2})\s*년(?:도)?\s*")
_LOOKUP_TOPIC = re.compile(r"[가-힣A-Za-z0-9· ]{1,80}")


_TOTAL_TABLE_YEAR = r"(?:[’'‘]\d{2}|(?:19|20)\d{2})"
_TOTAL_ROW = re.compile(r"(" + _TOTAL_TABLE_YEAR + r")년\s+(.+?)\s*\(A\+B\)\n(" + _AMOUNT + r")")
_BASE_ROW = re.compile(r"(" + _TOTAL_TABLE_YEAR + r")년\s+(.+?)\s*\(A\)\n(" + _AMOUNT + r")")
_CHANGE_ROW = re.compile(r"합\s*계\s*\(B\)\n([+−\-△]?" + _AMOUNT + r")")
_CURRENCY_UNIT = r"(?:백만원|천원|억원|원)"
_TOTAL_CLAIM = re.compile(
    rf"({_TOTAL_TABLE_YEAR})년\s+(.+?)\s+총액(?:은|이)\s*"
    rf"(?:(?P<rejected>{_AMOUNT})\s*(?P<rejected_unit>{_CURRENCY_UNIT})이 아니라\s*)?"
    rf"(?P<amount>{_AMOUNT})\s*(?P<unit>{_CURRENCY_UNIT})(?:입니다|이다|이 맞습니다)[.]?"
)
_TOTAL_CHECK_QUESTION = re.compile(
    rf"([가-힣A-Za-z0-9· ]{{1,80}}?)(?:은|는|이|가)\s*({_AMOUNT})\s*({_CURRENCY_UNIT})"
    r"(?:이라는|라는)\s*(?:말이\s*맞(?:아|나요|습니까)|게\s*맞(?:아|나요|습니까)|사실이(?:야|에요|맞나요))[?？]?"
)
_SOURCE_CHECK_REQUEST = re.compile(r"원문(?:으로|에서)\s*확인(?:해\s*줘|해\s*주세요)[.!?]?")


@dataclass(frozen=True)
class ExplicitTableTotal:
    chunk_id: str
    pdf_page: int
    amount: str
    unit: str


def two_digit_century(text: str) -> int:
    """’25 같은 표기의 세기. 요청한 연도가 아니라 원문에 적힌 네 자리 연도로 정한다."""
    centuries = set(re.findall(r"(?<![\d,.])(19|20)\d{2}\s*년", text))
    return 19 if centuries == {"19"} else 20


def _integer(amount: str) -> int:
    return int(amount.replace(",", "").replace("−", "-").replace("△", "-"))


def find_explicit_total(year: str, topic: str, items: list[EvidenceItem]) -> ExplicitTableTotal | None:
    """Find a complete, labelled A+B row whose same-table operands agree."""
    matches = {}
    for item in items:
        preceding = deque(maxlen=6)
        page = None
        previous_end = 0
        for span in item.context_spans:
            span_page = span.source_locator.get("pdf_page")
            whole = (type(span_page) is int and span.source_start == 0
                     and 0 <= span.context_start < span.context_end <= len(item.context_text)
                     and span.block_length == span.context_end - span.context_start)
            if (not whole or page != span_page or span.context_start < previous_end
                    or item.context_text[previous_end:span.context_start].strip()):
                preceding.clear()
            page = span_page
            previous_end = span.context_end
            if not whole:
                continue
            block = "\n".join(line.strip() for line in item.context_text[span.context_start:span.context_end].splitlines()
                              if line.strip())
            total = _TOTAL_ROW.fullmatch(block)
            if total and len(preceding) >= 4 and (change := _CHANGE_ROW.fullmatch(preceding[-1])):
                source_year, row_topic, amount = total.groups()
                source_digits = source_year.lstrip("’'‘")
                requested_digits = year.lstrip("’'‘")
                # 두 자리 표기는 원문의 세기로 읽는다. 1925년 요청에 ’25년 값을 연결하지 않는다.
                century = str(two_digit_century(item.context_text))
                full = [digits if len(digits) == 4 else century + digits
                        for digits in (source_digits, requested_digits)]
                same_year = full[0] == full[1]
                if same_year and "".join(row_topic.split()) == "".join(topic.split()):
                    window = list(preceding)
                    for unit_line, header, base_line in zip(window, window[1:], window[2:-1]):
                        unit = _UNIT.fullmatch(unit_line.strip("()"))
                        base = _BASE_ROW.fullmatch(base_line)
                        if (unit and "".join(header.split()) in {"구분금액", "구분금액비고"}
                                and base and base[2] == row_topic
                                and _integer(base[3]) + _integer(change[1]) == _integer(amount)):
                            key = (item.document_id, item.document_version, page, _integer(amount), unit[1])
                            matches.setdefault(key, ExplicitTableTotal(item.chunk_id, page, amount, unit[1]))
            preceding.append(block)
    return next(iter(matches.values())) if len(matches) == 1 else None


def find_row_value(year: int, topic: str, items: list[EvidenceItem]) -> list[tuple[str, str]]:
    """표 구역과 행 이름까지 적은 항목의 해당 연도 (금액, 단위)."""
    compact = "".join(topic.split())
    found = []
    for item in items:
        century = two_digit_century(item.context_text)
        for row in table_year_rows(item):
            phrase = "".join((row["table_section"] + row["row_label"]).split())
            if not compact.endswith(phrase):
                continue
            prefix = compact[:-len(phrase)]
            page_text = " ".join(item.context_text[s.context_start:s.context_end] for s in item.context_spans
                                 if s.source_locator.get("pdf_page") == row["pdf_page"])
            if prefix and (len(prefix) < 2
                           or prefix not in "".join(page_text.split()).partition(row["table_section"])[0]):
                continue
            for label, amount in row["year_values"].items():
                digits = label.strip("’'‘년")
                if int(digits if len(digits) == 4 else f"{century}{digits}") == year:
                    found.append((amount, row["unit"]))
    return found


_ANNUAL_VALUE = rf"({_TOTAL_TABLE_YEAR})년\s+({_AMOUNT})\s*({_CURRENCY_UNIT})"
_ANNUAL_SUMMARY = re.compile(rf"[❍○◦]?\s*{_ANNUAL_VALUE}\s*(?:→|➡️?)\s*{_ANNUAL_VALUE}(?:\s*\([^()\n]*\))?")
_TOTAL_LOOKUP = re.compile(rf"({_TOTAL_TABLE_YEAR})년\s+([가-힣A-Za-z0-9· ]{{1,70}}?)\s+총액")


def find_annual_summary_total(year: str, topic: str, items: list[EvidenceItem]) -> ExplicitTableTotal | None:
    """Bind a standalone section label to the adjacent, complete annual summary."""
    matches = {}
    for item in items:
        previous = None
        century = str(two_digit_century(item.context_text))
        requested = year.lstrip("’'‘")
        if len(requested) == 2:
            requested = century + requested
        for span in item.context_spans:
            page = span.source_locator.get("pdf_page")
            start, end = span.context_start, span.context_end
            if (type(page) is not int or span.source_start != 0 or not 0 <= start < end <= len(item.context_text)
                    or span.block_length != end - start):
                previous = None
                continue
            block = item.context_text[start:end].strip()
            if previous and previous[0] == page and previous[1] <= start and not item.context_text[previous[1]:start].strip():
                heading = previous[2]
                summary = _ANNUAL_SUMMARY.fullmatch(block)
                if summary and heading == topic and summary[3] == summary[6]:
                    for label, amount, unit in (summary.groups()[:3], summary.groups()[3:]):
                        digits = label.lstrip("’'‘")
                        if (digits if len(digits) == 4 else century + digits) == requested:
                            key = (item.document_id, item.document_version, _integer(amount), unit)
                            matches.setdefault(key, ExplicitTableTotal(item.chunk_id, page, amount, unit))
            previous = page, end, block
    return next(iter(matches.values())) if len(matches) == 1 else None


def direct_total_lookups(question: str, items: list[EvidenceItem]) -> tuple[list[tuple[str, str]], list[str]] | None:
    """Use exact period-and-item evidence for compound total questions."""
    main = re.fullmatch(r"(.+?)\s+각각\s+(?:알려줘|알려주세요|보여줘)[.?!]?", question.strip())
    if not main:
        return None
    request = re.sub(r"(?<=총액)(?:을|를)$", "", main[1])
    parts = re.split(r"(?<=총액)(?:과|와|,)\s+", request)
    if len(parts) < 2:
        return None
    parsed = [_TOTAL_LOOKUP.fullmatch(part.strip()) for part in parts]
    if any(match is None for match in parsed):
        return None
    claims, missing = [], []
    for match in parsed:
        year, topic = match.groups()
        total = find_explicit_total(year, topic, items) or find_annual_summary_total(year, topic, items)
        label = f"{year}년 {topic} 총액"
        if total is None:
            missing.append(f"{label}은 확보한 근거에서 확인할 수 없습니다.")
        else:
            claims.append((f"{label}은 {total.amount}{total.unit}입니다.", total.chunk_id))
    return (claims, missing) if claims else None


def verify_explicit_table_total(claim: str, item: EvidenceItem) -> tuple[bool, str] | None:
    match = _TOTAL_CLAIM.fullmatch(claim.strip())
    if not match:
        return None
    year, topic = match.group(1, 2)
    total = find_explicit_total(year, topic, [item])
    location = f"{topic}(A+B) 행"
    if total is None:
        total = find_annual_summary_total(year, topic, [item])
        location = f"{topic} 증감 요약"
    if total is None or total.unit != match["unit"]:
        return None
    correct = _integer(match["amount"]) == _integer(total.amount)
    if match["rejected"] is not None:
        if match["rejected_unit"] != total.unit:
            return None
        correct = correct and _integer(match["rejected"]) != _integer(total.amount)
    return correct, f"PDF {total.pdf_page}쪽 원문의 {year}년 {location} 값은 {total.amount}{total.unit}이다."


def direct_table_values(question: str, items: list[EvidenceItem]) -> list[tuple[str, str]]:
    """Bind a single amount lookup only when one cited table row matches it."""
    queries = [line.strip() for line in re.split(r"(?<=[?？])\s+|\n", question) if line.strip()]
    if not queries or any(not (_CITATION_REQUEST.fullmatch(tail) or _SOURCE_CHECK_REQUEST.fullmatch(tail))
                          for tail in queries[1:]):
        return []
    query = queries[0].removeprefix("문서에 나온 ")
    if not re.search(r"얼마|알려|[?？]$", query):
        return []
    year = _QUERY_YEAR.match(query)
    if year:
        query = query[year.end():]
    if year and (assertion := _TOTAL_CHECK_QUESTION.fullmatch(query)):
        topic, proposed_amount, proposed_unit = assertion.groups()
        topic = topic.strip().removesuffix(" 총액")
        total = find_explicit_total(year[1], topic, items)
        if total is not None and proposed_unit == total.unit:
            prefix = f"{year[1]}년 {topic} 총액은 "
            actual = f"{total.amount}{total.unit}"
            if _integer(proposed_amount) == _integer(total.amount):
                answer = f"{prefix}{actual}이 맞습니다."
            else:
                answer = f"{prefix}{proposed_amount}{proposed_unit}이 아니라 {actual}입니다."
            return [(answer, total.chunk_id)]
    topic = _LOOKUP_END.sub("", query).strip()
    if not _LOOKUP_TOPIC.fullmatch(topic):
        return []
    if year and topic.endswith(" 총액"):
        total = find_explicit_total(year[1], topic.removesuffix(" 총액"), items)
        if total is not None:
            return [(f"{year[1]}년 {topic}은 {total.amount}{total.unit}입니다.", total.chunk_id)]
    compact_topic = "".join(topic.split())
    matches = {}
    for item in items:
        for row in table_year_rows(item):
            row_phrase = "".join((row["table_section"] + row["row_label"]).split())
            if not compact_topic.endswith(row_phrase):
                continue
            prefix = compact_topic[:-len(row_phrase)]
            page_text = " ".join(item.context_text[s.context_start:s.context_end] for s in item.context_spans
                                if s.source_locator.get("pdf_page") == row["pdf_page"])
            scope = "".join(page_text.split()).partition(row["table_section"])[0]
            if prefix and (len(prefix) < 2 or prefix not in scope):
                continue
            identity = (item.document_id, item.document_version, row["pdf_page"], row_phrase,
                        tuple(row["year_values"].items()), row["unit"])
            matches.setdefault(identity, (item.chunk_id, row))
    if len(matches) != 1:
        return []
    chunk_id, row = next(iter(matches.values()))
    answer = []
    for label, amount in row["year_values"].items():
        if year:
            if label.strip("’'‘년") != year[1].strip("’'‘"):
                continue
        answer.append((f"{label} {topic} 금액은 {amount}{row['unit']}이다.", chunk_id))
    return answer
