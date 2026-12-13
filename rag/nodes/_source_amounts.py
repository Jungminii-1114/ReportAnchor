"""N-03의 원문 수치 대조. N-04의 표 해석이나 생성 결과를 입력으로 사용하지 않는다."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import re

from rag.contracts import ClaimVerification, ContextSpan, DraftClaim, EvidenceItem, Verdict, is_search_only, is_table_figure_layer
from rag.nodes.accounting_axes import BUDGET, DECLARED_UNITS, EXPENDITURE_PLAN, OTHER_UNIT_PATTERN, WON_SCALE as _SCALE

_YEAR = r"(?:(?:19|20)\d{2}|[’'‘]\d{2})년"
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_WON = r"(?:백만\s*원|천\s*원|억\s*원|원)"
_UNIT = rf"(?:{_WON}|{OTHER_UNIT_PATTERN})"
_CASH = rf"[+−-]?{_NUMBER}\s*{_WON}"
_VALUE = rf"[+−-]?{_NUMBER}\s*{_UNIT}"
_QUANTITY = re.compile(rf"([+−-]?{_NUMBER})\s*({_UNIT})")
_SUBJECT = r"[가-힣A-Za-z][가-힣A-Za-z0-9· /()]{0,75}?"
_PREDICATE = r"(?:입니다|이다|(?:이|가)\s*맞습니다|으로\s*잡혀\s*있(?:다|어|습니다))?[.]?"
_CLAIM = re.compile(
    rf"(?P<year>{_YEAR})\s+(?P<subject>{_SUBJECT})(?:은|는|이|가)\s*(?:총\s*)?"
    rf"(?:(?P<rejected>{_CASH})(?:이|가)\s*아니라\s+)?(?P<actual>{_VALUE}){_PREDICATE}"
)
_POST_YEAR = re.compile(
    rf"(?P<subject>{_SUBJECT})(?:은|는|이|가)\s+(?P<year>{_YEAR})에?\s*(?:총\s*)?"
    rf"(?P<actual>{_VALUE}){_PREDICATE}"
)
_CHANGE_CLAIM = re.compile(
    rf"(?P<base>{_YEAR})\s+대비\s+(?P<year>{_YEAR})\s+(?P<subject>{_SUBJECT})\s+"
    rf"증감액은\s+(?P<actual>{_CASH}){_PREDICATE}"
)
_DIRECTIONAL_CHANGE = re.compile(
    rf"(?P<year>{_YEAR})\s+(?P<subject>{_SUBJECT})(?:은|는|이|가)\s*(?:(?:전년(?:도)?|작년)\s*(?:보다|대비)\s*)?"
    rf"(?P<actual>{_NUMBER}\s*{_WON})\s*(?P<direction>늘었다|줄었다|증가했(?:다|습니다)|"
    rf"감소했(?:다|습니다)|증액됐(?:다|습니다)|감액됐(?:다|습니다))[.]?"
)
_TABLE_COMPARISON = re.compile(
    rf"(?P<year>{_YEAR})\s+(?P<scope>{_SUBJECT})(?:에서|\s+중)\s+"
    rf"(?P<left>{_SUBJECT})(?:은|는|이|가)\s*(?P<right>{_SUBJECT})보다\s*"
    rf"(?P<relation>크다|작다|많다|적다|높다|낮다)[.]?"
)
_PAIR = re.compile(
    rf"(?P<metric>.*?)\s*\(?(?P<year1>{_YEAR})\)?\s*(?P<amount1>{_CASH})\s*(?:→|➡️?)\s*"
    rf"\(?(?P<year2>{_YEAR})\)?\s*(?P<amount2>{_CASH})(?=$|[\s,(])"
)
_AB = re.compile(rf"(?P<year>{_YEAR})\s+(?P<metric>{_SUBJECT})\s*\((?P<kind>A|A\+B)\)")
_TOTAL_CHANGE = re.compile(r"합\s*계\s*\(B\)")
_UNIT_LINE = re.compile(rf"(?:{BUDGET}\s*\(\s*({_UNIT})\s*\)|\(?\s*단위\s*[:：]\s*({_UNIT})\s*\)?)")
_TABLE_SECTION = re.compile(r"[❍○◦]\s*(?P<section>[가-힣][가-힣 ]{0,24})")
_SINGLE_AMOUNT = re.compile(_NUMBER)
_DELTA = re.compile(rf"[+−△-]?{_NUMBER}")

_PRINTED = re.compile(rf"[+−△-]?{_NUMBER}\s*(?:{_WON}|%)")
_PRINTED_FORMAT = re.compile(rf"\s*[,(]\s*{_PRINTED.pattern}(?:\s*,\s*{_PRINTED.pattern})?\s*(?:증가|감소|증|감)?\s*\)?[.]?")


@dataclass(frozen=True)
class _Block:
    text: str
    span: ContextSpan
    chunk_id: str


@dataclass(frozen=True)
class _Fact:
    subject: str
    year: int
    amount: Fraction
    proof: tuple[_Block, ...]
    unit: str
    total: bool = False
    base_year: int | None = None

    @property
    def dimension(self):
        return DECLARED_UNITS[self.unit][0]

    @property
    def value(self):
        return _normalized_value(self.amount, self.unit)


def _normalized_value(amount: Fraction, unit: str) -> Fraction:
    """원화만 원으로 환산한다. 다른 단위는 표에 인쇄된 수치를 유지한다."""
    return amount * _SCALE[unit] if unit in _SCALE else amount


def _money(text):
    match = _QUANTITY.fullmatch(text)
    if not match or (unit := _compact(match[2])) not in _SCALE:
        raise ValueError("원화 단위가 필요합니다.")
    return _normalized_value(_decimal(match[1]), unit)


def _compact(text):
    return "".join(text.split())


def _decimal(text):
    return Fraction(text.replace(",", "").replace("−", "-").replace("△", "-"))


def _year(label, century):
    digits = label.strip("’'‘년")
    if len(digits) == 4:
        return int(digits)
    return century * 100 + int(digits) if century is not None else -1


def _century(blocks):
    centuries = {label[:2] for block in blocks for label in re.findall(r"\b(?:19|20)\d{2}(?=\s*년)", block.text)}
    if len(centuries) > 1:
        return None
    return 19 if centuries == {"19"} else 20


def _page_runs(item, source_blocks):
    """완전한 원본 블록만 같은 물리 페이지의 연속 구간으로 묶는다."""
    runs = []
    previous_end = 0
    previous_page = None
    for span in item.context_spans:
        if not isinstance(span, ContextSpan) or not isinstance(span.source_locator, dict):
            raise ValueError("잘못된 원문 위치")
        start, end = span.context_start, span.context_end
        page = span.source_locator.get("pdf_page")
        if (type(start) is not int or type(end) is not int or type(span.source_start) is not int
                or not previous_end <= start < end <= len(item.context_text) or span.source_start < 0
                or type(page) is not int or page < 1):
            raise ValueError("잘못된 원문 범위")
        raw = item.context_text[start:end]
        length = span.block_length
        if source_blocks is not None:
            source = source_blocks.get(span.block_id)
            if source is None or (source.get("doc_id"), source.get("version_sha256"), source.get("pdf_page")) != (
                    item.document_id, item.document_version, page):
                raise ValueError("다른 문서나 페이지의 원문 블록")
            source_text = source["text"]
            if (length != len(source_text) or raw != source_text[span.source_start:span.source_start + len(raw)]
                    or span.source_locator != source.get("source_locator")):
                raise ValueError("원문 블록과 근거가 다름")
        contiguous = start == previous_end or not item.context_text[previous_end:start].strip()
        previous_end = end
        if span.source_start or length != len(raw):
            previous_page = None
            continue
        if page != previous_page or not contiguous:
            runs.append([])
        previous_page = page
        runs[-1].append(_Block(raw.strip(), span, item.chunk_id))
    return runs


def _lines(block):
    return [line.strip() for line in block.text.splitlines() if line.strip()]


def _pair_facts(block, previous, century):
    match = _PAIR.match(block.text.lstrip("❍○◦•\uf000 "))
    if not match:
        return []
    metric = match["metric"].strip()
    heading = previous if not metric else None
    if heading:
        metric = heading.text
    if not re.fullmatch(_SUBJECT, metric):
        return []
    proof = (block,) if heading is None else (block, heading)
    subject = _compact(metric)
    before, after = [_Fact(subject, _year(match[f"year{i}"], century), _money(match[f"amount{i}"]),
                           proof, unit="원", total=True) for i in (1, 2)]
    facts = [before, after]
    if before.year >= 0 and after.year == before.year + 1:
        facts.append(_Fact(subject, after.year, after.amount - before.amount, proof,
                           unit="원", total=True, base_year=before.year))
    return facts


def _explicit_total(blocks, index, century):
    total_lines = _lines(blocks[index])
    if len(total_lines) != 2 or not _SINGLE_AMOUNT.fullmatch(total_lines[1]):
        return None
    total = _AB.fullmatch(total_lines[0])
    if not total or total["kind"] != "A+B" or index < 4:
        return None
    delta_lines = _lines(blocks[index - 1])
    if len(delta_lines) != 2 or not _TOTAL_CHANGE.fullmatch(delta_lines[0]) or not _DELTA.fullmatch(delta_lines[1]):
        return None
    for pivot in range(index - 2, max(1, index - 7), -1):
        unit_block, header_block, base_block = blocks[pivot-2:pivot+1]
        unit = _UNIT_LINE.fullmatch(unit_block.text)
        base_lines = _lines(base_block)
        if not unit or _compact(header_block.text) not in {"구분금액", "구분금액비고"} or len(base_lines) != 2:
            continue
        base = _AB.fullmatch(base_lines[0])
        if (base and base["kind"] == "A" and _compact(base["metric"]) == _compact(total["metric"])
                and _year(base["year"], century) + 1 == _year(total["year"], century)
                and _SINGLE_AMOUNT.fullmatch(base_lines[1])
                and _decimal(base_lines[1]) + _decimal(delta_lines[1]) == _decimal(total_lines[1])):
            return _Fact(_compact(total["metric"]), _year(total["year"], century), _decimal(total_lines[1]),
                         (blocks[index], unit_block, header_block, base_block, blocks[index - 1]),
                         total=True, unit=_compact(unit[1] or unit[2]))
    return None


def _split_table(blocks, index, metrics, century):
    """지표와 연도 표제가 한 구역에 속하는 완전한 행만 읽는다."""
    section_block, unit_block, category, header = blocks[index:index + 4]
    section = _TABLE_SECTION.fullmatch(section_block.text)
    unit = _UNIT_LINE.fullmatch(unit_block.text)
    labels = _lines(header)
    if (not section or not unit or _compact(category.text) != "구분" or len(labels) not in (3, 4)
            or _compact(labels[-1]) != "증감" or any(not re.fullmatch(_YEAR, y) for y in labels[-3:-1])
            or (len(labels) == 4 and _compact(labels[0]) not in {"주요사유", "비고"})):
        return []
    years = tuple(_year(label, century) for label in labels[-3:-1])
    if years[0] < 0 or years[1] <= years[0]:
        return []
    declared = _compact(unit[1] or unit[2])
    rows = []
    for block in blocks[index + 4:]:
        row = _lines(block)
        if len(row) != 4 or not re.fullmatch(_SUBJECT, row[0]) or any(not _SINGLE_AMOUNT.fullmatch(v) for v in row[1:3]):
            break
        change = re.split(r"\s+[∘◦]", row[3], maxsplit=1)[0].strip()
        before, after = (_decimal(v) for v in row[1:3])
        if not _DELTA.fullmatch(change) or after - before != _decimal(change):
            break
        rows.append((_compact(row[0]), before, after, block))
    amounts = []
    total_pair = [(before, after) for name, before, after, _ in rows if name == "합계"]
    for name, before, after, block in rows:
        row_proof = (block, header, unit_block, section_block)
        section_name = _compact(section["section"])
        topics = {section_name + name, *(metric + section_name + name for metric in metrics)}
        if section_name == EXPENDITURE_PLAN and name != "합계" and total_pair == [(before, after)]:
            total_block = next(row for label, _, _, row in rows if label == "합계")
            for year, amount in zip(years, (before, after)):
                amounts.append(_Fact(name, year, amount, (*row_proof, total_block), total=True, unit=declared))
        for topic in topics:
            for year, amount in zip(years, (before, after)):
                amounts.append(_Fact(topic, year, amount, row_proof, unit=declared))
            amounts.append(_Fact(topic, years[1], after - before, row_proof, base_year=years[0], unit=declared))
    return amounts


_APPROVED_HEADER = re.compile(rf"[가-힣A-Za-z ]*\(\s*({_UNIT})\s*\)\s*/\s*({_YEAR})(?:\s+\([AB]\))?")
_APPROVED_ROW = re.compile(rf"({_SUBJECT})\s*[:：]\s*([+−-]?{_NUMBER})")


def _approved_facts(block, century):
    """Independently normalize a human-reviewed column and its exact numeric cells."""
    header = None
    for line in _lines(block):
        if match := _APPROVED_HEADER.fullmatch(line):
            header = match.groups()
        elif header and (row := _APPROVED_ROW.fullmatch(line)):
            subject = _compact(row[1])
            is_total = subject.endswith("총액")
            yield _Fact(subject.removesuffix("총액"), _year(header[1], century),
                        _decimal(row[2]), (block,), total=is_total, unit=_compact(header[0]))
        else:
            header = None


def _facts(blocks, century):
    metrics = set()
    for pos, block in enumerate(blocks):
        paired = _pair_facts(block, blocks[pos - 1] if pos else None, century)
        if paired:
            metrics = {fact.subject for fact in paired}
            yield from paired
        if total := _explicit_total(blocks, pos, century):
            yield total
        if pos + 4 < len(blocks) and block.text[:1] in "❍○◦":
            yield from _split_table(blocks, pos, metrics, century)
        single = _CLAIM.fullmatch(block.text)
        if single and not single["rejected"]:
            subject = _compact(single["subject"])
            number, unit = _QUANTITY.fullmatch(single["actual"]).groups()
            yield _Fact(subject.removesuffix("총액").removesuffix("금액"), _year(single["year"], century),
                        _decimal(number), (block,), total=subject.endswith("총액"), unit=_compact(unit))


def _proof_ref(block):
    span = block.span
    return dict(block_id=span.block_id, start_offset=span.source_start,
                end_offset=span.source_start + span.context_end - span.context_start,
                source_locator=dict(span.source_locator), verified_anchor=True)


def _verify_table_comparison(claim, match, items, source_blocks):
    scope, left, right = (_compact(match[key]) for key in ("scope", "left", "right"))
    if left == right:
        return None
    pairs = {}
    for item in items:
        for blocks in _page_runs(item, source_blocks):
            century = _century(blocks)
            year = _year(match["year"], century)
            tables = defaultdict(lambda: defaultdict(list))
            for fact in _facts(blocks, century):
                if (fact.year == year and year >= 0 and fact.base_year is None
                        and fact.subject in (scope + left, scope + right) and len(fact.proof) == 4):
                    header = fact.proof[1]
                    tables[header.span.block_id][fact.subject].append(fact)
            for table in tables.values():
                for first in table[scope + left]:
                    for second in table[scope + right]:
                        if first.dimension == second.dimension:
                            pairs.setdefault((first.dimension, first.value, second.value), (first, second))
    if not pairs:
        return None
    if len(pairs) > 1:
        return ClaimVerification(claim.claim_id, Verdict.INSUFFICIENT,
                                 "같은 지표와 연도의 원문 표 값이 서로 충돌합니다.", list(claim.evidence_refs))
    (_, first_amount, second_amount), (first, second) = next(iter(pairs.items()))
    greater = match["relation"] in {"크다", "많다", "높다"}
    supported = first_amount > second_amount if greater else first_amount < second_amount
    refs = defaultdict(list)
    for fact in (first, second):
        row = fact.proof[0]
        refs[row.chunk_id].append(_proof_ref(row))
    page = first.proof[0].span.source_locator["pdf_page"]
    return ClaimVerification(claim.claim_id, Verdict.SUPPORTED if supported else Verdict.CONTRADICTED,
        f"PDF {page}쪽에서 같은 표·연도·단위에 연결된 두 값을 직접 비교했습니다.",
        list(claim.evidence_refs), dict(refs))


def verify_source_amount(claim: DraftClaim, items: list[EvidenceItem], source_blocks=None):
    """Return a proof only when period, metric and unit are independently bound."""
    statement = claim.claim_text.strip()
    if comparison := _TABLE_COMPARISON.fullmatch(statement):
        try:
            return _verify_table_comparison(claim, comparison, items, source_blocks)
        except (KeyError, TypeError, ValueError):
            return ClaimVerification(claim.claim_id, Verdict.INSUFFICIENT,
                                     "인용 근거를 원본 블록과 대조할 수 없습니다.", list(claim.evidence_refs))
    change = _CHANGE_CLAIM.fullmatch(statement)
    directional = _DIRECTIONAL_CHANGE.fullmatch(statement)
    match = change or directional or _CLAIM.fullmatch(statement) or _POST_YEAR.fullmatch(statement)
    if not match:
        return None
    subject = _compact(match["subject"])
    total = subject.endswith("총액")
    money_label = subject.endswith("금액")
    if total:
        subject = subject.removesuffix("총액")
    elif money_label:
        subject = subject.removesuffix("금액")
    matches = []
    try:
        for item in items:
            for blocks in _page_runs(item, source_blocks):
                century = _century(blocks)
                year = _year(match["year"], century)
                base = _year(change["base"], century) if change else year - 1 if directional else None
                facts = (fact for block in blocks for fact in _approved_facts(block, century)) if item.human_review else ()
                matches.extend(fact for fact in (*_facts(blocks, century), *facts)
                               if fact.subject == subject and (not total or fact.total)
                               and fact.year == year and year >= 0 and fact.base_year == base)
    except (KeyError, TypeError, ValueError):
        return ClaimVerification(claim.claim_id, Verdict.INSUFFICIENT,
                                 "인용 근거를 원본 블록과 대조할 수 없습니다.", list(claim.evidence_refs))
    if not matches:
        return None
    number, unit = _QUANTITY.fullmatch(match["actual"]).groups()
    unit = _compact(unit)
    dimension = DECLARED_UNITS[unit][0]
    if any(fact.dimension != dimension for fact in matches):
        return ClaimVerification(claim.claim_id, Verdict.INSUFFICIENT,
                                 "주장과 원문의 수치 단위가 일치하지 않습니다.", list(claim.evidence_refs))
    rejected = match.groupdict().get("rejected")
    if dimension != "krw" and (total or money_label or rejected):
        return ClaimVerification(claim.claim_id, Verdict.INSUFFICIENT,
                                 "원화 금액으로 대조할 수 없는 단위입니다.", list(claim.evidence_refs))
    observed = {fact.value for fact in matches}
    if len(observed) != 1:
        return ClaimVerification(claim.claim_id, Verdict.INSUFFICIENT,
                                 "같은 항목과 연도의 원문 수치가 서로 충돌합니다.", list(claim.evidence_refs))
    selected = matches[0]
    expected = _normalized_value(_decimal(number), unit)
    if directional and directional["direction"].startswith(("줄", "감소", "감액")):
        expected = -expected
    correct = selected.value == expected
    if rejected:
        correct = correct and selected.value != _money(rejected)
    chosen = selected.proof[0]
    page = chosen.span.source_locator["pdf_page"]
    evidence_refs = {chosen.chunk_id: [_proof_ref(chosen)]}
    return ClaimVerification(claim.claim_id, Verdict.SUPPORTED if correct else Verdict.CONTRADICTED,
                             f"PDF {page}쪽의 항목·연도·단위에 연결된 원문 수치를 독립 대조했습니다.",
                             list(claim.evidence_refs), evidence_refs)


def find_reported_changes(source_blocks, document, metric, totals):
    """Find explicit printed changes bound to a native heading and both annual totals.

    `totals` is a pair of (year, amount in won) taken from verified comparison values.
    A printed change can never resolve or replace an unverified operand.
    """
    pages = defaultdict(list)
    for block in source_blocks.values():
        if is_table_figure_layer(block) or is_search_only(block):
            continue
        if (block["doc_id"], block["version_sha256"]) == (document.document_id, document.document_version):
            locator = block.get("source_locator") or {}
            if not block.get("review_required") and locator.get("type") == "pdf_page_bbox":
                pages[block["pdf_page"]].append(block)
    for blocks in pages.values():
        full_years = {year[:2] for block in blocks for year in
                      re.findall(r"(?<!\d)(?:19|20)\d{2}(?=\s*년)", block["text"])}
        century = None if len(full_years) > 1 else 19 if full_years == {"19"} else 20
        for index, block in enumerate(blocks):
            raw = block["text"]
            line = raw.lstrip("❍○◦•\uf000 \t")
            pair = _PAIR.match(line)
            if not pair:
                continue
            heading = pair["metric"].strip() or (blocks[index - 1]["text"].strip() if index else "")
            if _compact(heading) != _compact(metric):
                continue
            observed = tuple((_year(pair[f"year{n}"], century), _money(pair[f"amount{n}"])) for n in (1, 2))
            suffix = line[pair.end():].strip()
            if observed != totals or not _PRINTED_FORMAT.fullmatch(suffix):
                continue
            direction = -1 if re.search(r"(?:감소|감)\s*\)?[.]?$", suffix) else 1
            offset = len(raw) - len(line)
            for part in _PRINTED.finditer(line, pair.end()):
                printed = part.group().strip()
                source_ref = dict(block_id=block["block_id"], start_char=offset + part.start(),
                                  end_char=offset + part.end(), source_locator=block["source_locator"])
                yield printed, source_ref, direction
