"""T-05 · 물리 페이지 전체를 순회해 원문 발췌와 페이지별 처리 범위를 제공한다."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re

from rag.contracts import DocumentRef, is_search_only, is_table_figure_layer
from rag.nodes.get_source_context import load_block_lookup
from rag.retrieval.bm25 import is_native_text_chunk

_HEADING = re.compile(
    r"^(?:\d+(?:\.(?!\d)|\))|\(\d+\)|제\s*\d+\s*[장절]|[Ⅰ-ⅫIVXLCDM]+(?:\.|\s)"
    r"|[가나다라마바사아자차카타파하]\.|붙임\s*\d+)\s*\S"
)
_SENTENCE_END = re.compile(r"[.?!。？！](?=\s|$)")
_FINAL_PUNCTUATION = re.compile(r"[.?!。？！][”’)\]]?$")
_NEW_ITEM = re.compile(r"^(?:[-•○□■ㅇ▶◆]|[①-⑳])\s*")
_CATALOG = re.compile(r"목\s*차|[·.…]{5,}")
_TEXT = re.compile(r"[가-힣A-Za-z]{2}")
_NUMBER = re.compile(r"\d[\d,.]*")
_TABLE_LABEL = re.compile(r"구\s*분|증\s*감|총\s*계|합\s*계|[’'‘]?\d{2,4}년")
# Footnotes, source notes and running page numbers are not summary content.
_NOTE = re.compile(r"^\s*(?:[*※]|(?:주|출처|자료)\s*[:)）]|-\s*\d{1,4}\s*-\s*$)")
# A table-of-contents line: a heading followed by a dot leader and usually a page number.
_TOC_ENTRY = re.compile(r"^[ \t]*(\S[^\n]*?)[ \t]*[·.…]{5,}", re.MULTILINE)
_TOC_MIN_ENTRIES = 3
_TOC_LIMIT = 24
# Long chapters get more evenly spaced windows: one per this many pages, between 3 and 8.
_PAGES_PER_WINDOW = 6
_MAX_WINDOWS = 8


@dataclass(frozen=True)
class SummaryDocument:
    document: DocumentRef
    title: str
    page_count: int | None


@dataclass(frozen=True)
class SummaryPassage:
    ref: str
    pdf_page: int
    text: str
    kind: str
    source_ref: dict


@dataclass
class PageSummary:
    pdf_page: int
    status: str
    section: str
    examined_spans: int
    passages: list[SummaryPassage] = field(default_factory=list)
    pending_spans: int = 0
    table_labels: list[SummaryPassage] = field(default_factory=list)


@dataclass
class DocumentSummary:
    document_id: str
    document_version: str
    title: str
    page_count: int | None
    examined_pages: list[int]
    unavailable_pages: list[int]
    pages: list[PageSummary]
    sections: list[dict]
    themes: list[dict]
    status: str
    pending_pages: list[int] = field(default_factory=list)
    unprocessed_pages: list[int] = field(default_factory=list)
    view: str = "overview"
    structure_source: str = "page_range"
    toc_folded: bool = False
    toc_count: int = 0


def split_summary_and_amounts(question: str) -> tuple[str, str] | None:
    """Recognize a summary followed by a separately requested pair of annual totals."""
    from rag.nodes._table_evidence import _SUMMARY_AND_AMOUNTS
    match = _SUMMARY_AND_AMOUNTS.fullmatch(question.strip())
    if not match or match[3] == match[4]:
        return None
    summary, metric, first, second = match.groups()
    return summary.removesuffix("하고"), f"{first}년 {metric} 총액과 {second}년 {metric} 총액을 각각 알려줘."


def _kind(text, source_method):
    if source_method in ("docling_table", "vlm_table") or re.search(r"(?m)^\s*\|.*\|", text):
        return "table"
    # A year with several measurements in running prose is not a table row.
    if _TABLE_LABEL.search(text) and len(_NUMBER.findall(text)) >= 3:
        if not _SENTENCE_END.search(text) and not re.search(r"년(?:과|보다|에|의)|\([^)]*%", text):
            return "table"
    return "text"


def _repetitive(text):
    """Cover pages often repeat one token as a background pattern (e.g. "2025 2025 2025 ...")."""
    tokens = text.split()
    return len(tokens) >= 6 and len(set(tokens)) <= len(tokens) // 3


def _priority(group, *, table_figure=False):
    text = " ".join(passage.text for passage in group)
    if _CATALOG.search(text) or (not table_figure and not _TEXT.search(text)):
        return 0
    if group[0].kind == "toc" or _NOTE.match(text) or _repetitive(text):
        return 0
    if group[0].kind == "text" and not _SENTENCE_END.search(text):
        return 1
    return 3 if len(text) >= 25 else 2


def _passage(block, begin, end, *, approved=False):
    raw = block["text"]
    segment = raw[begin:end]
    left = begin + len(segment) - len(segment.lstrip())
    right = begin + len(segment.rstrip())
    table_figure = is_table_figure_layer(block)
    if left >= right:
        return None
    if table_figure or block.get("kind") == "table":
        kind = block["kind"]
    else:
        kind = _kind(raw[left:right], block.get("extraction_method"))
    if right - left > 320:
        # Include punctuation at offset 319 only if the following character is whitespace.
        if kind == "table":
            cut = raw.rfind("\n", left, left + 321)
        else:
            cut = max((m.end() for m in _SENTENCE_END.finditer(raw, left, left + 321)
                       if m.end() <= left + 320), default=-1)
        if cut <= left or (kind == "text" and not _TEXT.search(raw[left:cut])):
            return None
        right = left + len(raw[left:cut].rstrip())
    key = block["block_id"]
    return SummaryPassage(f"{key}:{left}:{right}", block["pdf_page"], raw[left:right], kind,
        dict(block_id=key, start_offset=left, end_offset=right, source_locator=block["source_locator"],
             verified_anchor=True, human_reviewed=approved))


def _toc_passages(entries):
    """Verbatim headings from a page that lists at least three dot-leader entries."""
    found = []
    for block, begin, end, approved in entries:
        if begin or end != len(block["text"]) or is_table_figure_layer(block):
            continue
        for match in _TOC_ENTRY.finditer(block["text"]):
            left, right = match.span(1)
            key = block["block_id"]
            found.append(SummaryPassage(f"{key}:{left}:{right}", block["pdf_page"], match[1], "toc",
                         dict(block_id=key, start_offset=left, end_offset=right,
                              source_locator=block["source_locator"], verified_anchor=True,
                              human_reviewed=approved)))
    return found if len(found) >= _TOC_MIN_ENTRIES else []


def _continues(previous, current):
    if (previous.pdf_page != current.pdf_page or previous.kind != "text" or current.kind != "text"
            or _HEADING.match(current.text) or _NEW_ITEM.match(current.text) or previous.text.isdigit()
            or _FINAL_PUNCTUATION.search(previous.text)):
        return False
    if previous.source_ref["block_id"] == current.source_ref["block_id"]:
        if previous.source_ref["end_offset"] != current.source_ref["start_offset"]:
            return False
    return bool(re.match(r"[가-힣a-z(（]", current.text)
                or re.search(r"(?:\d년|과|와|의|은|는|이|가|도|대비|보다|[,(:])$", previous.text))


def _passage_groups(passages):
    """Keep contiguous pieces together for ranking without changing any source anchor."""
    group = []
    for passage in passages:
        if group and not _continues(group[-1], passage):
            yield group
            group = []
        group.append(passage)
    if group:
        yield group


def _select_group(groups, *, table_block_ids=()):
    best = []
    best_score = 0
    for group in groups:
        score = _priority(group, table_figure=group[0].source_ref["block_id"] in table_block_ids)
        if score > best_score:
            best = group
            best_score = score
    return best


def _with_table_labels(passages, table_labels):
    excerpts = []
    for passage in passages:
        excerpts.extend(table_labels.get(passage.source_ref["block_id"], ()))
        excerpts.append(passage)
    return excerpts


def _section_outlines(pages, table_labels):
    result = []
    grouped = []
    for page in pages:
        if not grouped or grouped[-1][0] != page.section:
            grouped.append((page.section, []))
        grouped[-1][1].append(page)
    for title, content in grouped:
        # Pick from evenly spaced windows (at least beginning, middle and end) to cover long chapters.
        count = min(_MAX_WINDOWS, max(3, -(-len(content) // _PAGES_PER_WINDOW)))
        bounds = [round(i * len(content) / count) for i in range(count + 1)]
        windows = [content[a:b] for a, b in zip(bounds, bounds[1:]) if b > a]
        evidence = []
        for window in windows:
            passages = [p for entry in window for p in entry.passages]
            body = [p for p in passages if p.kind not in ("table_title", "table_unit", "toc")
                    and p.source_ref["block_id"] not in table_labels
                    and " ".join(p.text.split()) != title]
            tables = [p for p in passages if p.source_ref["block_id"] in table_labels]
            evidence.extend(_select_group(_passage_groups(body)))
            table = _select_group(([p] for p in tables), table_block_ids=table_labels)
            evidence.extend(_with_table_labels(table, table_labels))
        if not evidence:
            continue
        result.append(dict(title=title, first_page=content[0].pdf_page, last_page=content[-1].pdf_page,
                           passage_refs=[item.ref for item in evidence]))
    return result


def _themes(pages, table_labels):
    """Kept for callers that still serialize this field."""
    return []


def _heading_texts(entries):
    """Normalized texts that can carry a section title: short blocks and the first lines of a page."""
    texts = []
    for position, (block, begin, end, _) in enumerate(entries):
        text = "".join(block["text"][begin:end].split()).casefold()
        if text and (position < 4 or len(text) <= 80):
            texts.append(text)
    return texts


def _aligned_outline(headings, count, entries_by_page, toc_pages=frozenset()):
    """Check bookmark pages against heading-like text. Returns (headings, verified).

    A consistent page shift is corrected. Printed TOC pages and long body paragraphs do not count as
    evidence, so a title quoted in a TOC or mentioned in running text cannot validate a wrong page.
    An outline that has too few readable targets to judge is kept but marked unverified; one that is
    clearly contradicted is rejected (empty dict).
    """
    titles = {page: "".join(title.split()).casefold() for page, title in headings.items()}
    page_texts = {}

    def score(offset):
        matches = readable = 0
        for page, title in titles.items():
            target = page + offset
            if target in toc_pages:
                continue
            if target not in page_texts:
                page_texts[target] = _heading_texts(entries_by_page.get(target, ()))
            texts = page_texts[target]
            if texts:
                readable += 1
                if any(text.startswith(title) or (len(text) <= 80 and title in text) for text in texts):
                    matches += 1
        return matches, readable

    matches, readable = score(0)
    if len(headings) < 2:
        return headings, matches > 0

    # Compare every small shift that keeps all boundaries inside the PDF. A shift must beat the
    # declared pages outright, be supported by at least two pages and match most readable targets.
    first = max(-5, 1 - min(headings))
    last = min(5, count - max(headings))
    best, offsets = matches, []
    for offset in range(first, last + 1):
        if offset == 0:
            continue
        hits, available = score(offset)
        if hits >= 2 and hits > matches and hits * 2 > available:
            if hits > best:
                best, offsets = hits, [offset]
            elif hits == best:
                offsets.append(offset)
    if len(offsets) == 1:
        return {page + offsets[0]: title for page, title in headings.items()}, True
    if matches and matches * 3 > readable:
        return headings, True

    # A couple of missing titles alone is weak evidence, especially for scans.
    return (headings, False) if readable < 3 else ({}, False)


def _boundaries(outline, count, toc, entries_by_page):
    valid = []
    unverified = {}
    for level, title, page in outline or ():
        if not 1 <= page <= count or level < 1 or not title.strip():
            continue
        if valid and page < valid[-1][2]:
            continue
        valid.append((level, title.strip(), page))
    if valid:
        levels = sorted({item[0] for item in valid})
        level = levels[0]
        if len(levels) > 1 and sum(item[0] == level for item in valid) == 1:
            level = levels[1]
        headings = {}
        for depth, title, page in valid:
            if depth == level:
                headings.setdefault(page, title)
        aligned, verified = _aligned_outline(headings, count, entries_by_page,
                                             frozenset(item.pdf_page for item in toc))
        if aligned and verified:
            return "outline", aligned
        unverified = aligned  # 근거가 약한 북마크는 인쇄 목차가 맞지 않을 때만 쓴다

    # Printed page numbers can differ from PDF page numbers. Match titles in reading order.
    titles = defaultdict(list)
    for index, item in enumerate(toc):
        titles["".join(item.text.split())].append((index, item))
    matched = {}
    headings = {}
    last = -1
    toc_pages = {item.pdf_page for item in toc}
    for page in sorted(entries_by_page):
        if page in toc_pages:
            continue
        for position, (block, begin, end, _) in enumerate(entries_by_page[page]):
            text = block["text"].strip()
            if (begin or end != len(block["text"]) or len(text) > 80 or "\n" in text
                    or _CATALOG.search(text) or _NOTE.match(text)):
                continue
            for index, item in titles.get("".join(text.split()), ()):
                if index > last and page > item.pdf_page:
                    matched.setdefault(page, text)
                    last = index
                    break
            if position < 4 and _HEADING.match(text):
                headings.setdefault(page, text)
    if matched:
        return "toc", matched
    if unverified:
        return "outline", unverified
    if headings:
        return "layout", headings
    return "page_range", {p: f"{p}-{min(count, p + 4)}쪽" for p in range(1, count + 1, 5)}


def _slice(passage, start, end):
    """Keep offsets relative to the source block even for a shorter model input."""
    text = passage.text[start:end]
    left = passage.source_ref["start_offset"] + start + len(text) - len(text.lstrip())
    right = left + len(text.strip())
    source = dict(passage.source_ref, start_offset=left, end_offset=right)
    return SummaryPassage(f"{source['block_id']}:{left}:{right}", passage.pdf_page,
                          text.strip(), passage.kind, source)


def _sentence_groups(passages):
    """Split on sentence ends, carrying an unfinished tail into the next block."""
    for group in _passage_groups(passages):
        if group[0].kind != "text":
            continue
        parts = []
        for passage in group:
            start = 0
            for match in _SENTENCE_END.finditer(passage.text):
                if not parts and not _TEXT.search(passage.text[start:match.end()]):
                    continue
                parts.append(_slice(passage, start, match.end()))
                yield parts
                parts = []
                start = match.end()
            if passage.text[start:].strip():
                parts.append(_slice(passage, start, len(passage.text)))
        if parts and any(_TEXT.search(p.text) for p in parts):
            yield parts


def _shorter_alternative(groups, primary):
    """Keep a shorter complete sentence available when the Map input budget is tight."""
    if not primary or primary[-1].kind != "text" or not _FINAL_PUNCTUATION.search(primary[-1].text):
        return []
    shortest = min((sum(len(p.text) for p in parts) for parts in _sentence_groups(primary)), default=0)
    alternate = []
    for group in groups:
        if group is primary:
            continue
        for parts in _sentence_groups(group):
            length = sum(len(p.text) for p in parts)
            if length < shortest and _SENTENCE_END.search(parts[-1].text):
                shortest = length
                alternate = parts
    return alternate


def _table_row(passage):
    """Keep a header and the first data row together for Markdown tables."""
    lines = passage.text.splitlines(keepends=True)
    end = 0
    for index, line in enumerate(lines):
        end += len(line)
        if index + 1 < len(lines) and re.fullmatch(r"[\s|:-]+", lines[index + 1]):
            continue
        if re.fullmatch(r"[\s|:-]+", line) or "단위" in line:
            continue
        if index >= 2 or (re.search(r"\d", line) and not _TABLE_LABEL.search(line)):
            break
    return _slice(passage, 0, end)


def include_table_figure_block(block, *, has_native_text: bool) -> bool:
    """Include image tables and tables from pages without readable native text."""
    return (block.get("kind") in ("table", "table_title", "table_unit")
            and not is_search_only(block)
            and (not has_native_text or block.get("extraction_method") == "table_figure:image_model")
            and bool(block["text"].strip()))


def summarize_document(document: SummaryDocument, blocks, chunks=(), approvals=None, *,
                       view: str = "overview", outline: list[tuple[int, str, int]] | None = None,
                       pending_block_ids: set[str] | None = None) -> DocumentSummary:
    """Read every physical page for native, OCR, VLM and applicable table spans."""
    if view not in ("overview", "by_page"):
        raise ValueError("요약 범위를 확인하세요.")
    pending_block_ids = pending_block_ids or set()
    pending = Counter()
    unprocessed = set()
    doc = document.document
    identity = doc.document_id, doc.document_version
    if document.page_count is not None and (type(document.page_count) is not int or document.page_count < 1):
        raise ValueError("PDF의 전체 페이지 수를 확인하세요.")
    text_blocks = {}
    native_blocks = set()
    table_blocks = []
    chunks = list(chunks)
    # 청크에만 검색 전용 표시가 있어도 그 블록 전체를 요약 본문으로 되살리지 않는다.
    search_only_blocks = {span["block_id"] for chunk in chunks if is_search_only(chunk)
                          for span in chunk.get("source_spans", ())}
    for block in blocks.values():
        if is_search_only(block) or block.get("block_id") in search_only_blocks:
            continue
        if (block.get("doc_id"), block.get("version_sha256")) != identity:
            continue
        page = block["pdf_page"]
        if page < 1 or (document.page_count is not None and page > document.page_count):
            raise ValueError("추출 블록이 PDF 페이지 범위를 벗어났습니다.")
        if block.get("text") is None:
            unprocessed.add(page)
            continue
        if is_table_figure_layer(block):
            table_blocks.append(block)
            continue
        if block["text"].strip():
            block_id = block["block_id"]
            text_blocks[block_id] = block
            if is_native_text_chunk(block) and block.get("extraction_method") != "ocr":
                native_blocks.add(block_id)

    spans_by_block = defaultdict(dict)
    serialized_table_blocks = set()
    approvals = approvals or {}
    for chunk in chunks:
        if is_table_figure_layer(chunk) or is_search_only(chunk):
            continue
        if (chunk["doc_id"], chunk["version_sha256"]) != identity:
            continue
        spans = chunk.get("source_spans", ())
        if chunk.get("source_span_layout") == "contiguous_original_window" and chunk.get("table_context"):
            # NW table windows can contain serialized cells even after approval.
            serialized_table_blocks.update(span["block_id"] for span in spans)
            continue
        if is_native_text_chunk(chunk):
            continue
        approved = chunk["chunk_id"] in approvals
        for span in spans:
            block_id = span["block_id"]
            if block_id not in text_blocks or block_id in native_blocks:
                continue
            block = text_blocks[block_id]
            begin, end = span["start_char"], span["end_char"]
            if block["pdf_page"] != span["pdf_page"] or not 0 <= begin < end <= len(block["text"]):
                raise ValueError("추출 근거를 원문에 연결할 수 없습니다.")
            excerpts = spans_by_block[block_id]
            excerpts[begin, end] = approved or excerpts.get((begin, end), False)

    by_page = defaultdict(list)
    native_pages = set()
    for block_id, block in text_blocks.items():
        page = block["pdf_page"]
        if excerpts := spans_by_block.get(block_id):
            if block_id in pending_block_ids:
                pending[page] += len(excerpts)
                continue
            by_page[page].extend((block, begin, end, approved) for (begin, end), approved in excerpts.items())
        elif block_id not in serialized_table_blocks or block_id in native_blocks:
            if block_id in pending_block_ids:
                pending[page] += 1
                continue
            by_page[page].append((block, 0, len(block["text"]), False))
            if block_id in native_blocks:
                native_pages.add(page)
    tables_by_page = defaultdict(list)
    table_labels = defaultdict(list)
    table_counts = Counter()
    for block in table_blocks:
        page = block["pdf_page"]
        if not include_table_figure_block(block, has_native_text=page in native_pages):
            continue
        if block["block_id"] in pending_block_ids:
            pending[page] += 1
            continue
        excerpt = _passage(block, 0, len(block["text"]))
        if excerpt is None:
            continue
        table_counts[page] += 1
        if excerpt.kind == "table":
            tables_by_page[page].append(excerpt)
            table_labels.setdefault(block["block_id"], [])
        else:
            # The dataset uses the table block ID plus _title or _unit for its labels.
            table_labels[block["block_id"].rsplit("_", 1)[0]].append(excerpt)
    count = document.page_count or max([0, *(b["pdf_page"] for b in text_blocks.values()),
                                        *tables_by_page, *pending, *unprocessed])
    toc = [item for page in sorted(by_page) for item in _toc_passages(by_page[page])]
    source, boundaries = _boundaries(outline, count, toc, by_page)
    folded = len(toc) > _TOC_LIMIT
    visible_toc = toc[:8] if folded else toc
    toc_by_page = defaultdict(list)
    for item in visible_toc:
        toc_by_page[item.pdf_page].append(item)
    toc_pages = {item.pdf_page for item in toc}
    chapter = "표지 및 문서 개요"
    examined = []
    unavailable = []
    pages = []
    for page in range(1, count + 1):
        chapter = boundaries.get(page, chapter)
        entries = by_page[page]
        snippets = []
        for block, begin, end, approved in entries:
            excerpt = _passage(block, begin, end, approved=approved)
            if excerpt is None or " ".join(excerpt.text.split()) == " ".join(chapter.split()):
                continue
            if _NOTE.match(excerpt.text) or _repetitive(excerpt.text) or _CATALOG.search(excerpt.text):
                continue
            if page in toc_pages and (_TOC_ENTRY.search(block["text"]) or not _SENTENCE_END.search(excerpt.text)):
                continue
            snippets.append(excerpt)
        tables = tables_by_page[page]
        labels = []
        if view == "by_page":
            # 마침표 없이 끝나는 짧은 문단도 그 쪽의 한 줄 개요로 쓴다.
            passages = _select_group(_sentence_groups(snippets))
            if not passages:
                rows = tables or _select_group([p] for p in snippets if p.kind == "table")
                if rows:
                    passages = [_table_row(rows[0])]
                    labels = table_labels.get(rows[0].source_ref["block_id"], [])
        else:
            groups = [g for g in _passage_groups(snippets) if g[0].kind == "text"]
            primary = _select_group(groups) or _select_group([p] for p in snippets if p.kind == "table")
            extra = _select_group([p] for p in snippets if p.kind == "table" and p not in primary)
            alternate = _shorter_alternative(groups, primary)
            passages = primary + alternate + extra + _with_table_labels(tables, table_labels)
        if passages:
            examined.append(page)
            status = "native" if page in native_pages else "text_extraction" if entries else "table_extraction"
        elif page in unprocessed:
            status = "unprocessed"
        elif pending[page]:
            status = "pending_review"
        else:
            unavailable.append(page)
            status = "no_extracted_text"
        if view == "overview":
            passages = toc_by_page[page] + passages
        pages.append(PageSummary(page, status, chapter, len(entries) + table_counts[page],
                                 passages, pending[page], labels))

    sections = _section_outlines(pages, table_labels)
    if visible_toc and view == "overview":
        sections.insert(0, dict(title="문서 목차", first_page=visible_toc[0].pdf_page,
                                last_page=visible_toc[-1].pdf_page, passage_refs=[p.ref for p in visible_toc],
                                toc_count=len(toc), toc_folded=folded))
    status = ("coverage_unknown" if document.page_count is None else
              "complete" if len(examined) == count and not pending and not unprocessed else
              "partial" if examined else "insufficient_evidence")
    return DocumentSummary(doc.document_id, doc.document_version, document.title, document.page_count,
                           examined, unavailable, pages, sections, _themes(pages, table_labels), status,
                           sorted(pending), sorted(unprocessed), view, source, folded, len(toc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True, help="가공 데이터의 원본 PDF")
    args = parser.parse_args(argv)
    import pymupdf

    with args.pdf.open("rb") as stream:
        version = hashlib.file_digest(stream, "sha256").hexdigest()
    blocks = load_block_lookup(args.blocks)
    ids = {block["doc_id"] for block in blocks.values() if block["version_sha256"] == version}
    if len(ids) != 1:
        parser.error("원본 PDF와 추출 블록의 문서 ID 및 버전을 확인하세요.")
    with pymupdf.open(args.pdf) as pdf:
        source = SummaryDocument(DocumentRef(ids.pop(), version), args.pdf.name, pdf.page_count)
    result = summarize_document(source, blocks)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    return int(result.status == "insufficient_evidence")


if __name__ == "__main__":
    raise SystemExit(main())
