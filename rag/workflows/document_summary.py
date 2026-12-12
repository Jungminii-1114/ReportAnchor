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

_SECTION = re.compile(r"^(?:[Ⅰ-Ⅻ]{1,4}|[IVX]{1,5})[.]?\s+[가-힣A-Za-z0-9].{1,64}$|^붙임\s*\d*\s+[가-힣0-9].{1,60}$")
_CATALOG = re.compile(r"목\s*차|[·.]{5,}")
_MONEY = re.compile(r"\d(?:[\d,.]*\d)?\s*(?:백만\s*원|억\s*원|천\s*원|원)(?![0-9A-Za-z])")
_BUDGET = re.compile(r"예산|수지계획|출연금|조달재원|연구직접비|경상운영비|인건비|재정")
_PLAN = re.compile(r"추진|목표|사업내용|주요\s*내용|전략|지원|구축|계획|운영방향|중점")
_LABEL = re.compile(r"^(?:사\s*업\s*명|사\s*업\s*내\s*용|최\s*종\s*목\s*표)\s+")
_TEXT = re.compile(r"[가-힣A-Za-z]{2}")
_NUMBER = re.compile(r"\d[\d,.]*")
_TABLE_NUMBERS = re.compile(r"(?:\s+[△▲-]?[\d,]+(?:\.\d+)?){3,}\s*$")
_TABLE_LABEL = re.compile(r"구\s*분|증\s*감|총\s*계|합\s*계|[’'‘]?\d{2,4}년")
# Footnotes, source notes and running page numbers are not summary content.
_NOTE = re.compile(r"^\s*(?:[*※]|(?:주|출처|자료)\s*[:)）]|-\s*\d{1,4}\s*-\s*$)")
# A table-of-contents line: a heading followed by a dot leader and usually a page number.
_TOC_ENTRY = re.compile(r"^\s*(\S.*?\S)\s*[·.…]{5,}")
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


def split_summary_and_amounts(question: str) -> tuple[str, str] | None:
    """Recognize a summary followed by a separately requested pair of annual totals."""
    from rag.nodes._table_evidence import _SUMMARY_AND_AMOUNTS
    match = _SUMMARY_AND_AMOUNTS.fullmatch(question.strip())
    if not match or match[3] == match[4]:
        return None
    summary, metric, first, second = match.groups()
    return summary.removesuffix("하고"), f"{first}년 {metric} 총액과 {second}년 {metric} 총액을 각각 알려줘."


def _kind(text, source_method):
    if source_method in ("docling_table", "vlm_table") or (
        _TABLE_LABEL.search(text) and len(_NUMBER.findall(text)) >= 3
    ):
        return "table"
    if _MONEY.search(text) or _BUDGET.search(text):
        return "budget"
    return "plan" if _PLAN.search(text) else "text"


def _repetitive(text):
    """Cover pages often repeat one token as a background pattern (e.g. "2025 2025 2025 ...")."""
    tokens = text.split()
    return len(tokens) >= 6 and len(set(tokens)) <= len(tokens) // 3


def _priority(passage, *, table_figure=False):
    text = passage.text
    if _CATALOG.search(text) or (not table_figure and not _TEXT.search(text)):
        return 0
    if passage.kind == "toc" or _NOTE.match(text) or _repetitive(text):
        return 0
    score = 2 if len(text) >= 25 else 1
    if _SECTION.fullmatch(text) or _LABEL.match(text):
        score += 6
    if _PLAN.search(text):
        score += 3
    if "총예산" in "".join(text.split()) and _MONEY.search(text):
        score += 9
    if passage.kind in ("table", "budget") and (_MONEY.search(text) or len(_NUMBER.findall(text)) >= 3):
        score += 4
    if "합계" in "".join(text.split()) or "총괄" in text:
        score += 2
    return score


def _passage(block, begin, end, *, approved=False):
    raw = block["text"]
    segment = raw[begin:end]
    left = begin + len(segment) - len(segment.lstrip())
    right = begin + len(segment.rstrip())
    table_figure = is_table_figure_layer(block)
    if left >= right or (not table_figure and not _TEXT.search(raw[left:right])):
        return None
    # Keep a complete raw line or a short paragraph as a verbatim excerpt.
    if right - left > 320:
        cut = raw.rfind("\n", left + 40, left + 320)
        if cut < 0:
            cut = raw.rfind(" ", left + 40, left + 320)
        right = cut if cut >= 0 else left + 320
    key = block["block_id"]
    return SummaryPassage(f"{key}:{left}:{right}", block["pdf_page"], raw[left:right],
        block["kind"] if table_figure else _kind(raw[left:right], block.get("extraction_method")),
        dict(block_id=key, start_offset=left, end_offset=right, source_locator=block["source_locator"],
             verified_anchor=True, human_reviewed=approved))


def _toc_passages(entries):
    """Verbatim headings from a page that lists at least three dot-leader entries."""
    found = []
    for block, begin, end, approved in entries:
        if begin or end != len(block["text"]) or is_table_figure_layer(block):
            continue
        match = _TOC_ENTRY.match(block["text"])
        if not match or not _TEXT.search(match[1]):
            continue
        left, right = match.span(1)
        found.append(SummaryPassage(f'{block["block_id"]}:{left}:{right}', block["pdf_page"], match[1], "toc",
                                    dict(block_id=block["block_id"], start_offset=left, end_offset=right,
                                         source_locator=block["source_locator"], verified_anchor=True,
                                         human_reviewed=approved)))
    return found if len(found) >= _TOC_MIN_ENTRIES else []


def _select(passages, limit, *, table_block_ids=()):
    accepted = []
    seen = set()
    ranked = [(_priority(p, table_figure=p.source_ref["block_id"] in table_block_ids), p) for p in passages]
    for score, passage in sorted(ranked, key=lambda item: -item[0]):
        normalized = " ".join(passage.text.split())
        if normalized in seen or not score:
            continue
        accepted.append(passage)
        if len(accepted) == limit:
            break
        seen.add(normalized)
    return accepted


def _with_table_labels(passages, table_labels):
    excerpts = []
    for passage in passages:
        excerpts.extend(table_labels.get(passage.source_ref["block_id"], ()))
        excerpts.append(passage)
    return excerpts


def _section_outlines(pages, table_labels):
    grouped = {}
    for page in pages:
        if not page.passages:
            continue
        grouped.setdefault(page.section, []).append(page)
    result = []
    toc = [p for page in pages for p in page.passages if p.kind == "toc"][:_TOC_LIMIT]
    if toc:
        result.append(dict(title="문서 목차", first_page=toc[0].pdf_page, last_page=toc[-1].pdf_page,
                           passage_refs=[item.ref for item in toc]))
    for title, content in grouped.items():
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
            evidence.extend(_select(body, 1))
            evidence.extend(_with_table_labels(_select(tables, 1, table_block_ids=table_labels), table_labels))
        if not evidence:
            continue
        result.append(dict(title=title, first_page=content[0].pdf_page, last_page=content[-1].pdf_page,
                           passage_refs=[item.ref for item in evidence]))
    return result


def _themes(pages, table_labels):
    evidence = [passage for page in pages for passage in page.passages if passage.kind != "toc"]
    budget = []
    for passage in evidence:
        labels = table_labels.get(passage.source_ref["block_id"])
        if labels is not None:
            if _NUMBER.search(passage.text) and any(_BUDGET.search(p.text) for p in (passage, *labels)):
                budget.append(passage)
        elif (passage.kind in ("budget", "table") and _BUDGET.search(passage.text)
              and (_MONEY.search(passage.text) or _TABLE_NUMBERS.search(passage.text))):
            budget.append(passage)
    plans = [p for p in evidence if p.kind == "plan" and not _MONEY.search(p.text)]
    groups = [("사업 계획", plans), ("예산", budget)]
    sections = {page.pdf_page: page.section for page in pages}
    result = []
    for label, items in groups:
        by_section = defaultdict(list)
        for item in items:
            by_section[sections[item.pdf_page]].append(item)
        # Spread the excerpts across sections before choosing any second excerpt from a section.
        spread = [entry for group in by_section.values() for entry in _select(group, 1, table_block_ids=table_labels)]
        selected = _select(spread, 5, table_block_ids=table_labels)
        if len(selected) < 5:
            selected += _select([item for item in items if item not in selected], 5 - len(selected),
                                table_block_ids=table_labels)
        result.append(dict(title=label, passage_refs=[item.ref for item in _with_table_labels(selected, table_labels)]))
    return result


def include_table_figure_block(block, *, has_native_text: bool) -> bool:
    """Include image tables and tables from pages without readable native text."""
    return (block.get("kind") in ("table", "table_title", "table_unit")
            and not is_search_only(block)
            and (not has_native_text or block.get("extraction_method") == "table_figure:image_model")
            and bool(block["text"].strip()))


def _focus_terms(query):
    """Only explicit focus phrases influence selection. Never use the query as evidence."""
    match = re.search(r"(.{1,180}?)(?:을|를)?\s*(?:중심으로|위주로|(?:세|두|[23])\s*축으로)", query)
    if not match:
        return []
    text = re.split(r"(?:보고서|공고문|문서|계획|자료|목차)(?:을|를|의)\s*", match[1])[-1]
    terms = re.findall(r"[가-힣A-Za-z]{2,}", text.casefold())
    return list(dict.fromkeys(t for t in terms if t not in {"해당", "관련", "대해", "내용", "위한"}))[:12]


def _focused(passages, terms):
    if not terms:
        return None
    candidates = [p for p in passages if p.kind != "toc" and _priority(p)]
    return max((p for p in candidates if any(t in p.text.casefold() for t in terms)),
               key=lambda p: (sum(t in p.text.casefold() for t in terms), _priority(p)), default=None)


def summarize_document(document: SummaryDocument, blocks, chunks=(), approvals=None, *, query=""):
    """Read every physical page for native, OCR, VLM and applicable table spans."""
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
        if is_table_figure_layer(block):
            table_blocks.append(block)
            continue
        page = block["pdf_page"]
        if document.page_count is not None and page > document.page_count:
            raise ValueError("추출 블록이 PDF 페이지 범위를 벗어났습니다.")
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
            by_page[page].extend((block, begin, end, approved) for (begin, end), approved in excerpts.items())
        elif block_id not in serialized_table_blocks or block_id in native_blocks:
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
        if document.page_count is not None and page > document.page_count:
            raise ValueError("추출 블록이 PDF 페이지 범위를 벗어났습니다.")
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
    focus = _focus_terms(query)
    highlighted = []
    chapter = "표지 및 문서 개요"
    examined = []
    unavailable = []
    pages = []
    text_pages = {block["pdf_page"] for block in text_blocks.values()}
    remaining = document.page_count or max([0, *text_pages, *tables_by_page])
    for page in range(1, remaining + 1):
        snippets = []
        entries = by_page[page]
        for block, begin, end, approved in entries:
            if excerpt := _passage(block, begin, end, approved=approved):
                snippets.append(excerpt)
        heading = next((p for p in snippets[:4] if _SECTION.fullmatch(p.text) and not _CATALOG.search(p.text)), None)
        if heading:
            chapter = " ".join(heading.text.split())
        tables = tables_by_page[page]
        if entries or tables:
            examined.append(page)
            status = "native" if page in native_pages else "text_extraction" if entries else "table_extraction"
        else:
            unavailable.append(page)
            status = "no_extracted_text"
        # One leading passage and the best table or budget evidence when present.
        # A repeated chapter title (e.g. a running header) is not page content.
        body = [p for p in snippets if p is not heading and " ".join(p.text.split()) != chapter]
        primary = _select(body, 1) or ([heading] if heading else [])
        supplementary = _select([p for p in snippets if p not in primary and p.kind in ("table", "budget")], 1)
        focus_passage = _focused(body, focus)
        if focus_passage:
            highlighted.append(focus_passage)
            if focus_passage not in primary + supplementary:
                supplementary.append(focus_passage)
        table_excerpts = _with_table_labels(tables, table_labels)
        pages.append(PageSummary(page, status, chapter, len(entries) + table_counts[page],
                                 _toc_passages(entries) + primary + supplementary + table_excerpts))
    status = ("coverage_unknown" if document.page_count is None else
              "complete" if not unavailable else "partial" if examined else "insufficient_evidence")
    sections = _section_outlines(pages, table_labels)
    selected = []
    for term in focus:
        passage = _focused([p for p in highlighted if p not in selected], [term])
        if passage and all(p.text != passage.text for p in selected):
            selected.append(passage)
        if len(selected) == 4:
            break
    if selected:
        sections.insert(0, dict(title="요청 주제와 관련된 원문", first_page=min(p.pdf_page for p in selected),
                                last_page=max(p.pdf_page for p in selected), passage_refs=[p.ref for p in selected]))
    return DocumentSummary(doc.document_id, doc.document_version, document.title, document.page_count,
                           examined, unavailable, pages, sections,
                           _themes(pages, table_labels), status)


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
