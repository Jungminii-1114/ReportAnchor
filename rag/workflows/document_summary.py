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


def _priority(passage):
    text = passage.text
    if _CATALOG.search(text) or not _TEXT.search(text):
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
    if left >= right or not _TEXT.search(raw[left:right]):
        return None
    # Keep a complete raw line or a short paragraph as a verbatim excerpt.
    if right - left > 320:
        cut = raw.rfind("\n", left + 40, left + 320)
        if cut < 0:
            cut = raw.rfind(" ", left + 40, left + 320)
        right = cut if cut >= 0 else left + 320
    key = block["block_id"]
    return SummaryPassage(f"{key}:{left}:{right}", block["pdf_page"], raw[left:right],
        _kind(raw[left:right], block.get("extraction_method")),
        dict(block_id=key, start_offset=left, end_offset=right, source_locator=block["source_locator"],
             verified_anchor=True, human_reviewed=approved))


def _select(passages, limit):
    accepted = []
    seen = set()
    for passage in sorted(passages, key=lambda item: -_priority(item)):
        normalized = " ".join(passage.text.split())
        if normalized in seen or not _priority(passage):
            continue
        accepted.append(passage)
        if len(accepted) == limit:
            break
        seen.add(normalized)
    return accepted


def _section_outlines(pages):
    grouped = {}
    for page in pages:
        if not page.passages:
            continue
        grouped.setdefault(page.section, []).append(page)
    result = []
    for title, content in grouped.items():
        third = max(1, len(content) // 3)
        # Pick from the beginning, middle and end to cover long chapters.
        windows = [content[:third], content[third:2*third], content[2*third:]]
        evidence = [p for window in windows for p in _select([p for entry in window for p in entry.passages], 1)]
        result.append(dict(title=title, first_page=content[0].pdf_page, last_page=content[-1].pdf_page,
                           passage_refs=[item.ref for item in evidence]))
    return result


def _themes(pages):
    evidence = [passage for page in pages for passage in page.passages]
    budget = [p for p in evidence if p.kind in ("budget", "table")
              and _BUDGET.search(p.text) and (_MONEY.search(p.text) or _TABLE_NUMBERS.search(p.text))]
    plans = [p for p in evidence if p.kind == "plan" and not _MONEY.search(p.text)]
    groups = [("사업 계획", plans), ("예산", budget)]
    sections = {page.pdf_page: page.section for page in pages}
    result = []
    for label, items in groups:
        by_section = defaultdict(list)
        for item in items:
            by_section[sections[item.pdf_page]].append(item)
        # Spread the excerpts across sections before choosing any second excerpt from a section.
        spread = [entry for group in by_section.values() for entry in _select(group, 1)]
        selected = _select(spread, 5)
        selected += _select([item for item in items if item not in selected], 5 - len(selected)) if len(selected) < 5 else []
        result.append(dict(title=label, passage_refs=[item.ref for item in selected]))
    return result


def summarize_document(document: SummaryDocument, blocks, chunks=(), approvals=None):
    """Read every physical page and include only native or explicitly reviewed spans."""
    doc = document.document
    if document.page_count is not None and (type(document.page_count) is not int or document.page_count < 1):
        raise ValueError("PDF의 전체 페이지 수를 확인하세요.")
    pending = Counter()
    by_page = defaultdict(list)
    native_counts = Counter()
    for block in blocks.values():
        if is_table_figure_layer(block) or is_search_only(block):
            continue
        if (block.get("doc_id"), block.get("version_sha256")) != (doc.document_id, doc.document_version):
            continue
        page = block["pdf_page"]
        if document.page_count is not None and page > document.page_count:
            raise ValueError("추출 블록이 PDF 페이지 범위를 벗어났습니다.")
        if block.get("review_required"):
            pending[page] += 1
        elif block["text"].strip():
            by_page[page].append((block, 0, len(block["text"]), False))
            native_counts[page] += 1
    approved_spans = set()
    for chunk in chunks:
        if is_table_figure_layer(chunk) or is_search_only(chunk):
            continue
        if (chunk["doc_id"], chunk["version_sha256"]) != (doc.document_id, doc.document_version):
            continue
        if not chunk.get("review_required") or chunk["chunk_id"] not in (approvals or {}):
            continue
        if chunk.get("source_span_layout") == "contiguous_original_window" and chunk.get("table_context"):
            # An approved NW table window may still be serialized cells, not a readable source excerpt.
            continue
        for span in chunk["source_spans"]:
            key = span["block_id"], span["start_char"], span["end_char"]
            block = blocks[key[0]]
            if (key in approved_spans or not block.get("review_required")
                    or is_table_figure_layer(block) or is_search_only(block)):
                continue
            if ((block["doc_id"], block["version_sha256"], block["pdf_page"])
                    != (doc.document_id, doc.document_version, span["pdf_page"])
                    or not 0 <= key[1] < key[2] <= len(block["text"])):
                raise ValueError("승인한 추출 근거를 원문에 연결할 수 없습니다.")
            page = block["pdf_page"]
            by_page[page].append((block, key[1], key[2], True))
            approved_spans.add(key)
            if key[1:] == (0, len(block["text"])):
                pending[page] -= 1
    chapter = "표지 및 문서 개요"
    examined = []
    unavailable = []
    pages = []
    remaining = document.page_count or max([0, *by_page, *pending])
    for page in range(1, remaining + 1):
        snippets = []
        entries = by_page[page]
        for block, begin, end, approved in entries:
            if excerpt := _passage(block, begin, end, approved=approved):
                snippets.append(excerpt)
        heading = next((p for p in snippets[:4] if _SECTION.fullmatch(p.text) and not _CATALOG.search(p.text)), None)
        if heading:
            chapter = " ".join(heading.text.split())
        if entries:
            examined.append(page)
            status = "native" if native_counts[page] else "reviewed_extraction"
        else:
            unavailable.append(page)
            status = "pending_review" if pending[page] else "no_extracted_text"
        # One leading passage and the best table or budget evidence when present.
        primary = _select([p for p in snippets if p is not heading], 1) or ([heading] if heading else [])
        supplementary = _select([p for p in snippets if p not in primary and p.kind in ("table", "budget")], 1)
        pages.append(PageSummary(page, status, chapter, len(entries), primary + supplementary, pending[page]))
    status = ("coverage_unknown" if document.page_count is None else
              "complete" if not unavailable else "partial" if examined else "insufficient_evidence")
    return DocumentSummary(doc.document_id, doc.document_version, document.title, document.page_count,
                           examined, unavailable, pages, _section_outlines(pages), _themes(pages), status)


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
