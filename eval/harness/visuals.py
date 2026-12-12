"""자료함에서 시각 요소의 텍스트를 저장하고, 문서와 PDF 쪽이 같은 근거만 채점한다."""
from __future__ import annotations

from collections import defaultdict

from .common import norm, term_groups
from .stats import rate


def _block_text(value) -> str:
    if isinstance(value, dict):
        value = value.get("text")
    if not isinstance(value, str) or not value.strip(" |\t\r\n"):
        return ""
    text = value.strip()
    return "" if text == "[그림 메타데이터]" else text


def visual_targets(docs: dict, figures: list[dict]) -> dict:
    """한 쪽에 여러 유형이나 라벨이 있어도 블록 생성 여부는 한 번만 센다."""
    targets = {}

    def target(doc, page):
        if doc not in docs or type(page) is not int or page < 1:
            raise ValueError(f"시각 요소의 문서와 PDF 쪽 번호를 확인하세요: {doc}, {page}")
        return targets.setdefault((doc, page), {"types": set(), "keywords": [], "entities": []})

    for doc, entry in docs.items():
        for kind, pages in (entry.get("visual_type_pages") or {}).items():
            for page in pages:
                target(doc, page)["types"].add(kind)
        for page in entry.get("scan_pages") or []:
            target(doc, page)["types"].add("scan")
    for row in figures:
        item = target(row.get("doc"), row.get("page"))
        item["types"].add(row.get("visual_type") or row.get("kind") or "figure")
        for key in ("keywords", "entities"):
            groups = row.get(key) or row.get(f"expected_{key}")
            if key == "keywords" and not groups:
                groups = row.get("terms")
            item[key].extend(term_groups(groups))
    return targets


def visual_blocks(demo) -> list[dict]:
    """본문과 빈 그림 표시를 제외하고 원본 블록, 그림 관찰값, 표 청크를 쪽별로 보존한다."""
    blocks = []
    seen = set()

    def add(page, kind, text):
        text = _block_text(text)
        if page and text and (page, kind, text) not in seen:
            seen.add((page, kind, text))
            blocks.append(dict(page=page, kind=kind, text=text))

    for block in getattr(demo, "blocks", {}).values():
        kind = block.get("kind")
        method = block.get("extraction_method") or ""
        if kind in ("table", "figure", "region", "chart", "diagram", "picture", "ocr", "ocr_text"):
            add(block["pdf_page"], kind, block.get("text"))
        elif method == "selection_and_supplement":
            add(block["pdf_page"], "region", block.get("text"))
        elif "ocr" in method or block.get("text_origin") == "ocr":
            add(block["pdf_page"], "ocr", block.get("text"))

    for chunk in demo.chunks:
        pages = chunk.get("pdf_pages") or []
        if len(pages) != 1:
            # 여러 쪽을 이은 청크는 위의 원본 블록과 셀의 쪽 번호를 쓴다.
            continue
        page = pages[0]
        figure = chunk.get("figure_context")
        if figure is not None:
            for value in (chunk.get("text"), chunk.get("search_text"), figure.get("caption"),
                          figure.get("description"), *(figure.get("observations") or [])):
                add(page, "figure", value)
        elif chunk.get("table_context"):
            add(page, "table", chunk.get("text"))
        elif chunk.get("region_context"):
            add(page, "region", chunk.get("text"))
        elif chunk.get("text_origin") == "ocr" or "ocr" in (chunk.get("extraction_method") or ""):
            add(page, "ocr", chunk.get("text"))
    return blocks


def result_pages(dumps: dict) -> set[tuple[str, int]]:
    """빈 결과도 쪽 번호가 있으면 채점한다. 목록의 전체 쪽 수로 실행 범위를 추정하지 않는다."""
    pages = set()
    for doc, dump in dumps.items():
        numbers = set(dump.get("result_pages") or [])
        numbers.update(int(page) for page in dump.get("page_text") or {})
        for field in ("visual_blocks", "cells"):
            numbers.update(row["page"] for row in dump.get(field) or [] if row.get("page"))
        for chunk in dump.get("chunks") or []:
            numbers.update(chunk.get("pages") or [])
        pages.update((doc, page) for page in numbers)
    return pages


def score_visuals(targets: dict, dumps: dict) -> dict:
    pages = result_pages(dumps)
    texts = defaultdict(list)
    for doc, dump in dumps.items():
        for block in dump.get("visual_blocks") or []:
            text = _block_text(block.get("text"))
            if text:
                texts[doc, block["page"]].append(norm(text))
        for cell in dump.get("cells") or []:
            if cell.get("value") is not None and _block_text(str(cell["value"])):
                parts = [*(cell.get("row") or []), *(cell.get("col") or []), cell["value"]]
                texts[doc, cell["page"]].extend(norm(str(part)) for part in parts)

    hits = {"keywords": [], "entities": []}
    covered = []
    by_type = defaultdict(list)
    missing_by_type = defaultdict(int)
    missing = []
    failed = []
    for (doc, page), target in targets.items():
        if (doc, page) not in pages:
            missing.append(dict(doc=doc, page=page))
            for kind in target["types"]:
                missing_by_type[kind] += 1
            continue
        blocks = texts[doc, page]
        covered.append(bool(blocks))
        if not blocks:
            failed.append(dict(doc=doc, page=page))
        for kind in target["types"]:
            by_type[kind].append(bool(blocks))
        for key in hits:
            for group in target[key]:
                hits[key].append(any(norm(term) in text for term in group for text in blocks))

    return dict(n=len(covered), missing_count=len(missing), missing_pages=missing,
                missing_doc_ids=sorted({row["doc"] for row in missing if row["doc"] not in dumps}),
                failure_count=len(failed), block_coverage=rate(covered, bool), failure_rate=rate(covered, lambda ok: not ok),
                failed_pages=failed, keyword_coverage=rate(hits["keywords"], bool),
                entity_coverage=rate(hits["entities"], bool),
                by_type={kind: dict(n=len(by_type[kind]), missing_count=missing_by_type[kind],
                                    block_coverage=rate(by_type[kind], bool))
                         for kind in sorted(by_type.keys() | missing_by_type.keys())})
