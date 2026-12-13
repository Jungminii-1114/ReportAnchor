"""
N-02: 검색 후보의 원문을 조회하고 고정 길이 문맥을 EvidenceBundle로 반환한다.

검색·생성·사실 검증을 하지 않는다. 원문 저장 순서를 유지하며, 같은 문서/버전/
페이지에서 청크별 문맥을 독립적으로 보존한다. 후보 원문은 예산 때문에 일부만 잘라내지 않는다.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from rag.contracts import (
    ContextExpansionConfig, ContextSpan, DocumentRef, EvidenceBundle, EvidenceItem,
    NodeResult, RetrievalCandidate, RetrievalCandidates, SourceSpan, StepDiagnostic, FailedItem,
    TABLE_FIGURE_LAYER, is_search_only, is_table_figure_layer,
)


class SourceContextError(ValueError):
    def __init__(self, code: str, reason: str, *, fatal: bool = False):
        super().__init__(reason)
        self.code = code
        self.fatal = fatal


def build_chunk_lookup(chunks: list[dict]) -> dict[str, dict]:
    lookup = {}
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("유효한 chunk_id가 필요합니다.")
        if chunk_id in lookup:
            raise ValueError(f"중복된 chunk_id: {chunk_id}")
        lookup[chunk_id] = chunk
    return lookup


def lookup_chunk(chunk_id: str, chunk_lookup: Mapping[str, dict]) -> dict:
    chunk = chunk_lookup.get(chunk_id)
    if chunk is None:
        raise SourceContextError("CHUNK_NOT_FOUND", "검색 후보의 원문 청크가 없습니다.")
    return chunk


def get_source_for_candidate(candidate: RetrievalCandidate, chunk_lookup: Mapping[str, dict]) -> dict:
    chunk = lookup_chunk(candidate.chunk_id, chunk_lookup)
    if chunk.get("chunk_id") != candidate.chunk_id:
        raise SourceContextError("CHUNK_ID_MISMATCH", "청크 조회표의 ID가 일치하지 않습니다.", fatal=True)
    if (chunk.get("doc_id"), chunk.get("version_sha256")) != (
            candidate.document_id, candidate.document_version):
        raise SourceContextError("DOCUMENT_VERSION_MISMATCH", "검색 후보와 원문의 문서·버전이 다릅니다.", fatal=True)
    return chunk


def load_block_lookup(path: Path) -> dict[str, dict]:
    lookup = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            block = json.loads(line)
            if not isinstance(block, dict):
                raise ValueError("블록 행은 JSON 객체여야 합니다.")
            block_id = block.get("block_id")
            if not isinstance(block_id, str) or not block_id.strip():
                raise ValueError("유효한 block_id가 필요합니다.")
            if block_id in lookup:
                raise ValueError(f"중복된 block_id: {block_id}")
            lookup[block_id] = block
    return lookup


def group_blocks_by_page(block_lookup: Mapping[str, dict]) -> dict[tuple[str, str, int], list[dict]]:
    """block_index로 재정렬하지 않고 JSONL에서 읽은 순서를 유지한다."""
    pages = {}
    for key, block in block_lookup.items():
        if key != block.get("block_id"):
            raise SourceContextError("BLOCK_ID_MISMATCH", "블록 조회표의 ID가 일치하지 않습니다.", fatal=True)
        identity = (block["doc_id"], block["version_sha256"], block["pdf_page"])
        if type(identity[2]) is not int or identity[2] < 1:
            raise SourceContextError("INVALID_PAGE", "원문 페이지가 올바르지 않습니다.", fatal=True)
        pages.setdefault(identity, []).append(block)
    return pages


def _locator(block: dict, page: int) -> dict:
    locator = block.get("source_locator")
    if (not isinstance(locator, dict) or locator.get("type") != "pdf_page_bbox"
            or type(locator.get("pdf_page")) is not int or locator["pdf_page"] != page
            or locator.get("units") != "pt"
            or locator.get("coordinate_space") != "pymupdf_unrotated_page"):
        raise SourceContextError("INVALID_SOURCE_LOCATOR", "원문 위치 참조가 올바르지 않습니다.", fatal=True)
    bbox = locator.get("bbox")
    if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in bbox)
            or not bbox[0] < bbox[2] or not bbox[1] < bbox[3]):
        raise SourceContextError("INVALID_SOURCE_LOCATOR", "원문 좌표가 올바르지 않습니다.", fatal=True)
    return deepcopy(locator)


def _source_span(block: dict, start: int, end: int) -> SourceSpan:
    text = block.get("text")
    if (not isinstance(text, str) or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(text)):
        raise SourceContextError("INVALID_SOURCE_SPAN", "원문 문자 구간이 올바르지 않습니다.", fatal=True)
    page = block["pdf_page"]
    return SourceSpan(block["block_id"], page, start, end, text[start:end], _locator(block, page),
                      block.get("extraction_method", "unknown"), block.get("verification_status", "unverified"))


def _anchor_spans(chunk: dict, blocks: Mapping[str, dict]) -> list[SourceSpan]:
    spans = chunk.get("source_spans")
    if not isinstance(spans, list) or not spans:
        raise SourceContextError("INVALID_SOURCE_SPAN", "청크에 원문 구간 참조가 없습니다.", fatal=True)
    result = []
    for span in spans:
        block = blocks.get(span["block_id"])
        if block is None:
            raise SourceContextError("BLOCK_NOT_FOUND", "참조된 원본 블록이 없습니다.")
        if (block.get("doc_id"), block.get("version_sha256")) != (
                chunk.get("doc_id"), chunk.get("version_sha256")):
            raise SourceContextError("DOCUMENT_VERSION_MISMATCH", "청크와 원본 블록의 문서·버전이 다릅니다.", fatal=True)
        if type(span.get("pdf_page")) is not int or block["pdf_page"] != span["pdf_page"]:
            raise SourceContextError("SOURCE_PAGE_MISMATCH", "청크와 원본 블록의 페이지가 다릅니다.", fatal=True)
        canonical = _source_span(block, span["start_char"], span["end_char"])
        if span.get("source_locator") != canonical.source_locator:
            raise SourceContextError("SOURCE_LOCATOR_MISMATCH", "청크와 원본 블록의 위치 참조가 다릅니다.", fatal=True)
        result.append(canonical)
    pages = chunk.get("pdf_pages")
    if (not isinstance(pages, list) or any(type(p) is not int for p in pages)
            or pages != sorted(set(s.pdf_page for s in result))):
        raise SourceContextError("SOURCE_PAGE_MISMATCH", "청크의 페이지 목록과 원문 구간이 다릅니다.", fatal=True)
    return result


def reconstruct_chunk_text(source_chunk: dict, block_lookup: Mapping[str, dict]) -> str:
    return "\n".join(span.text for span in _anchor_spans(source_chunk, block_lookup))


def anchored_table_cells(chunk: dict, blocks: Mapping[str, dict]) -> list[dict]:
    """Resolve NW cell ranges to exact stored extraction text within the same table block."""
    if chunk.get("source_span_layout") != "contiguous_original_window" or len(chunk["source_spans"]) != 1:
        return []
    window, = chunk["source_spans"]
    block = blocks[window["block_id"]]

    def resolve(cell):
        ref = cell.get("source_span", {})
        if (ref.get("block_id"), ref.get("pdf_page"), ref.get("source_locator")) != (
                block["block_id"], block["pdf_page"], block["source_locator"]):
            return None
        start, end = ref.get("start_char"), ref.get("end_char")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(block["text"]):
            return None
        span = _source_span(block, start, end)
        return span if "\n" not in span.text and span.text.strip() else None

    accepted = []
    for fact in (chunk.get("table_context") or {}).get("cells", []):
        value = resolve(fact["source_cell"])
        if (value is None or not window["start_char"] <= value.start_char < value.end_char <= window["end_char"]
                or value.text.strip() != fact.get("value")):
            continue
        rows = [resolve(cell) for cell in fact["row_header_sources"]]
        columns = [resolve(cell) for cell in fact["column_header_sources"]]
        if rows and columns and all([*rows, *columns]):
            entry = dict(value=value, row_headers=rows, column_headers=columns)
            if (unit := _cell_unit(fact, chunk, blocks)) is not None:
                entry.update(unit=unit, unit_label=fact["unit"])
            accepted.append(entry)
    return accepted


def _cell_unit(fact: dict, chunk: dict, blocks: Mapping[str, dict]) -> SourceSpan | None:
    """NW 셀 단위(table-context/5의 cells[].unit)를 원문 위치 하나로 다시 확인한다(이슈 #34).

    단위 상태가 anchored이고, 출처 문자열이 같은 문서·쪽의 원래 블록에서 정확히 한 번 나오며 단위를 포함할
    때만 쓴다. 단위가 섞인 표(인원 `명`, 비율 `%`, 금액 `백만원`)에서 표 전체 단위 대신 이 칸의 단위를 쓴다.
    """
    label, source = fact.get("unit"), fact.get("unit_source")
    if ((fact.get("unit_status") or {}).get("status") != "anchored" or not isinstance(label, str)
            or not label.strip() or not isinstance(source, dict)):
        return None
    span = source.get("source_span") or {}
    block = blocks.get(span.get("block_id"))
    text = source.get("text")
    start, end = span.get("start_char"), span.get("end_char")
    if (block is None or is_search_only(block) or not isinstance(text, str) or label not in text or "\n" in text
            or (block.get("doc_id"), block.get("version_sha256")) != (chunk.get("doc_id"), chunk.get("version_sha256"))
            or block.get("pdf_page") not in (chunk.get("pdf_pages") or [])
            or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(block.get("text") or "")
            or block["text"][start:end] != text or block["text"].count(text) != 1):
        return None
    return _source_span(block, start, end)


def anchored_table_unit(chunk: dict, blocks: Mapping[str, dict]) -> SourceSpan | None:
    """Resolve the table's unit label (e.g. ``(단위 : 백만원)``) to one exact range on the same page."""
    context = chunk.get("table_context") or {}
    source, unit = context.get("unit_source"), context.get("unit")
    if not isinstance(source, dict) or not isinstance(unit, str) or not unit.strip():
        return None
    block, label = blocks.get(source.get("block_id")), source.get("text")
    if (block is None or is_search_only(block) or not isinstance(label, str)
            or unit not in label or not isinstance(block.get("text"), str)
            or (block.get("doc_id"), block.get("version_sha256")) != (chunk.get("doc_id"), chunk.get("version_sha256"))
            or block.get("pdf_page") not in (chunk.get("pdf_pages") or [])):
        return None
    label = label.strip()
    if not label or "\n" in label or block["text"].count(label) != 1:
        return None
    start = block["text"].index(label)
    return _source_span(block, start, start + len(label))


@dataclass
class _Page:
    key: tuple[str, str, int]
    blocks: list[dict]
    text: str
    offsets: dict[str, tuple[int, int]]

    @classmethod
    def build(cls, key, blocks):
        kept, parts, offsets, cursor = [], [], {}, 0
        for block in blocks:
            text = block.get("text")
            if not isinstance(text, str):
                raise SourceContextError("INVALID_BLOCK", "원본 블록 텍스트가 올바르지 않습니다.", fatal=True)
            if not text:
                continue
            _locator(block, key[2])
            if parts:
                cursor += 1  # 블록 사이 줄바꿈
            offsets[block["block_id"]] = (cursor, cursor + len(text))
            kept.append(block)
            parts.append(text)
            cursor += len(text)
        return cls(key, kept, "\n".join(parts), offsets)

    def spans(self, start: int, end: int) -> list[SourceSpan]:
        result = []
        for block in self.blocks:
            left, right = self.offsets[block["block_id"]]
            a, b = max(start, left), min(end, right)
            if a < b:
                result.append(_source_span(block, a - left, b - left))
        return result











def _failed(code: str, reason: str, diagnostics=None):
    return NodeResult(status="error", data=None, diagnostics={
        **(diagnostics or {}),
        "get_source_context": StepDiagnostic("failed", code, reason, False),
    }, outcome=None)


def _source_ref(span: SourceSpan, block: dict) -> dict:
    ref = dict(block_id=span.block_id, start_offset=span.start_char,
               end_offset=span.end_char, source_locator=deepcopy(span.source_locator),
               extraction_method=span.extraction_method, verification_status=span.verification_status)
    if is_table_figure_layer(block):
        ref["layer"] = TABLE_FIGURE_LAYER
    if is_search_only(block):
        ref["search_only"] = True
    return ref


def _join_context(pages: list[list[SourceSpan]], blocks: Mapping[str, dict]) -> tuple[str, list[ContextSpan]]:
    parts = []
    spans = []
    offset = 0
    for page in pages:
        if parts:
            parts.append("\n\n")
            offset += 2
        for index, span in enumerate(page):
            if index:
                parts.append("\n")
                offset += 1
            end = offset + len(span.text)
            spans.append(ContextSpan(span.block_id, offset, end, span.start_char,
                                     deepcopy(span.source_locator), len(blocks[span.block_id]["text"])))
            parts.append(span.text)
            offset = end
    return "".join(parts), spans


def render_table_facts(facts: list[dict], blocks: Mapping[str, dict],
                       unit: SourceSpan | None = None) -> tuple[str, list[ContextSpan], list[dict]]:
    """Render each anchored cell as ``열 머리 / 행 이름: 값`` with one source span per stored cell.

    Separators are context-only text; every header and value segment maps back to its own
    extraction range, so readers see the unit and label while anchors stay on the cell.
    """
    parts, spans, positions, offset = [], [], [], 0

    def put(text):
        nonlocal offset
        parts.append(text)
        offset += len(text)

    def cell(span):
        start = offset
        spans.append(ContextSpan(span.block_id, start, start + len(span.text), span.start_char,
                                 deepcopy(span.source_locator), len(blocks[span.block_id]["text"])))
        put(span.text)
        return [start, offset]

    unit_range = cell(unit) if unit is not None else None
    for fact in facts:
        if parts:
            put("\n")
        columns, rows = [], []
        for index, span in enumerate(fact["column_headers"]):
            if index:
                put(" / ")
            columns.append(cell(span))
        for span in fact["row_headers"]:
            put(" / ")
            rows.append(cell(span))
        put(": ")
        value = cell(fact["value"])
        if fact.get("unit") is not None:
            # 셀 단위가 확인되면 이 칸에만 붙여 보여 주고, 표 전체 단위 대신 쓴다.
            put(" [")
            cell_unit = cell(fact["unit"])
            put("]")
            positions.append(dict(value=value, row_headers=rows, column_headers=columns, unit=cell_unit,
                                  unit_label=fact["unit_label"]))
            continue
        positions.append(dict(value=value, row_headers=rows, column_headers=columns, unit=unit_range))
    return "".join(parts), spans, positions


def get_source_context(
    retrieval: RetrievalCandidates,
    chunk_lookup: Mapping[str, dict],
    block_lookup: Mapping[str, dict],
    *,
    document_scope: list[DocumentRef],
    config: ContextExpansionConfig | None = None,
    context_profile_ref: str | None = None,
    human_approvals: Mapping[str, dict] | None = None,
    page_block_cache: dict | None = None,
) -> NodeResult[EvidenceBundle]:
    """One retrieval chunk produces one evidence item; overlapping items stay separate."""
    diagnostics = {}
    try:
        config = ContextExpansionConfig() if config is None else config
        if not isinstance(config, ContextExpansionConfig):
            raise ValueError('잘못된 문맥 설정입니다.')
        config.__post_init__()
        if (not isinstance(retrieval, RetrievalCandidates)
                or not isinstance(retrieval.request_ref, str) or not retrieval.request_ref.strip()
                or not isinstance(retrieval.candidates, list)):
            raise ValueError('검색 후보 형식이 올바르지 않습니다.')
        if not isinstance(chunk_lookup, Mapping) or not isinstance(block_lookup, Mapping):
            raise ValueError('청크·블록 조회표가 필요합니다.')
        if not isinstance(document_scope, list) or any(not isinstance(d, DocumentRef) for d in document_scope):
            raise ValueError('문서 범위 형식이 올바르지 않습니다.')
        for document in document_scope:
            document.__post_init__()
        allowed = {(d.document_id, d.document_version) for d in document_scope}
        identities = {}
        for candidate in retrieval.candidates:
            if not isinstance(candidate, RetrievalCandidate):
                raise ValueError('검색 후보 형식이 올바르지 않습니다.')
            candidate.__post_init__()
            identity = candidate.document_id, candidate.document_version
            if identity not in allowed:
                return _failed('DOCUMENT_SCOPE_MISMATCH', '허용되지 않은 문서·버전의 후보입니다.')
            if candidate.chunk_id in identities and identities[candidate.chunk_id] != identity:
                return _failed('CONFLICTING_CANDIDATE_REFERENCE', '같은 청크 ID가 서로 다른 문서·버전을 가리킵니다.')
            identities[candidate.chunk_id] = identity
        if context_profile_ref is None:
            digest = hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()[:16]
            context_profile_ref = 'fixed-page-window-v2:' + digest
        if not isinstance(context_profile_ref, str) or not context_profile_ref.strip():
            raise ValueError('문맥 설정 참조가 필요합니다.')
        if not retrieval.candidates:
            return NodeResult('success', EvidenceBundle(retrieval.request_ref, [], context_profile_ref), {}, None)
        grouped = page_block_cache.get(id(block_lookup)) if page_block_cache is not None else None
        if grouped is None:
            grouped = group_blocks_by_page(block_lookup)
            if page_block_cache is not None:
                page_block_cache[id(block_lookup)] = grouped
    except SourceContextError as error:
        return _failed(error.code, str(error))
    except (ValueError, TypeError, KeyError, AttributeError):
        return _failed('INVALID_SOURCE_CONTEXT_INPUT', '입력·설정·원문 조회표를 확인하세요.')

    diagnostics['validate_source_context_input'] = StepDiagnostic('success')
    items, failed_items, excluded, seen, pages = [], [], [], set(), {}
    used_chars, duplicates = 0, 0
    for candidate in sorted(retrieval.candidates, key=lambda c: c.rank):
        if candidate.chunk_id in seen:
            duplicates += 1
            continue
        seen.add(candidate.chunk_id)
        try:
            chunk = get_source_for_candidate(candidate, chunk_lookup)
            spans = _anchor_spans(chunk, block_lookup)
            if '\n'.join(s.text for s in spans) != chunk.get('text'):
                raise SourceContextError('RECONSTRUCTION_MISMATCH', '청크와 원본 블록 구간이 다릅니다.', fatal=True)
            review_required = chunk.get("review_required", False)
            if type(review_required) is not bool:
                raise ValueError("검토 필요 표시는 bool이어야 합니다.")
            anchor_blocks = [block_lookup[span.block_id] for span in spans]
            search_only = is_search_only(chunk) or any(is_search_only(block) for block in anchor_blocks)
            review_required |= search_only or any(block.get("review_required", False) for block in anchor_blocks)
            by_page = {}
            for span in spans:
                by_page.setdefault(span.pdf_page, []).append(span)
            approval = (human_approvals or {}).get(candidate.chunk_id) if review_required and not search_only else None
            if approval:
                review_required = False
            facts = anchored_table_cells(chunk, block_lookup) if not search_only else []
            cell_ranges = None
            if approval or facts or search_only:
                expansions, truncated = [], False
                context_text, context_spans = _join_context(list(by_page.values()), block_lookup)
                if facts:
                    fact_text, positioned, ranges = render_table_facts(
                        facts, block_lookup, anchored_table_unit(chunk, block_lookup))
                    if used_chars + len(fact_text) <= config.max_total_chars:
                        context_text, context_spans, cell_ranges = fact_text, positioned, ranges
            else:
                expanded, expansions, truncated = [], [], False
                for page_number, anchors in by_page.items():
                    key = candidate.document_id, candidate.document_version, page_number
                    table_figure_anchors = frozenset(
                        span.block_id for span in anchors if is_table_figure_layer(block_lookup[span.block_id]))
                    cache_key = (*key, review_required, table_figure_anchors)
                    if cache_key not in pages:
                        page_blocks = [
                            block for block in grouped.get(key, [])
                            if not is_search_only(block)
                            and (not is_table_figure_layer(block) or block["block_id"] in table_figure_anchors)
                            and (review_required or not block.get("review_required", False))
                        ]
                        pages[cache_key] = _Page.build(key, page_blocks)
                    page = pages[cache_key]
                    start = page.offsets[anchors[0].block_id][0] + anchors[0].start_char
                    end = page.offsets[anchors[-1].block_id][0] + anchors[-1].end_char
                    anchor = '\n'.join(s.text for s in anchors)
                    if page.text[start:end] != anchor:
                        raise SourceContextError('NONCONTIGUOUS_SOURCE_SPANS', '원문 구간이 연속적이지 않습니다.', fatal=True)
                    left, right = max(0, start - config.before_chars), min(len(page.text), end + config.after_chars)
                    expanded.append(page.spans(left, right))
                    expansions.extend(page.spans(left, start))
                    expansions.extend(page.spans(end, right))
                    truncated |= left != start - config.before_chars or right != end + config.after_chars
                context_text, context_spans = _join_context(expanded, block_lookup)
            if used_chars + len(context_text) > config.max_total_chars:
                context_text, context_spans = _join_context(list(by_page.values()), block_lookup)
                expansions = []
                truncated = True
            if used_chars + len(context_text) > config.max_total_chars:
                # 한도를 넘는 후보만 뺀다. 뒤에 오는 짧은 근거(마감일·한도 금액 등)는 남은 한도 안에서 계속 넣는다.
                excluded.append(candidate.chunk_id)
                continue
            table_context = chunk.get("table_context")
            if table_context is not None and not isinstance(table_context, dict):
                raise ValueError("표 문맥은 객체여야 합니다.")
            if table_context:
                # 칸 위치는 N-02가 방금 계산한 값만 쓴다. 저장된 청크에 들어 있는 위치는 버린다.
                table_context = {k: v for k, v in table_context.items() if k != "exact_cell_positions"}
                if cell_ranges is not None:
                    table_context["exact_cell_positions"] = cell_ranges
            items.append(EvidenceItem(candidate.chunk_id, candidate.document_id,
                candidate.document_version, candidate.rank, context_text,
                [_source_ref(span, block_lookup[span.block_id]) for span in spans], truncated, context_spans,
                [_source_ref(span, block_lookup[span.block_id]) for span in expansions],
                deepcopy(table_context), review_required, deepcopy(approval), search_only=search_only))
            used_chars += len(context_text)
        except SourceContextError as error:
            if error.fatal:
                return _failed(error.code, str(error), diagnostics)
            failed_items.append(FailedItem(candidate.chunk_id, error.code, False))
        except (KeyError, TypeError, ValueError, AttributeError):
            return _failed('INVALID_SOURCE_DATA', '원문 데이터의 형식·위치·순서를 확인하세요.', diagnostics)
    diagnostics['resolve_sources'] = StepDiagnostic(
        'failed' if failed_items else 'success',
        error_code='SOURCES_UNAVAILABLE' if failed_items else None,
        reason='일부 원문을 조회하지 못했습니다.' if failed_items else None,
        count=len(items), failed_items=failed_items)
    diagnostics['deduplicate_candidates'] = StepDiagnostic('success', count=duplicates)
    diagnostics['context_budget'] = StepDiagnostic(
        'skipped' if excluded else 'success', count=len(items), excluded_refs=excluded,
        reason='출력 상한으로 낮은 순위 후보를 제외했습니다.' if excluded else None)
    if failed_items and not items:
        return _failed('NO_USABLE_SOURCE_CONTEXT', '반환할 원문 근거를 확보하지 못했습니다.', diagnostics)
    return NodeResult('partial' if failed_items else 'success',
        EvidenceBundle(retrieval.request_ref, items, context_profile_ref), diagnostics, None)


def load_retrieval_result(path: Path) -> RetrievalCandidates:
    """CLI 어댑터: N-01의 success/partial 응답에서 업무 데이터만 읽는다."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("status") not in {"success", "partial"}:
        raise SourceContextError("UPSTREAM_RETRIEVAL_FAILED", "사용 가능한 N-01 검색 결과가 없습니다.")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError("검색 후보 데이터가 필요합니다.")
    return RetrievalCandidates(data["request_ref"], [RetrievalCandidate(**c) for c in data["candidates"]],
                               data["index_refs"], data["strategy_version"])


def main() -> int:
    # 함수형 N-02를 사용할 때에는 BM25·Kiwi를 불러올 필요가 없다.
    from rag.retrieval.bm25 import load_chunks
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--blocks", type=Path, required=True)
    parser.add_argument("--retrieval-result", type=Path)
    parser.add_argument("--chunk-id", help="검색 결과 파일 없이 한 청크로 확인")
    parser.add_argument("--before-chars", type=int, default=200)
    parser.add_argument("--after-chars", type=int, default=200)
    parser.add_argument("--max-total-chars", type=int, default=12000)
    parser.add_argument("--scope", nargs=2, action="append", metavar=("DOCUMENT_ID", "VERSION"),
                        help="허용 문서·버전 쌍. 반복 지정 가능. 생략하면 로컬 청크 파일의 범위 사용")
    args = parser.parse_args()
    try:
        config = ContextExpansionConfig(args.before_chars, args.after_chars, args.max_total_chars)
        chunks = load_chunks(args.chunks.expanduser().resolve())
        lookup = build_chunk_lookup(chunks)
        blocks = load_block_lookup(args.blocks.expanduser().resolve())
        if bool(args.retrieval_result) == bool(args.chunk_id):
            raise ValueError("--retrieval-result와 --chunk-id 중 하나만 지정해야 합니다.")
        if args.chunk_id:
            chunk = lookup_chunk(args.chunk_id, lookup)
            retrieval = RetrievalCandidates("cli_source_context", [RetrievalCandidate(
                args.chunk_id, chunk["doc_id"], chunk["version_sha256"], 1, {})], {}, "source-context-demo")
        else:
            retrieval = load_retrieval_result(args.retrieval_result.expanduser().resolve())
        pairs = args.scope if args.scope is not None else sorted({(c["doc_id"], c["version_sha256"]) for c in chunks})
        scope = [DocumentRef(*pair) for pair in pairs]
        result = get_source_context(retrieval, lookup, blocks, document_scope=scope, config=config)
    except SourceContextError as error:
        result = _failed(error.code, str(error))
    except (ValueError, TypeError, KeyError, OSError):
        result = _failed("INVALID_SOURCE_CONTEXT_INPUT", "입력 파일·설정·참조 형식을 확인해야 합니다.")
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2, allow_nan=False))
    return 2 if result.status == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
