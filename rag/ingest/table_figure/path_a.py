"""경로 A: Docling 표 구조 + PyMuPDF 단어·좌표 → table-figure-v1 표 (VLM 호출 0회).

셀 값은 PDF 단어로만 만든다. 그래서 글자 오독이 생기지 않는다.
구조 점검(빠진 단어, 두 셀에 걸친 단어, 겹치는 칸)이 실패하면 `needs_repair=True`를 돌려주고,
호출자가 repair_structure.py로 구조 보정을 요청한다. 대체 결과에서는 시작 칸과 PDF 글자를
보존하고 겹치는 span만 줄인 뒤 검토 표시를 단다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .common import Word, area, center_in, coverage, join_words, norm_number, norm_text, reading_order, round_bbox, union_bbox
from .table_build import empty_table, finalize_table, link_headers, make_cell, mark_review

UNIT_RE = re.compile(r"단위\s*[:：]")
TITLE_HINT_RE = re.compile(r"^\s*(<|〈|\[|【|《|표\s*\d|\d+[.)]|[❍□○◦■▢◇◆▶ㅇ])")
PUNCT_ONLY_RE = re.compile(r"^[\W_·…ㆍ-]+$")
MISSING_MARK_RE = re.compile(r"(?:[\-‐‑‒–—―−﹣－+＋±‥…⋯△▲▽▼]+|\.{2,})")
_UNIT_BRACKETS = {"(": ")", "<": ">", "〈": "〉", "[": "]", "（": "）", "［": "］"}
_UNIT_SCALE_RE = re.compile(r"(?:[십백천만억조]+|\d[\d,]*)")
NOTE_RE = re.compile(r"^\s*(?:(?:주|자료|출처|note|source)\s*[:：)]|\*)", re.IGNORECASE)
_SENTENCE_END_RE = re.compile(r"[.!?。！？]\s*$")
_LETTER_RE = re.compile(r"[^\W\d_]")
TITLE_GAP = 90.0
UNIT_GAP = 40.0


@dataclass
class PathAResult:
    table: dict
    needs_repair: bool
    diagnostics: dict = field(default_factory=dict)
    region_words: list = field(default_factory=list)   # 표 영역 안 단어(Word)


def _lines(words: list[Word]) -> list[list[Word]]:
    groups: dict = {}
    for w in words:
        groups.setdefault(w.line_key, []).append(w)
    return [sorted(g, key=lambda w: w.bbox[0]) for g in groups.values()]


def _line_bbox(line):
    return union_bbox([w.bbox for w in line])


def _located_text(words: list[Word], text: str | None = None) -> dict:
    """PDF 단어 목록에 글자와 좌표를 붙인다."""
    return {"text": text if text is not None else " ".join(w.text for w in words),
            "bbox": round_bbox(_line_bbox(words)), "word_ids": [w.word_id for w in words]}


def _unit_from_line(line: list[Word]) -> dict | None:
    """괄호로 닫힌 단위나 짧은 단위 표기만 해당 줄에서 가져온다."""
    text = " ".join(w.text for w in line)
    marker = UNIT_RE.search(text)
    if marker is None:
        return None

    start = marker.start()
    prefix = text[:start].rstrip()
    opening = prefix[-1:]
    end = None
    if opening in _UNIT_BRACKETS:
        start = len(prefix) - 1
        closing = text.find(_UNIT_BRACKETS[opening], marker.end())
        if closing != -1:
            between = text[marker.end():closing].strip()
            if between and not any(bracket in between for bracket in _UNIT_BRACKETS):
                end = closing + 1

    if end is None:
        suffix = text[marker.end():]
        parts = re.match(r"\s*(\S+)(?:\s+(\S+))?", suffix)
        if parts is None:
            return None
        count = 2 if parts[2] and _UNIT_SCALE_RE.fullmatch(parts[1]) else 1
        end = marker.end() + parts.end(count)

    words = []
    offset = 0
    for word in line:
        stop = offset + len(word.text)
        if offset < end and stop > start:
            words.append(word)
        offset = stop + 1
    return _located_text(words, text[start:end])


def _title_search_boundary(line: list[Word], bbox, text: str, nearby_lines) -> bool:
    """문단 줄과 열 사이가 벌어진 표 행을 제목 탐색의 경계로 본다."""
    if norm_number(text) is not None or not _LETTER_RE.search(text):
        return True
    if _SENTENCE_END_RE.search(text) and not TITLE_HINT_RE.search(text):
        return True

    height = bbox[3] - bbox[1]
    row_words = list(line)
    for other, other_bbox, _ in nearby_lines:
        if other is line:
            continue
        overlap = min(bbox[3], other_bbox[3]) - max(bbox[1], other_bbox[1])
        line_height = min(height, other_bbox[3] - other_bbox[1])
        if overlap >= line_height * 0.5:
            row_words.extend(other)
            continue
        left_overlap = min(bbox[2], other_bbox[2]) - max(bbox[0], other_bbox[0])
        width = min(bbox[2] - bbox[0], other_bbox[2] - other_bbox[0])
        if line[0].line_key[0] == other[0].line_key[0] and left_overlap >= width * 0.5:
            if overlap >= -line_height * 0.5:
                return True

    ordered = sorted(row_words, key=lambda w: w.bbox[0])
    gaps = [right.bbox[0] - left.bbox[2] for left, right in zip(ordered, ordered[1:])]
    return (
        sum(gap > 1.5 * height for gap in gaps) >= 2
        or (any(gap > 1.5 * height for gap in gaps) and any(norm_number(w.text) is not None for w in row_words))
        or (len(row_words) > len(line) and any(gap > 3 * height for gap in gaps))
    )


def find_title_unit(table_bbox, page_words: list[Word], exclude_ids: set[str], *, caption_text: str | None = None):
    """표 위 문단·표 행 경계까지 훑어 제목과 단위를 찾는다."""
    x0, y0, x1, _ = table_bbox
    candidates = []
    for line in _lines([w for w in page_words if w.word_id not in exclude_ids]):
        bbox = _line_bbox(line)
        if not -2 <= y0 - bbox[3] <= TITLE_GAP or bbox[2] < x0 - 5 or bbox[0] > x1 + 5:
            continue
        text = " ".join(w.text for w in line)
        candidates.append((line, bbox, text))
    candidates.sort(key=lambda entry: entry[1][3], reverse=True)

    caption = (caption_text or "").strip()
    if UNIT_RE.search(caption) or NOTE_RE.match(caption):
        caption = ""
    caption_key = norm_text(caption)
    nearby_lines = [entry for entry in candidates if not (UNIT_RE.search(entry[2]) or NOTE_RE.match(entry[2]))]

    title = unit = None
    for line, bbox, text in candidates:
        if NOTE_RE.match(text):
            continue
        if UNIT_RE.search(text):
            if unit is None and y0 - bbox[3] <= UNIT_GAP:
                unit = _unit_from_line(line)
            if unit and title:
                break
            continue
        if caption_key and norm_text(text) == caption_key:
            title = _located_text(line, caption)
        elif _title_search_boundary(line, bbox, text, nearby_lines):
            break
        elif not caption_key and title is None:
            title = _located_text(line)
        if title and unit:
            break

    if caption_key and title is None:
        title = {"text": caption, "bbox": None}
    return title, unit


def resolve_overlaps(cells: list[dict], *, originals: list[dict] | None = None) -> int:
    """원래 시작 칸을 우선하고 겹친 span만 줄인다. 손본 셀 수를 반환한다."""
    anchors = {(cell["row"], cell["col"]) for cell in cells}
    occupied = set()
    fixed = 0
    kept = []
    for cell in sorted(cells, key=lambda c: (c["row"], c["col"], not c["word_ids"])):
        row, col = cell["row"], cell["col"]
        if (row, col) in occupied:
            # 동일한 시작 칸은 고유 cell_id가 필요하므로 추가 근거를 provenance에 둔다.
            if originals is not None:
                originals.append(dict(cell))
            fixed += 1
            continue

        # 원래 시작 칸을 고정하고 다른 시작 칸이나 선행 span을 침범하지 않는
        # 가장 넓은 사각형을 찾는다. 값과 단어는 다른 셀에 옮기지 않는다.
        row_span, col_span = cell["row_span"], cell["col_span"]
        rows, cols = 1, 1
        available_cols = col_span
        for height in range(1, row_span + 1):
            r = row + height - 1
            for offset in range(available_cols):
                slot = (r, col + offset)
                if slot != (row, col) and (slot in anchors or slot in occupied):
                    available_cols = offset
                    break
            if not available_cols:
                break
            if height * available_cols >= rows * cols:
                rows, cols = height, available_cols
        if (rows, cols) != (row_span, col_span):
            if originals is not None:
                originals.append(dict(cell))
            cell.update(row_span=rows, col_span=cols)
            fixed += 1
        occupied.update((r, c) for r in range(row, row + rows) for c in range(col, col + cols))
        kept.append(cell)
    cells[:] = kept
    return fixed


def slot_conflicts(dcells: list[dict]) -> int:
    occ: set = set()
    n = 0
    for c in dcells:
        for r in range(c["row"], c["row"] + c["row_span"]):
            for k in range(c["col"], c["col"] + c["col_span"]):
                if (r, k) in occ:
                    n += 1
                occ.add((r, k))
    return n


def _cell_text_kind(text: str) -> str:
    """셀을 숫자, 숫자와 글자의 혼합, 글자, 기타로 구분한다."""
    if norm_number(text) is not None:
        return "number"
    has_text = _LETTER_RE.search(text) is not None
    has_number = any(norm_number(token) is not None for token in text.split())
    if has_number and has_text:
        return "mixed"
    if has_number:
        return "number"
    return "text" if has_text else "other"


def _column_repair_reasons(cells: list[dict]) -> list[str]:
    """PDF 글자와 머리글 구조에서 혼합값과 쪼개진 열을 찾는다."""
    headers = [cell for cell in cells if cell["column_header"]]
    first_row = min((cell["row"] for cell in cells), default=0)
    body_start = max((c["row"] + c["row_span"] for c in headers), default=first_row)
    header_cols = {c["col"] for c in headers if c["text"].strip()}
    body = {}
    for cell in cells:
        if cell["row"] >= body_start and not cell["column_header"] and cell["col_span"] == 1:
            if cell["text"].strip():
                body.setdefault(cell["col"], []).append(_cell_text_kind(cell["text"]))

    numeric_cols = {col for col, kinds in body.items() if 5 * kinds.count("number") >= 3 * len(kinds)}
    text_cols = {col for col, kinds in body.items() if all(kind == "text" for kind in kinds)}
    reasons = []
    for col, kinds in body.items():
        if "mixed" not in kinds:
            continue
        # 한 열의 값이 반복해서 글자와 붙은 경우에는 양옆의 열 유형도 근거로 삼는다.
        numeric_with_attached_text = (
            col - 1 in text_cols
            and col + 1 in numeric_cols
            and 5 * (kinds.count("number") + kinds.count("mixed")) >= 3 * len(kinds)
        )
        if col in numeric_cols or numeric_with_attached_text:
            reasons.append("mixed_text_in_numeric_col")
            break
    if headers and any(col not in header_cols and col - 1 in text_cols for col in text_cols):
        reasons.append("suspect_split_column")
    return reasons


def _rejoin_notes(cells, words):
    """Restore a bulleted trailing notes column fragmented into word-sized slots."""
    headers = [i for i, c in enumerate(cells) if c.get("column_header")]
    if not headers:
        return False
    end = max(cells[i]["col"] for i in headers)
    last = sorted((i for i in headers if cells[i]["col"] == end), key=lambda i: cells[i]["row"])
    title = norm_text(join_words([w for i in last for w in words.get(i, [])]))
    if title not in {"사유", "주요사유", "증감사유", "비고", "주요내용"}:
        return False
    start = max((cells[i]["col"] + cells[i]["col_span"] for i in headers
                 if cells[i]["col"] < end), default=0)
    if not start or start > end:
        return False
    body = {}
    for i, cell in enumerate(cells):
        if cell["col"] >= start and not cell.get("column_header"):
            body.setdefault(cell["row"], []).append(i)
    if not body or not any(len(indices) > 1 for indices in body.values()):
        return False
    bullets = {"∘", "∙", "•", "○", "◦"}
    moves = []
    for row, indices in body.items():
        if any(cells[i]["row_span"] != 1 or cells[i].get("row_header") for i in indices):
            return False
        tokens = reading_order([w for i in indices for w in words.get(i, [])])
        if not tokens:
            return False
        prev = [i for i, c in enumerate(cells) if c["row"] == row and c["col"] == start - 1]
        if len(prev) != 1:
            return False
        left = reading_order(words.get(prev[0], []))
        # Only move a detached list marker, never digits or a sign.
        if len(left) == 2 and left[1].text in bullets and norm_number(left[0].text) is not None:
            tokens.insert(0, left[1])
            moves.append((prev[0], [left[0]]))
        if (tokens[0].text[0] not in bullets or any(w.text in bullets for w in tokens[1:])
                or any(abs(w.bbox[3] - tokens[0].bbox[3]) > 3 for w in tokens)
                or any(norm_number(w.text) is not None for w in tokens)):
            return False
        moves.append((indices[0], tokens))
    for i, tokens in moves:
        words[i] = tokens
    for indices in [last, *body.values()]:
        cells[indices[0]].update(col=start, col_span=1)
        for i in indices[1:]:
            cells[i]["_absorbed"] = True
    words[last[0]] = [w for i in last for w in words.get(i, [])]
    cells[last[0]]["row_span"] = max(cells[i]["row"] + cells[i]["row_span"] for i in last) - cells[last[0]]["row"]
    return True


def _repair_total_headers(cells, words):
    """Use the PDF's leading total label only if the following columns are numeric."""
    rows = {}
    for i, c in enumerate(cells):
        rows.setdefault(c["row"], []).append(i)
    repaired = []
    for indices in rows.values():
        indices.sort(key=lambda i: cells[i]["col"])
        if len(indices) < 3 or any(cells[i].get("column_header") for i in indices):
            continue
        a, b = indices[:2]
        first, second = cells[a], cells[b]
        if any(cells[i]["col_span"] != 1 or cells[i]["row_span"] != 1 for i in (a, b)):
            continue
        if (first["col"], second["col"]) not in ((0, 1), (1, 2)):
            continue
        labels = [norm_text(join_words(words.get(i, []))) for i in (a, b)]
        split = first["col"] == 0 and labels in (["합", "계"], ["총", "계"], ["소", "계"])
        offset = first["col"] == 1 and labels[0] in ("합계", "총계", "소계")
        if not split and not offset:
            continue
        if offset and any(c["col"] == 0 and c["row"] <= first["row"] < c["row"] + c["row_span"]
                          for c in cells):
            continue
        if sum(norm_number(join_words(words.get(i, []))) is not None for i in indices if cells[i]["col"] >= 2) < 2:
            continue
        if split:
            words[a].extend(words.pop(b))
            second["_absorbed"] = True
        first.update(col=0, col_span=2, row_header=True)
        repaired.append(first["row"])
    return repaired


def _separate_amounts(cells, by_cell):
    """Reassign PDF tokens only when a vacant adjacent column has independent x evidence."""
    slots = {(c["row"], c["col"]): i for i, c in enumerate(cells)}
    if len(slots) != len(cells):
        return [], False
    anchors = {}
    for i, c in enumerate(cells):
        ws = by_cell.get(i, [])
        if (len(ws) == 1 and norm_number(ws[0].text) is not None and
                not c.get("column_header") and not c.get("row_header") and
                c["col_span"] == c["row_span"] == 1):
            anchors.setdefault(c["col"], []).append(ws[0].bbox[2])
    moved, ambiguous = [], False
    headers = {c["col"] for c in cells if c.get("column_header") and c["col_span"] == 1}
    for i, c in enumerate(cells):
        ws = reading_order(by_cell.get(i, []))
        if c.get("column_header") or c.get("row_header") or len(ws) < 2:
            continue
        # A label spanning the amount column may include the final number. Require an
        # explicit amount heading, a wide gap and independent right-edge alignment.
        if (c["col"] == 0 and c["col_span"] == 2 and c["row_span"] == 1 and
                (c["row"], 1) not in slots and norm_number(ws[-1].text) is not None and
                any(_LETTER_RE.search(w.text) for w in ws[:-1])):
            aligned = anchors.get(1, [])
            heading = any(h["col"] == 1 and h.get("column_header") and h["col_span"] == 1 and
                          norm_text(join_words(by_cell.get(k, []))) in {"금액", "예산", "수량", "인원"}
                          for k, h in enumerate(cells))
            if (not heading or len(aligned) < 2 or any(abs(x - ws[-1].bbox[2]) > 3 for x in aligned)
                    or ws[-1].bbox[0] - max(w.bbox[2] for w in ws[:-1]) < 10
                    or any(abs(w.bbox[3] - ws[-1].bbox[3]) > 2 for w in ws[:-1])
                    or any(x["row"] < c["row"] < x["row"] + x["row_span"] and
                           x["col"] <= 1 < x["col"] + x["col_span"] for x in cells)):
                ambiguous = True
                continue
            j = len(cells)
            slots[c["row"], 1] = j
            c.update(col_span=1, row_header=True)
            cells.append(dict(row=c["row"], col=1, row_span=1, col_span=1, text="", bbox=ws[-1].bbox))
            by_cell[i], by_cell[j] = ws[:-1], [ws[-1]]
            moved.append(ws[-1].word_id)
            continue
        if not all(norm_number(w.text) is not None for w in ws):
            continue
        j = slots.get((c["row"], c["col"] + 1))
        target = c["col"] + 1
        blocked = j is None and any(
            x["row"] <= c["row"] < x["row"] + x["row_span"] and
            x["col"] <= target < x["col"] + x["col_span"] for x in cells)
        if (len(ws) != 2 or not {c["col"], target} <= headers or blocked
                or c["col_span"] != 1 or c["row_span"] != 1
                or (j is not None and (by_cell.get(j) or cells[j].get("row_header")
                    or cells[j].get("column_header") or cells[j]["col_span"] != 1 or cells[j]["row_span"] != 1))):
            ambiguous = True
            continue
        left, right = ws
        # Right-aligned numeric columns, same baseline, at least two other rows per column.
        if (abs(left.bbox[3] - right.bbox[3]) > 2 or right.bbox[0] - left.bbox[2] < 4
                or any(len(xs := anchors.get(col, [])) < 2 or
                       any(abs(x - w.bbox[2]) > 3 for x in xs)
                       for col, w in ((c["col"], left), (c["col"] + 1, right)))):
            ambiguous = True
            continue
        if j is None:
            j = len(cells)
            slots[c["row"], target] = j
            cells.append(dict(row=c["row"], col=target, row_span=1, col_span=1, text="", bbox=right.bbox))
        by_cell[i], by_cell[j] = [left], [right]
        moved.append(right.word_id)
    return moved, ambiguous


def build_table(region_table: dict, page_no: int, table_id: str, page_words: list[Word]) -> PathAResult:
    """Docling 정규화 표 하나를 경로 A 표로 만든다."""
    tb = region_table["bbox"]
    region_words = [w for w in page_words if center_in(w.bbox, tb, pad=2.0)]
    dcells = [dict(cell) for cell in region_table.get("cells", [])]
    # 1) 단어 → 셀 배정: 셀 bbox(1.5pt 여유) 안에 중심이 있는 단어
    owner: dict[str, int] = {}
    conflict_words = []
    cell_tokens = [{norm_text(token) for token in (cell.get("text") or "").split()} for cell in dcells]
    for w in region_words:
        hits = [i for i, c in enumerate(dcells) if c.get("bbox") and center_in(w.bbox, c["bbox"], pad=1.5)]
        if not hits:
            continue
        if len(hits) > 1:
            conflict_words.append(w.word_id)
            token = norm_text(w.text)
            priorities = []
            for i in hits:
                box = dcells[i]["bbox"]
                covered = coverage(w.bbox, box)
                # 여유 범위에만 닿은 후보보다 실제로 겹치는 후보를 우선한다.
                priorities.append(((covered > 0, token in cell_tokens[i], covered, -area(box)), i))
            priorities.sort(reverse=True)
            if priorities[0][0] == priorities[1][0]:
                continue
            owner[w.word_id] = priorities[0][1]
        else:
            owner[w.word_id] = hits[0]
    by_cell: dict[int, list[Word]] = {}
    for w in region_words:
        if w.word_id in owner:
            by_cell.setdefault(owner[w.word_id], []).append(w)
    # 2) 제목·단위(표 위쪽 줄, 또는 표 안 첫 줄의 '단위:')
    title, unit = find_title_unit(tb, page_words, exclude_ids=set(owner), caption_text=region_table.get("caption_text"))
    title_ids = set((title or {}).get("word_ids", []))
    unassigned = [w for w in region_words if w.word_id not in owner and w.word_id not in title_ids]
    # 표 영역 안의 '단위:' 줄이 셀 밖에 있으면 단위로 쓴다.
    if unit is None:
        for line in _lines(unassigned):
            unit = _unit_from_line(line)
            if unit is not None:
                break
    unit_ids = set((unit or {}).get("word_ids", []))
    missing = [
        w for w in unassigned if w.word_id not in unit_ids
        and (not PUNCT_ONLY_RE.fullmatch(w.text) or MISSING_MARK_RE.fullmatch(w.text))
    ]
    # 3) 셀 만들기 — 글자는 PDF 단어에서만
    table = empty_table(table_id, page_no, tb, "pdf_text")
    moved, ambiguous = _separate_amounts(dcells, by_cell)
    totals = _repair_total_headers(dcells, by_cell)
    rejoined = _rejoin_notes(dcells, by_cell)
    differs = 0
    for i, c in enumerate(dcells):
        if c.get("_absorbed"):
            continue
        ws = reading_order(by_cell.get(i, []))
        text = join_words(ws)
        if norm_text(text) != norm_text(c.get("text")):
            differs += 1
        bbox = union_bbox([w.bbox for w in ws]) or (c.get("bbox") if not text else None)
        table["cells"].append(make_cell(table_id, c["row"], c["col"], text, row_span=c["row_span"],
                                        col_span=c["col_span"], bbox=bbox,
                                        column_header=bool(c.get("column_header")), row_header=bool(c.get("row_header")),
                                        word_ids=[w.word_id for w in ws]))
    conflicts = slot_conflicts([c for c in dcells if not c.get("_absorbed")])
    table["title"] = title
    table["unit"] = unit
    reasons = []
    if missing:
        reasons.append("missing_words")
    if conflict_words:
        reasons.append("word_in_two_cells")
    if conflicts:
        reasons.append("overlapping_slot")
    if not dcells:
        reasons.append("no_cells")
    if rejoined:
        reasons.append("notes_column_recovered")
    if totals:
        reasons.append("total_header_recovered")
    if ambiguous:
        reasons.append("ambiguous_numeric_cell")
    if moved:
        reasons.append("numeric_alignment_recovered")
    reasons.extend(_column_repair_reasons(table["cells"]))
    diagnostics = {"region_words": len(region_words), "assigned_words": len(owner),
                   "missing_words": [w.word_id for w in missing], "missing_text": " ".join(w.text for w in missing)[:300],
                   "conflict_words": conflict_words, "slot_conflicts": conflicts,
                   "docling_text_differs": differs, "docling_cells": len(region_table.get("cells", [])), "reasons": reasons}
    if moved:
        diagnostics["realigned_word_ids"] = moved
    overlap_originals = []
    if conflicts:
        resolve_overlaps(table["cells"], originals=overlap_originals)
    notes = link_headers(table["cells"])
    finalize_table(table)
    if not any(c["is_header"] for c in table["cells"]) and table["num_rows"] > 1:
        mark_review(table, "needs_review", "header_unresolved")
    for n in notes:
        mark_review(table, table["review"]["status"], n)
    if reasons:
        mark_review(table, "needs_review", *reasons)
    table["provenance"] = {"docling_ref": region_table.get("ref"), "path": "A",
                           "docling_cells": len(dcells), "docling_text_differs": differs}
    if overlap_originals:
        table["provenance"]["overlapping_cells"] = overlap_originals
    return PathAResult(table, bool(reasons), diagnostics, region_words)
