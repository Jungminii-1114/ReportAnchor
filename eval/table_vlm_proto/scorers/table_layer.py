"""표 추출, PDF 단어 연결, 머리글 귀속을 평가한다."""

from __future__ import annotations

import re
from collections import defaultdict

from eval.table_vlm_proto.common import Word, center_in, join_words, norm_number, norm_text, reading_order
from eval.table_vlm_proto.scorers.grid import occupancy, slot_text
from eval.table_vlm_proto.table_build import grid_size, header_path

DIRECTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
CONSTRAINTS = (*DIRECTIONS, "top_heading", "left_heading")
LINE_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)


def _rate(count: int, total: int) -> float:
    """분모가 비어 있으면 비율을 0으로 반환한다."""
    return count / total if total else 0.0


def _page_evidence(page: int, entries: list[dict]) -> tuple[dict, set[str]]:
    """쪽 단어를 ID로 찾고 읽기 순서의 연속 1~6단어를 색인한다."""
    words = [Word(entry["id"], page, entry["text"], entry["bbox"], ()) for entry in entries]
    texts = [norm_text(word.text) for word in reading_order(words)]
    evidence = set()
    for start in range(len(texts)):
        combined = ""
        for text in texts[start:start + 6]:
            combined += text
            evidence.add(combined)
    return {word.word_id: word for word in words}, evidence


def cell_link_stats(tables: list[dict], words_by_page: dict[int, list[dict]]) -> dict:
    """글자 있는 셀의 원문 연결과 같은 쪽 값 근거를 집계한다."""
    all_cells = dict(cells=0, linked=0, unlinkable=0, value_grounded=0)
    numeric = all_cells.copy()
    pages = {}
    for table in tables:
        page = table["page"]
        if page not in pages:
            pages[page] = _page_evidence(page, words_by_page.get(page, []))
        by_id, evidence = pages[page]
        for cell in table["cells"]:
            text = norm_text(cell["text"])
            if not text:
                continue
            ids, bbox = cell.get("word_ids"), cell.get("bbox")
            unlinkable = not ids or bbox is None
            linked = False
            if not unlinkable and all(word_id in by_id for word_id in ids):
                words = [by_id[word_id] for word_id in ids]
                linked = norm_text(join_words(words)) == text and all(
                    center_in(word.bbox, bbox, pad=2) for word in words
                )
            groups = (all_cells, numeric) if norm_number(cell["text"]) is not None else (all_cells,)
            for counts in groups:
                counts["cells"] += 1
                counts["linked"] += linked
                counts["unlinkable"] += unlinkable
                counts["value_grounded"] += text in evidence
    for counts in (all_cells, numeric):
        counts["link_rate"] = _rate(counts["linked"], counts["cells"])
        counts["value_grounding_rate"] = _rate(counts["value_grounded"], counts["cells"])
    return {**all_cells, "numeric": numeric}


def _kdoc_text(text: str) -> str:
    """KDoc 셀의 HTML 줄바꿈을 공백으로 바꾸어 정규화한다."""
    return norm_text(LINE_BREAK.sub(" ", text))


def _neighbors(cell: dict, grid: dict, direction: str):
    """병합 셀의 해당 변과 맞닿은 대표 셀을 찾는다."""
    row, col = cell["row"], cell["col"]
    row_end, col_end = row + cell["row_span"], col + cell["col_span"]
    dr, dc = DIRECTIONS[direction]
    if dr:
        adjacent_row = row - 1 if dr < 0 else row_end
        slots = ((adjacent_row, c) for c in range(col, col_end))
    else:
        adjacent_col = col - 1 if dc < 0 else col_end
        slots = ((r, adjacent_col) for r in range(row, row_end))
    for r, c in slots:
        while grid.get((r, c)) is cell:
            r, c = r + dr, c + dc
        if (r, c) in grid:
            yield grid[r, c]


def _constraint_cells(cell: dict, grid: dict, header_rows: set[int], constraint: str):
    """제약의 이웃 칸이나 머리글 칸에 놓인 대표 셀을 반환한다."""
    if constraint in DIRECTIONS:
        yield from _neighbors(cell, grid, constraint)
    elif constraint == "top_heading":
        for row in header_rows:
            for col in range(cell["col"], cell["col"] + cell["col_span"]):
                if (row, col) in grid:
                    yield grid[row, col]
    else:
        for col in range(max(1, cell["col"])):
            neighbor = grid.get((cell["row"], col))
            if neighbor is not None and (col == 0 or neighbor["is_header"]):
                yield neighbor


def kdoc_table_tests(tables: list[dict], tests: list[dict]) -> dict:
    """한 후보 셀이 KDoc 표 테스트의 모든 정확 일치 제약을 만족하는지 평가한다."""
    candidates_by_text = defaultdict(list)
    for table in tables:
        cells = table["cells"]
        grid = occupancy(cells)
        header_rows = {cell["row"] for cell in cells if cell["is_header"]} or {0}
        for cell in cells:
            candidates_by_text[_kdoc_text(cell["text"])].append((table["page"], cell, grid, header_rows))

    by_constraint = {name: {"n": 0, "passed": 0} for name in CONSTRAINTS}
    passed = cell_not_found = 0
    failures = []
    tests = [test for test in tests if test.get("type", "table") == "table"]
    for test in tests:
        target = _kdoc_text(test.get("cell") or "")
        page = int(test["page"]) if test.get("page") is not None else None
        constraints = {name: value for name in CONSTRAINTS if (value := _kdoc_text(test.get(name) or ""))}
        matches = [
            {name for name, value in constraints.items()
             if any(_kdoc_text(other["text"]) == value
                    for other in _constraint_cells(cell, grid, header_rows, name))}
            for candidate_page, cell, grid, header_rows in candidates_by_text.get(target, ())
            if page is None or candidate_page == page
        ]
        matched = set().union(*matches)
        for name in constraints:
            by_constraint[name]["n"] += 1
            by_constraint[name]["passed"] += name in matched
        if any(len(match) == len(constraints) for match in matches):
            passed += 1
            continue

        missing = [name for name in constraints if name not in matched]
        if not matches:
            cell_not_found += 1
            reason = "cell_not_found"
        elif missing:
            reason = "unmatched_constraints"
        else:
            reason = "constraints_match_different_cells"
        if len(failures) < 20:
            failures.append({"id": test.get("id"), "reason": reason, "constraints": missing})
    return {"tests": len(tests), "passed": passed, "rate": _rate(passed, len(tests)),
            "by_constraint": by_constraint, "cell_not_found": cell_not_found,
            "failures_sample": failures, "matching": "정확 일치 기준 (max_diffs 무시)"}


def _normalized_path(path: dict) -> dict:
    """행·열 머리글의 순서를 유지하며 글자를 정규화한다."""
    return {axis: [norm_text(text) for text in path.get(axis, ())] for axis in ("row", "col")}


def gold_grid_stats(pred: dict, gold_cells: list[dict]) -> dict:
    """칸별 값과 격자 크기를 비교하고 제공된 머리글 경로를 확인한다."""
    predicted = slot_text(pred["cells"])
    expected = slot_text(gold_cells)
    slots = predicted.keys() | expected.keys()
    matched = sum(
        slot in predicted and slot in expected and norm_text(predicted[slot]) == norm_text(expected[slot])
        for slot in slots
    )
    numbers = {slot: number for slot, text in expected.items() if (number := norm_number(text)) is not None}
    numeric_matched = sum(norm_number(predicted.get(slot)) == number for slot, number in numbers.items())
    pred_rows, pred_cols = grid_size(pred["cells"])
    result = {
        "slots": len(slots), "matched": matched, "value_match_rate": _rate(matched, len(slots)),
        "numeric_slots": len(numbers), "numeric_matched": numeric_matched,
        "numeric_match_rate": _rate(numeric_matched, len(numbers)),
        "grid_size_match": (pred.get("num_rows", pred_rows), pred.get("num_cols", pred_cols))
        == grid_size(gold_cells),
    }
    cells_with_path = [cell for cell in gold_cells if "header_path" in cell]
    if cells_with_path:
        pred_grid = occupancy(pred["cells"])
        by_id = {cell["cell_id"]: cell for cell in pred["cells"] if "cell_id" in cell}
        header_matched = 0
        for gold in cells_with_path:
            cell = pred_grid.get((gold["row"], gold["col"]))
            if cell is not None:
                path = header_path(cell, by_id) if "header_cell_ids" in cell else {}
                header_matched += _normalized_path(path) == _normalized_path(gold["header_path"])
        result.update(header_cells=len(cells_with_path), header_matched=header_matched,
                      header_attribution_rate=_rate(header_matched, len(cells_with_path)))
    return result


def unit_stats(tables: list[dict], gold_units: dict[str, str] | None = None) -> dict:
    """좌표가 있는 단위의 보유율과 정답 단위의 일치율을 구한다."""
    located = sum((table.get("unit") or {}).get("bbox") is not None for table in tables)
    result = {"tables": len(tables), "with_unit_bbox": located,
              "unit_bbox_rate": _rate(located, len(tables))}
    if gold_units is not None:
        units = {table["table_id"]: table.get("unit") or {} for table in tables}
        matched = sum(
            table_id in units and bool(units[table_id])
            and norm_text(units[table_id].get("text")) == norm_text(text)
            for table_id, text in gold_units.items()
        )
        result.update(gold_units=len(gold_units), matched=matched,
                      unit_match_rate=_rate(matched, len(gold_units)))
    return result


def mixed_header_violations(tables: list[dict]) -> list[str]:
    """표 밖을 가리키거나 해당 표에 없는 머리글 ID를 찾는다."""
    violations = []
    for table in tables:
        prefix = f"{table['table_id']}_"
        ids = {cell["cell_id"] for cell in table["cells"]}
        for cell in table["cells"]:
            for header_ids in cell.get("header_cell_ids", {}).values():
                for header_id in header_ids:
                    if not header_id.startswith(prefix) or header_id not in ids:
                        violations.append(f"{cell['cell_id']} -> {header_id}")
    return violations


def score_table_layer(tables, *, words_by_page, kdoc_tests=None, gold=None, vlm_calls=0,
                      region_count=0, seconds=0.0, pages=0) -> dict:
    """문서의 표 지표와 다른 표 머리글 혼합 Hard Gate를 반환한다."""
    violations = mixed_header_violations(tables)
    result = {
        "cell_links": cell_link_stats(tables, words_by_page),
        "units": unit_stats(tables),
        "vlm_call_ratio": vlm_calls / max(region_count, 1),
        "seconds_per_page": _rate(seconds, pages),
        "hard_gate": {"mixed_header_violations": len(violations), "pass": not violations},
    }
    if kdoc_tests is not None:
        result["kdoc"] = kdoc_table_tests(tables, kdoc_tests)
    if gold is not None:
        by_id = {table["table_id"]: table for table in tables}
        result["gold_grids"] = {
            table_id: gold_grid_stats(by_id.get(table_id, {"cells": []}), gold_cells)
            for table_id, gold_cells in gold.items()
        }
    return result
