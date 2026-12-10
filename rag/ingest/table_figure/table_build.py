"""공통 표 조립 도구: 셀 ID, 머리글 연결, 빈 표/그림 골격. 경로 A·B·구조 보정이 함께 쓴다."""
from __future__ import annotations

from .common import SCHEMA_VERSION, norm_number, round_bbox


def cell_id(table_id: str, row: int, col: int) -> str:
    return f"{table_id}_r{row:02d}_c{col:02d}"


def table_id_for(page: int, index: int) -> str:
    return f"p{page:04d}_t{index:02d}"


def figure_id_for(page: int, index: int) -> str:
    return f"p{page:04d}_f{index:02d}"


def make_cell(table_id: str, row: int, col: int, text: str, *, row_span: int = 1, col_span: int = 1,
              bbox=None, is_header: bool = False, word_ids=None,
              row_header: bool | None = None, column_header: bool | None = None) -> dict:
    """셀을 만들고 축 정보가 있으면 표 확정 전 머리글 연결에 사용한다."""
    cell = {"cell_id": cell_id(table_id, row, col), "row": row, "col": col,
            "row_span": max(1, int(row_span)), "col_span": max(1, int(col_span)),
            "text": text or "", "bbox": round_bbox(bbox),
            "is_header": bool(is_header or row_header or column_header),
            "header_cell_ids": {"row": [], "col": []}, "word_ids": list(word_ids or [])}
    if row_header is not None or column_header is not None:
        cell.update(row_header=bool(row_header), column_header=bool(column_header))
    return cell


def grid_size(cells) -> tuple[int, int]:
    rows = max((c["row"] + c["row_span"] for c in cells), default=0)
    cols = max((c["col"] + c["col_span"] for c in cells), default=0)
    return rows, cols


def _leading_header_rows(cells: list[dict]) -> set[int]:
    """명시된 상단 머리글 행을 찾고, 누락 시 첫 글자 행과 아래 숫자 열을 대조한다."""
    by_row: dict[int, list[dict]] = {}
    for cell in cells:
        by_row.setdefault(cell["row"], []).append(cell)
    if not by_row:
        return set()

    rows = set()
    grouped_header = False
    for row, row_cells in sorted(by_row.items()):
        explicit = any(cell.get("column_header") for cell in row_cells)
        if not explicit:
            legacy = any("column_header" not in cell and cell["is_header"] and cell["col"] > 0 for cell in row_cells)
            unmarked = [cell["text"] for cell in row_cells if not cell["is_header"] and cell["text"].strip()]
            # 여러 행 머리글이 왼쪽에 있는 본문은 열 머리글 행과 구분한다.
            if not legacy or (unmarked and (not grouped_header or any(norm_number(text) is not None for text in unmarked))):
                break
        rows.add(row)
        grouped_header |= any(cell["is_header"] and (cell["row_span"] > 1 or cell["col_span"] > 1) for cell in row_cells)
    if rows:
        return rows

    first_row = min(by_row)
    first_cells = [cell for cell in by_row[first_row] if cell["text"].strip()]
    if any(norm_number(cell["text"]) is not None for cell in first_cells):
        return set()
    numeric_cols = {cell["col"] for cell in cells if cell["row"] > first_row
                    and norm_number(cell["text"]) is not None}
    if any(cell["col"] > 0 and any(col in numeric_cols for col in range(cell["col"], cell["col"] + cell["col_span"]))
           for cell in first_cells):
        return {first_row}
    return set()


def link_headers(cells: list[dict], *, infer_row_headers: bool = True) -> list[str]:
    """본문 셀에 위쪽 열 머리글과 왼쪽 행 머리글의 ID를 채운다.

    상단 머리글 행과 명시된 머리글 셀의 경로는 비운다. 축 정보 없이 is_header만
    지정하면 위치에 따라 두 축에 연결한다. 옵션에 따라 같은 행의 0열 글자 셀을
    행 머리글로 추론하며, 실제로 사용한 추론 머리글의 경로도 비운다.
    """
    notes: list[str] = []
    by_id = {c["cell_id"]: c for c in cells}
    column_headers = [c for c in cells if c.get("column_header", c["is_header"])]
    row_headers = [c for c in cells if c.get("row_header", c["is_header"])]
    header_rows = _leading_header_rows(cells)

    def col_overlap(a, b):
        return a["col"] < b["col"] + b["col_span"] and b["col"] < a["col"] + a["col_span"]

    def row_overlap(a, b):
        return a["row"] < b["row"] + b["row_span"] and b["row"] < a["row"] + a["row_span"]

    inferred_header_ids = set()
    for c in cells:
        c["header_cell_ids"] = {"row": [], "col": []}
        if c["is_header"] or c["row"] in header_rows:
            continue
        col_h = sorted(
            (h for h in column_headers if h["row"] + h["row_span"] <= c["row"] and col_overlap(h, c)),
            key=lambda h: (h["row"], h["col"]),
        )
        row_h = sorted(
            (h for h in row_headers if h["col"] + h["col_span"] <= c["col"] and row_overlap(h, c)),
            key=lambda h: h["col"],
        )
        if not row_h and infer_row_headers and c["col"] > 0:
            lead = next(
                (x for x in cells if x["col"] == 0 and row_overlap(x, c) and not x.get("column_header")
                 and x["text"].strip() and norm_number(x["text"]) is None),
                None,
            )
            if lead is not None:
                row_h = [lead]
                inferred_header_ids.add(lead["cell_id"])
        c["header_cell_ids"]["col"] = [h["cell_id"] for h in col_h]
        c["header_cell_ids"]["row"] = [h["cell_id"] for h in row_h]
    for header_id in inferred_header_ids:
        by_id[header_id]["header_cell_ids"] = {"row": [], "col": []}
    if inferred_header_ids:
        notes.append("row_header_inferred")
    assert all(i in by_id for c in cells for i in c["header_cell_ids"]["row"] + c["header_cell_ids"]["col"])
    return notes


def header_path(cell: dict, by_id: dict) -> dict:
    """머리글 글자 경로 {'row': [...], 'col': [...]}."""
    return {k: [by_id[i]["text"] for i in cell["header_cell_ids"][k] if i in by_id] for k in ("row", "col")}


def empty_table(table_id: str, page: int, bbox, source_path: str) -> dict:
    return {"table_id": table_id, "page": page, "bbox": round_bbox(bbox), "num_rows": 0, "num_cols": 0,
            "title": None, "unit": None, "source_path": source_path,
            "review": {"status": "ok", "reasons": []}, "cells": [], "provenance": {}}


def finalize_table(table: dict) -> dict:
    """격자를 확정하고 머리글 연결에 쓰인 임시 축 정보를 제거한다."""
    for cell in table["cells"]:
        cell.pop("row_header", None)
        cell.pop("column_header", None)
    table["num_rows"], table["num_cols"] = grid_size(table["cells"])
    table["cells"].sort(key=lambda c: (c["row"], c["col"]))
    return table


def mark_review(obj: dict, status: str, *reasons: str) -> None:
    rank = {"ok": 0, "needs_review": 1, "needs_source_check": 2, "repair_rejected": 3}
    cur = obj["review"]
    if rank[status] > rank[cur["status"]]:
        cur["status"] = status
    for r in reasons:
        if r not in cur["reasons"]:
            cur["reasons"].append(r)


def empty_document(doc_id: str, sha256: str, pages, source_url=None, extractor=None) -> dict:
    return {"schema_version": SCHEMA_VERSION,
            "document": {"doc_id": doc_id, "sha256": sha256, "pages": sorted(set(int(p) for p in pages)),
                         "source_url": source_url, "extractor": extractor or {}},
            "tables": [], "figures": []}
