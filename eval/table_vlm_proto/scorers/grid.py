"""KoOCR 정답과 표 셀의 공통 격자 표현."""

from html import escape

from eval.table_vlm_proto.table_build import grid_size


def koocr_rows_to_cells(rows) -> list[dict]:
    """이전 행의 rowspan을 건너뛰어 KoOCR 셀에 시작 좌표를 붙인다."""
    cells = []
    occupied = set()
    for row, entries in enumerate(rows):
        col = 0
        for entry in entries:
            row_span = max(1, int(entry.get("rs") or 1))
            col_span = max(1, int(entry.get("cs") or 1))
            while any((row, offset) in occupied for offset in range(col, col + col_span)):
                col += 1
            cells.append({
                "row": row, "col": col, "row_span": row_span, "col_span": col_span,
                "text": entry.get("text") or "", "is_header": False,
            })
            occupied.update(
                (r, c)
                for r in range(row, row + row_span)
                for c in range(col, col + col_span)
            )
            col += col_span
    return cells


def grid_rows(cells: list[dict]) -> list[list[dict]]:
    """각 행에서 시작하는 셀을 열 순서로 모은다."""
    row_count, _ = grid_size(cells)
    rows = [[] for _ in range(row_count)]
    for cell in sorted(cells, key=lambda cell: (cell["row"], cell["col"])):
        rows[cell["row"]].append(cell)
    return rows


def cells_to_html(cells: list[dict]) -> str:
    """셀 글자를 이스케이프하고 병합 범위를 보존한 표 HTML을 만든다."""
    parts = ["<table>"]
    for row in grid_rows(cells):
        parts.append("<tr>")
        for cell in row:
            tag = "th" if cell["is_header"] else "td"
            spans = "".join(
                f' {attribute}="{cell[key]}"'
                for attribute, key in (("rowspan", "row_span"), ("colspan", "col_span"))
                if cell[key] > 1
            )
            parts.append(f"<{tag}{spans}>{escape(cell['text'])}</{tag}>")
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)


def occupancy(cells: list[dict]) -> dict[tuple[int, int], dict]:
    """병합 셀이 덮는 각 좌표를 대표 셀에 연결한다."""
    return {
        (row, col): cell
        for cell in cells
        for row in range(cell["row"], cell["row"] + cell["row_span"])
        for col in range(cell["col"], cell["col"] + cell["col_span"])
    }


def slot_text(cells: list[dict]) -> dict[tuple[int, int], str]:
    """점유한 각 칸에 대표 셀 글자를 넣는다."""
    return {slot: cell["text"] for slot, cell in occupancy(cells).items()}
