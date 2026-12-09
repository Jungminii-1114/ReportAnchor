"""표·그림 문서를 Markdown, 근거 JSONL과 v1 JSON으로 내보낸다."""
from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path, PureWindowsPath

from eval.table_vlm_proto.common import norm_number
from eval.table_vlm_proto.table_build import header_path


def _markdown_text(text: str) -> str:
    """마크업으로 해석될 수 있는 원문 글자를 이스케이프한다."""
    return "<br>".join(re.sub(r"([\\`*_\[\]|~])", r"\\\1", escape(line, quote=False))
                       for line in text.splitlines())


def table_to_html(table: dict) -> str:
    """머리글과 병합 범위를 보존하는 HTML 표를 만든다."""
    by_position = {(cell["row"], cell["col"]): cell for cell in table["cells"]}
    occupied_until: dict[int, int] = {}
    lines = ["<table>"]
    for row in range(table["num_rows"]):
        tags = []
        col = 0
        while col < table["num_cols"]:
            if occupied_until.get(col, 0) > row:
                col += 1
                continue
            cell = by_position.get((row, col))
            if cell is None:
                tags.append("<td></td>")
                col += 1
                continue
            tag = "th" if cell["is_header"] else "td"
            row_span, col_span = cell["row_span"], cell["col_span"]
            attributes = ""
            if row_span > 1:
                attributes += f' rowspan="{row_span}"'
                for column in range(col, col + col_span):
                    occupied_until[column] = row + row_span
            if col_span > 1:
                attributes += f' colspan="{col_span}"'
            tags.append(f"<{tag}{attributes}>{escape(cell['text'])}</{tag}>")
            col += col_span
        lines.append("  <tr>" + "".join(tags) + "</tr>")
    lines.append("</table>")
    return "\n".join(lines)


def table_to_markdown(table: dict) -> str:
    """제목과 단위를 붙여 단순 표는 Markdown, 병합 표는 HTML로 내보낸다."""
    parts = []
    if table["title"] is not None:
        parts.append(_markdown_text(table["title"]["text"]))
    if table["unit"] is not None:
        parts.append("단위 " + _markdown_text(table["unit"]["text"]))

    cells = table["cells"]
    if any(cell["row_span"] > 1 or cell["col_span"] > 1 for cell in cells):
        parts.append(table_to_html(table))
    elif cells:
        grid = [[""] * table["num_cols"] for _ in range(table["num_rows"])]
        for cell in cells:
            grid[cell["row"]][cell["col"]] = _markdown_text(cell["text"])
        first_row = [cell for cell in cells if cell["row"] == 0 and cell["text"].strip()]
        if first_row and all(cell["is_header"] for cell in first_row):
            header = grid.pop(0)
        else:
            header = [""] * table["num_cols"]
        separator = ["---"] * table["num_cols"]
        parts.append("\n".join("| " + " | ".join(row) + " |" for row in (header, separator, *grid)))
    return "\n\n".join(parts)


def document_to_markdown(doc: dict) -> str:
    """표와 그림을 쪽과 위치 순서대로 보여 준다."""
    sections = []
    items = sorted(doc["tables"] + doc["figures"], key=lambda item: (item["page"], item["bbox"][1], item["bbox"][0]))
    for item in items:
        if "table_id" in item:
            section = [f"## {item['table_id']} ({item['page']}쪽)"]
            table = table_to_markdown(item)
            if table:
                section.append(table)
        else:
            section = [f"## {item['figure_id']} ({item['page']}쪽)", f"종류 `{item['kind']}`"]
            if item["caption"] is not None:
                section.append("캡션 " + _markdown_text(item["caption"]["text"]))
            if item["observations"]:
                section.append("\n".join(
                    f"- `{observation['kind']}` {_markdown_text(observation['text'])}"
                    for observation in item["observations"]
                ))
            if item["description"] is not None:
                section.append("설명 (검색용) " + _markdown_text(item["description"]["text"]))
        sections.append("\n\n".join(section))
    return "\n\n".join(sections) + "\n" if sections else ""


def evidence_rows(doc: dict) -> list[dict]:
    """셀, 관찰값, 검색용 설명을 개별 근거 행으로 펼친다."""
    doc_id = doc["document"]["doc_id"]
    rows = []
    for table in doc["tables"]:
        by_id = {cell["cell_id"]: cell for cell in table["cells"]}
        unit = table["unit"]["text"] if table["unit"] is not None else None
        needs_source_check = table["review"]["status"] in {"needs_source_check", "repair_rejected"}
        for cell in table["cells"]:
            if not cell["text"].strip():
                continue
            row = {
                "kind": "cell", "id": cell["cell_id"], "doc_id": doc_id, "table_id": table["table_id"],
                "page": table["page"], "bbox": cell["bbox"], "text": cell["text"],
                "header_path": header_path(cell, by_id), "unit": unit, "source_path": table["source_path"],
                "word_ids": cell["word_ids"], "needs_source_check": needs_source_check,
            }
            if table["source_path"] == "pdf_text":
                value = norm_number(cell["text"])
                row.update(value=value, usable_as_number=value is not None)
            rows.append(row)
    for figure in doc["figures"]:
        figure_id = figure["figure_id"]
        location = {"doc_id": doc_id, "figure_id": figure_id, "page": figure["page"], "bbox": figure["bbox"]}
        for index, observation in enumerate(figure["observations"], start=1):
            origin = observation["origin"]
            verified = observation.get("verified_in_pdf")
            row = {
                **location, "kind": "observation", "id": f"{figure_id}_o{index:02d}",
                "obs_kind": observation["kind"], "text": observation["text"], "value": observation.get("value"),
                "origin": origin, "verified_in_pdf": verified,
                "usable_as_number": origin == "printed_label" and verified is True,
            }
            if origin != "printed_label":
                row["reason"] = origin
            elif verified is not True:
                row["reason"] = "pdf_label_not_found" if verified is False else "pdf_verification_unavailable"
            rows.append(row)
        if figure["description"] is not None:
            rows.append({
                **location, "kind": "figure_description", "id": f"{figure_id}_desc",
                "text": figure["description"]["text"], "use": "search_only", "usable_as_number": False,
            })
    return rows


def write_exports(doc: dict, out_dir: Path) -> dict:
    """세 파일을 UTF-8로 쓰고 markdown, evidence, json 경로를 반환한다."""
    doc_id = doc["document"]["doc_id"]
    if not doc_id or Path(doc_id).name != doc_id or PureWindowsPath(doc_id).name != doc_id:
        raise ValueError("doc_id는 파일 이름에 사용할 수 있는 단일 경로 요소여야 합니다.")
    paths = {
        "markdown": out_dir / f"{doc_id}.md",
        "evidence": out_dir / f"{doc_id}.evidence.jsonl",
        "json": out_dir / f"{doc_id}.v1.json",
    }
    contents = {
        "markdown": document_to_markdown(doc),
        "evidence": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in evidence_rows(doc)),
        "json": json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, path in paths.items():
        path.write_text(contents[key], encoding="utf-8", newline="\n")
    return paths
