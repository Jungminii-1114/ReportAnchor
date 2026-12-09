"""공통 표·그림 형식의 마크업과 근거 파일을 검증한다."""
import json
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest

from eval.table_vlm_proto.export import document_to_markdown, evidence_rows, table_to_html, table_to_markdown, write_exports
from eval.table_vlm_proto.figures import VlmFigureAnalyzer
from eval.table_vlm_proto.path_b import build_image_table, html_table_to_cells
from eval.table_vlm_proto.schema_validator import assert_valid
from eval.table_vlm_proto.table_build import empty_document
from eval.table_vlm_proto.vlm_client import MockVlmClient


@pytest.fixture
def doc() -> dict:
    """단순 표와 인쇄값·추정값·설명이 있는 문서를 만든다."""
    doc = empty_document("example", "0" * 64, [1, 2])
    cells = html_table_to_cells("""
        <table><tr><th>구분</th><th>2025</th><th>2026</th></tr>
        <tr><th>A | B</th><td>12</td><td></td></tr></table>
    """)
    doc["tables"].append(build_image_table("p0002_t01", 2, [0, 50, 120, 130], cells, title="연간 실적", unit="억원"))
    client = MockVlmClient({
        "figure_observations": lambda request: {
            "kind": "bar_chart", "data_labels": [{"series": "Sales", "value": "12"}],
            "estimated_values": [{"value": "14"}],
        },
        "figure_description": lambda request: {"description": "실적 비교"},
    })
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=120, height=80)
        page.draw_rect((10, 35, 40, 70), fill=(0.5, 0.5, 0.5))
        page.insert_text((15, 30), "Sales 12")
        pdf_words = [{"text": word[4], "bbox": word[:4]} for word in page.get_text("words")]
        image = page.get_pixmap().tobytes("png")
    doc["figures"].append(VlmFigureAnalyzer(client).analyze(
        image, figure_id="p0001_f01", page=1, bbox=[0, 0, 120, 80], caption={"text": "분기 실적", "bbox": None},
        pdf_words=pdf_words,
    ))
    assert_valid(doc)
    return doc


def test_table_to_markdown_uses_pipe_table_for_unmerged_cells(doc):
    """단순 표의 제목, 단위, Markdown 열과 빈 칸을 확인한다."""
    rendered = table_to_markdown(doc["tables"][0])
    assert rendered == (
        "연간 실적\n\n단위 억원\n\n| 구분 | 2025 | 2026 |\n| --- | --- | --- |\n| A \\| B | 12 |  |"
    )


def test_table_to_markdown_uses_html_for_merged_cells():
    """병합 셀의 rowspan, colspan과 HTML 이스케이프를 확인한다."""
    cells = html_table_to_cells("""
        <table><tr><th rowspan="2">연도</th><th colspan="2">A &amp; B</th></tr>
        <tr><td>&lt;x&gt;</td><td>2</td></tr></table>
    """)
    table = build_image_table("p0001_t01", 1, [0, 0, 120, 80], cells, title="합계")
    html = table_to_html(table)
    assert html == (
        '<table>\n  <tr><th rowspan="2">연도</th><th colspan="2">A &amp; B</th></tr>\n'
        '  <tr><td>&lt;x&gt;</td><td>2</td></tr>\n</table>'
    )
    assert table_to_markdown(table) == "합계\n\n" + html


def test_document_to_markdown_orders_pages_and_labels_the_description(doc):
    """표와 그림을 쪽 순서대로 내보내고 검색용 설명을 표시한다."""
    rendered = document_to_markdown(doc)
    assert rendered.index("p0001_f01") < rendered.index("p0002_t01")
    assert "종류 `bar_chart`" in rendered
    assert "캡션 분기 실적" in rendered
    assert "- `data_label` Sales 12" in rendered
    assert "- `estimated_value` 14" in rendered
    assert "설명 (검색용) 실적 비교" in rendered


def test_evidence_rows_preserve_headers_and_numeric_eligibility(doc):
    """머리글 경로와 인쇄값의 수치 근거 사용 여부를 확인한다."""
    rows = evidence_rows(doc)
    cell_rows = [row for row in rows if row["kind"] == "cell"]
    assert len(cell_rows) == 5
    assert cell_rows[-1] == {
        "kind": "cell", "id": "p0002_t01_r01_c01", "doc_id": "example", "table_id": "p0002_t01", "page": 2, "bbox": None,
        "text": "12", "header_path": {"row": ["A | B"], "col": ["2025"]}, "unit": "억원",
        "source_path": "image_model", "word_ids": [], "needs_source_check": True,
    }
    printed, estimate, description = [row for row in rows if row["kind"] != "cell"]
    assert printed == {
        "kind": "observation", "id": "p0001_f01_o01", "doc_id": "example", "figure_id": "p0001_f01", "page": 1,
        "bbox": [0, 0, 120, 80], "obs_kind": "data_label", "text": "Sales 12", "value": "12",
        "origin": "printed_label", "verified_in_pdf": True, "usable_as_number": True,
    }
    assert estimate["origin"] == "axis_estimate"
    assert estimate["usable_as_number"] is False
    assert estimate["reason"] == "axis_estimate"
    assert description == {
        "kind": "figure_description", "id": "p0001_f01_desc", "doc_id": "example", "figure_id": "p0001_f01", "page": 1,
        "bbox": [0, 0, 120, 80], "text": "실적 비교", "use": "search_only", "usable_as_number": False,
    }


def test_write_exports_uses_three_utf8_paths(doc):
    """파일 이름, 인코딩과 생성할 세 파일의 내용을 대조한다."""
    out_dir = Path(__file__).resolve().parent / "export-output"
    with patch.object(Path, "mkdir", autospec=True) as mkdir, patch.object(Path, "write_text", autospec=True) as write:
        paths = write_exports(doc, out_dir)
    assert paths == {"markdown": out_dir / "example.md", "evidence": out_dir / "example.evidence.jsonl",
                     "json": out_dir / "example.v1.json"}
    mkdir.assert_called_once_with(out_dir, parents=True, exist_ok=True)
    assert all(call.kwargs == {"encoding": "utf-8", "newline": "\n"} for call in write.call_args_list)
    contents = dict(call.args for call in write.call_args_list)
    assert contents[paths["markdown"]] == document_to_markdown(doc)
    assert [json.loads(line) for line in contents[paths["evidence"]].splitlines()] == evidence_rows(doc)
    assert json.loads(contents[paths["json"]]) == doc
