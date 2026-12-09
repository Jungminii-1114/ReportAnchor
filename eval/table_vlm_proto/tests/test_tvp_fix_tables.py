"""표 구조, 제목·단위, 이미지 표 한도와 차트 채점의 감사 재현을 검증한다."""

import pytest

from eval.table_vlm_proto.common import Word
from eval.table_vlm_proto.path_a import build_table
from eval.table_vlm_proto.path_b import VlmImageTableReader, html_table_to_cells
from eval.table_vlm_proto.schema_validator import assert_valid
from eval.table_vlm_proto.scorers.image_layer import fabrication
from eval.table_vlm_proto.table_build import empty_document, header_path
from eval.table_vlm_proto.vlm_client import MockVlmClient


_TABLE_ID = "p0001_t01"
_BOX = [20, 100, 250, 200]


def _cell(row, col, bbox, text, **fields):
    """Docling이 정규화한 셀을 만든다."""
    return {"row": row, "col": col, "row_span": 1, "col_span": 1, "bbox": bbox, "text": text, **fields}


def _word(word_id, text, x, y, line):
    """쪽 위 좌표에 한 PDF 단어를 둔다."""
    return Word(word_id, 1, text, (x, y, x + max(len(text) * 4, 4), y + 7), (0, line))


def _assert_valid(table):
    """표를 공통 문서 스키마에 대조한다."""
    doc = empty_document("test", "0" * 64, [1])
    doc["tables"].append(table)
    assert_valid(doc)


@pytest.mark.parametrize("second_box", [[30, 110, 110, 172], [42, 149, 110, 172]])
def test_path_a_overlap_keeps_values_at_their_original_anchors(second_box):
    """중첩된 PDF 단어까지 원래 칸에 남기고 span만 줄인다."""
    merged = [30, 110, 110, 172]
    cells = [
        _cell(0, 0, merged, "100", row_span=2),
        _cell(1, 0, second_box, "200"),
    ]
    words = [_word("w100", "100", 40, 122, 0), _word("w200", "200", 40, 152, 1)]
    result = build_table({"bbox": _BOX, "cells": cells}, 1, _TABLE_ID, words)
    table = result.table
    _assert_valid(table)
    assert result.needs_repair
    assert table["review"]["status"] == "needs_review"
    assert "overlapping_slot" in table["review"]["reasons"]
    assert [(c["row"], c["col"], c["row_span"], c["text"], c["word_ids"]) for c in table["cells"]] == [
        (0, 0, 1, "100", ["w100"]),
        (1, 0, 1, "200", ["w200"]),
    ]
    assert table["provenance"]["overlapping_cells"][0]["row_span"] == 2


def test_path_a_duplicate_anchor_keeps_both_sources_for_review():
    """같은 시작 칸의 두 출처는 값을 합치지 않고 추가 근거를 보존한다."""
    cells = [_cell(0, 0, [30, 110, 65, 135], "100"), _cell(0, 0, [30, 140, 65, 165], "200")]
    words = [_word("w100", "100", 40, 122, 0), _word("w200", "200", 40, 152, 1)]
    table = build_table({"bbox": _BOX, "cells": cells}, 1, _TABLE_ID, words).table
    _assert_valid(table)
    assert table["review"]["reasons"] == ["overlapping_slot"]
    assert table["cells"][0]["text"] == "100"
    duplicate, = table["provenance"]["overlapping_cells"]
    assert (duplicate["row"], duplicate["col"], duplicate["text"], duplicate["word_ids"]) == (0, 0, "200", ["w200"])


def test_path_a_keeps_header_axes_and_first_column_fallback():
    """위쪽 행 머리글과 왼쪽 열 머리글은 다른 축에 연결하지 않는다."""
    specs = [
        (0, 1, "Sales", {"column_header": True}),
        (1, 1, "North", {"row_header": True}),
        (1, 2, "100", {}),
        (2, 0, "Category", {"column_header": True}),
        (2, 1, "200", {}),
        (3, 0, "South", {}),
        (3, 1, "300", {}),
    ]
    cells = []
    words = []
    for row, col, text, flags in specs:
        x, y = 30 + col * 70, 105 + row * 20
        cells.append(_cell(row, col, [x, y, x + 55, y + 17], text, **flags))
        words.append(_word(f"w{row}{col}", text, x + 2, y + 5, row))
    table = build_table({"bbox": _BOX, "cells": cells}, 1, _TABLE_ID, words).table
    _assert_valid(table)
    by_id = {cell["cell_id"]: cell for cell in table["cells"]}
    paths = {cell["text"]: header_path(cell, by_id) for cell in table["cells"]}
    assert paths["100"] == {"row": ["North"], "col": []}
    assert paths["200"] == {"row": [], "col": ["Sales"]}
    assert paths["300"] == {"row": ["South"], "col": ["Sales"]}


def test_path_a_reports_unassigned_marks_and_prefers_located_caption():
    """누락 표식을 진단하고 가까운 본문보다 위치가 확인된 캡션을 선택한다."""
    marks = ["-", "–", "—", "…", "△"]
    words = [
        _word("caption1", "합성", 25, 58, 0),
        _word("caption2", "예산", 44, 58, 0),
        _word("body", "일반문장", 25, 79, 1),
        _word("unit1", "(단위:", 140, 95, 2),
        _word("unit2", "백만원)", 163, 95, 2),
        _word("value", "100", 40, 126, 3),
        *(_word(f"mark{i}", m, 95 + i * 20, 126, 3) for i, m in enumerate(marks)),
        _word("punctuation", "※", 220, 126, 3),
    ]
    cells = [_cell(0, 0, [30, 117, 75, 141], "100")]
    result = build_table({"bbox": _BOX, "cells": cells, "caption_text": "합성 예산"}, 1, _TABLE_ID, words)
    assert result.table["title"] == {"text": "합성 예산", "bbox": [25, 58, 52, 65],
                                     "word_ids": ["caption1", "caption2"]}
    assert result.table["unit"]["text"] == "(단위: 백만원)"
    assert result.diagnostics["missing_words"] == [f"mark{i}" for i in range(len(marks))]
    assert result.diagnostics["missing_text"] == " ".join(marks)


@pytest.mark.parametrize(("tokens", "expected"), [
    (["단위:", "백만원", "이", "문장은", "계속됨"], "단위: 백만원"),
    (["(단위:", "천", "명", "이어서", "설명"], "(단위: 천 명"),
    (["단위:억원", "이", "문장은", "계속됨"], "단위:억원"),
])
def test_path_a_limits_unclosed_units_in_and_above_table(tokens, expected):
    """닫는 괄호가 없는 단위 뒤의 문장을 가져오지 않는다."""
    cells = [_cell(0, 0, [30, 130, 70, 150], "100")]
    for y in (85, 104):
        words = [_word(f"unit{i}", token, 25 + i * 36, y, 0) for i, token in enumerate(tokens)]
        words.append(_word("value", "100", 40, 138, 1))
        result = build_table({"bbox": _BOX, "cells": cells, "caption_text": "PDF에서 찾을 수 없는 캡션"},
                             1, _TABLE_ID, words)
        assert result.table["unit"]["text"] == expected
        assert result.table["title"] == {"text": "PDF에서 찾을 수 없는 캡션", "bbox": None}
        if y > 100:
            assert result.diagnostics["missing_words"] == [
                word.word_id for word in words[len(expected.split()):-1]
            ]


def test_path_b_zero_rowspan_ends_at_each_row_group():
    """thead, 각 tbody, tfoot 및 암시적 그룹의 남은 행만 0 span에 포함한다."""
    html = """<table>
        <thead><tr><th rowspan="0">Header</th><th>A</th><tr><th>B</th></thead>
        <tbody><tr><td>First</td><tr><td rowspan="0" colspan="2">Body</td><td>C</td>
               <tr><td>D</td><tr><td>E</td></tbody>
        <tbody><tr><td rowspan="0">Second</td><td>F</td></tbody>
        <tfoot><tr><td rowspan="0">Footer</td><td>G</td><tr><td>H</td></tfoot>
        <tr><td rowspan="0">Implicit</td><td>I</td><tr><td>J</td></table>"""
    cells = {cell["text"]: cell for cell in html_table_to_cells(html)}
    expected = {"Header": (0, 0, 2), "B": (1, 1, 1), "First": (2, 0, 1), "Body": (3, 0, 3), "E": (5, 2, 1),
                "Second": (6, 0, 1), "Footer": (7, 0, 2), "H": (8, 1, 1), "Implicit": (9, 0, 2), "J": (10, 1, 1)}
    assert {name: (cells[name]["row"], cells[name]["col"], cells[name]["row_span"]) for name in expected} == expected


def test_path_b_honors_positive_spans_in_their_own_group():
    """양의 rowspan에 내포된 행도 다른 행 그룹의 시작과 분리한다."""
    cells = html_table_to_cells(
        '<table><tbody><tr><td rowspan="0">A</td><td rowspan="3">B</td></tr></tbody>'
        '<tbody><tr><td>C</td></tr></tbody></table>'
    )
    assert [(cell["row"], cell["col"], cell["row_span"]) for cell in cells] == [
        (0, 0, 3), (0, 1, 3), (3, 0, 1),
    ]


@pytest.mark.parametrize(("html", "size"), [
    ("<table><tbody><tr><td rowspan='0'>A</td><td>B</td></tr>" + "<tr><td>B</td></tr>" * 203 + "</tbody></table>",
     (200, 2, 201)),
    ("<table><tr>" + "<td>A</td>" * 203 + "</tr></table>", (1, 200, 200)),
    ("<table><tr><td colspan='" + "9" * 4500 + "'>A</td><td>B</td></tr></table>", (1, 200, 1)),
    ("<table><tr><td rowspan='201'>A</td><td>B</td></tr></table>", (200, 2, 2)),
    ("<table>" + ("<tr>" + "<td>A</td>" * 50 + "</tr>") * 102 + "</table>", (100, 50, 5000)),
])
def test_path_b_applies_grid_limits_before_schema_validation(html, size):
    """행·열·셀 상한을 초과하면 범위 안의 결과와 검토 표시를 반환한다."""
    client = MockVlmClient({"image_table": lambda _: {"html": html, "issues": ["model issue"]}})
    table = VlmImageTableReader(client).read(b"mock", table_id=_TABLE_ID, page=1, bbox=_BOX)
    _assert_valid(table)
    assert client.requests[0].required_keys == ("html",)
    assert (table["num_rows"], table["num_cols"], len(table["cells"])) == size
    assert table["review"]["status"] == "needs_review"
    assert "grid_limit_exceeded" in table["review"]["reasons"]


@pytest.mark.parametrize(("gold_count", "fabricated"), [(1, 100), (2, 99)])
def test_fabrication_counts_predictions_beyond_matching_gold_copies(gold_count, fabricated):
    """정답 사본마다 하나만 연결하고 예측 중복 초과분을 분자에도 넣는다."""
    label = {"series": "예산", "category": "2025년", "value": "1,000"}
    observation = {"kind": "data_label", "origin": "printed_label", **label}
    result = fabrication([observation] * 100 + [{**observation, "value": "999"}],
                         {"printed_values": [label] * gold_count})
    assert result["printed_numeric_labels"] == 101
    assert result["fabricated"] == fabricated
    assert result["rate"] == pytest.approx(fabricated / 101)
