"""Quick 실측에서 드러난 표 제목과 구조 보정 누락을 재현한다."""

import pytest

from eval.table_vlm_proto.common import Word
from eval.table_vlm_proto.path_a import build_table, find_title_unit


_TABLE_ID = "p0001_t01"
_TABLE_BBOX = [43, 96, 553, 230]


def _words(text, x, y, *, block, line=0, height=10):
    """각 단어에 같은 줄 번호와 실제로 겹치지 않는 좌표를 붙인다."""
    words = []
    for i, token in enumerate(text.split()):
        width = 5 * len(token)
        words.append(Word(f"b{block}_l{line}_w{i}", 1, token, (x, y, x + width, y + height), (block, line)))
        x += width + 5
    return words


@pytest.mark.parametrize(("label", "unit", "caption"), [
    ("생활 기반 사업비", "(단위: 백만원)", None),
    ("연도별 운영비", "(단위: 억원)", "(단위: 억원)"),
    ("분기별 방문 현황", "(단위: 천 명)", None),
    ("권역별 생활 서비스", None, "주: 운영일은 연간 기준임."),
    ("월별 상담 집계", "(단위: 건)", None),
])
def test_synth_layout_uses_outer_pdf_title_and_unit(label, unit, caption):
    """35~55pt의 실제 제목과 단위 줄을 구분한다."""
    heading = _words(label, 44, 35, block=0, height=20)
    unit_words = _words(unit, 465, 69, block=1) if unit else []
    cells = _words("머리글", 130, 107, block=2)
    table = {"bbox": _TABLE_BBOX, "caption_text": caption, "cells": [
        {"row": 0, "col": 0, "row_span": 1, "col_span": 1, "text": "머리글", "column_header": True,
         "bbox": [125, 101, 168, 121]},
    ]}
    result = build_table(table, 1, _TABLE_ID, [*heading, *unit_words, *cells])
    assert result.table["title"]["text"] == label
    assert result.table["title"]["word_ids"] == [w.word_id for w in heading]
    if unit:
        assert result.table["unit"]["text"] == unit
        assert result.table["unit"]["word_ids"] == [w.word_id for w in unit_words]
    else:
        assert result.table["unit"] is None


@pytest.mark.parametrize("note", ["주： 운영 조건", "자료) 시험 기관", "출처: 부록", "NOTE : detail", "Source) data", "* 항목 설명"])
def test_note_and_source_lines_are_not_titles(note):
    """PDF 줄과 Docling 캡션에 주석이 있으면 같은 규칙으로 제외한다."""
    notes = _words(note, 44, 68, block=1)
    heading = _words("월별 상담 집계", 44, 38, block=0)
    title, unit = find_title_unit(_TABLE_BBOX, [*heading, *notes], set(), caption_text=note)
    assert title["text"] == "월별 상담 집계"
    assert unit is None
    assert find_title_unit(_TABLE_BBOX, notes, set(), caption_text=note) == (None, None)


@pytest.mark.parametrize(("y", "expected"), [(16, "생활 기반 사업비"), (-5, None)])
def test_title_search_uses_the_ninety_point_limit(y, expected):
    """기존 60pt 범위보다 먼 제목도 가까운 문단·표가 없으면 찾는다."""
    heading = _words("생활 기반 사업비", 44, y, block=0)
    title, _ = find_title_unit(_TABLE_BBOX, heading, set())
    assert (title and title["text"]) == expected


@pytest.mark.parametrize("boundary", [
    _words("앞 문단의 설명입니다.", 44, 64, block=1),
    [*_words("앞 문단에서 이어지는 설명", 44, 53, block=1, line=0),
     *_words("두 번째 줄에 적힌 내용", 44, 65, block=1, line=1)],
    [*_words("이전 표 항목", 44, 64, block=1), *_words("1,240", 180, 64, block=2)],
    [*_words("이전 표 항목", 44, 64, block=1), *_words("단계별 시행", 180, 64, block=2)],
])
def test_title_search_stops_at_body_or_previous_table(boundary):
    """현재 표의 단위는 찾고 앞 문단이나 표 위의 제목은 가져오지 않는다."""
    earlier = _words("다른 표의 제목", 44, 18, block=0)
    unit_words = _words("(단위: 건)", 460, 80, block=3)
    title, unit = find_title_unit(_TABLE_BBOX, [*earlier, *boundary, *unit_words], set())
    assert title is None
    assert unit["text"] == "(단위: 건)"


def _docling_page(rows, *, headers=True, first_col_span=1):
    """행의 셀 배치에서 Docling 쪽 dict와 PDF 단어를 함께 만든다."""
    words = []
    cells = []
    for row, values in enumerate(rows):
        col = 0
        for text in values:
            span = first_col_span if row == col == 0 else 1
            x, y = 48 + 70 * col, 104 + 20 * row
            if text is not None:
                box = [x, y, x + span * 70 - 3, y + 16]
                cells.append({"row": row, "col": col, "row_span": 1, "col_span": span, "bbox": box, "text": text,
                              "column_header": headers and row == 0, "row_header": row > 0 and col == 0})
                words.extend(_words(text, x + 4, y + 2, block=row * 10 + col))
            col += span
    table = {"bbox": [43, 96, 553, 107 + 20 * len(rows)], "cells": cells, "caption_text": None}
    return {"tables": [table], "size": [595, 842], "texts": [], "pictures": []}, words


@pytest.mark.parametrize(("header", "span"), [
    (["구분", "예산", "결산"], 2),
    (["구분", "", "예산", "결산"], 1),
    (["구분", None, "예산", "결산"], 1),
])
def test_split_column_requests_repair_for_text_without_its_own_header(header, span):
    """본문의 두 글자 열 중 오른쪽에 독립 머리글이 없다."""
    page, words = _docling_page([
        header, ["쉼터", "조성", "1,240", "1,480"], ["보행", "정비", "1,560", "1,400"],
        ["골목", "조명", "680", "680"],
    ], first_col_span=span)
    result = build_table(page["tables"][0], 1, _TABLE_ID, words)
    assert result.needs_repair
    assert "suspect_split_column" in result.diagnostics["reasons"]
    assert "suspect_split_column" in result.table["review"]["reasons"]
    assert [c["text"] for c in result.table["cells"] if c["row"] == 1][:2] == ["쉼터", "조성"]


def test_column_with_text_attached_to_every_number_still_requests_repair():
    """Docling이 머리글도 놓친 합성 3쪽과 같은 열 배치를 검사한다."""
    page, words = _docling_page([
        ["시설", "1분기", "2분기", "3분기"],
        ["북쪽", "전시장 28", "35", "47"],
        ["남쪽", "자료관 13", "19", "25"],
        ["중앙", "학습관 34", "39", "43"],
    ], headers=False)
    result = build_table(page["tables"][0], 1, _TABLE_ID, words)
    assert result.needs_repair
    assert result.diagnostics["reasons"] == ["mixed_text_in_numeric_col"]
    assert result.table["review"]["status"] == "needs_review"


@pytest.mark.parametrize(("numeric_values", "needs_repair"), [
    (["28", "13", "34", "전시장 19", "자료관 25"], True),
    (["28", "13", "학습관 34", "전시장 19", "자료관 25"], False),
])
def test_mixed_cells_apply_the_sixty_percent_numeric_threshold(numeric_values, needs_repair):
    """인접 열의 도움 없이 숫자만 있는 셀이 60%에 도달할 때 진단한다."""
    page, words = _docling_page([["이용"], *([value] for value in numeric_values)])
    result = build_table(page["tables"][0], 1, _TABLE_ID, words)
    assert result.needs_repair is needs_repair
    assert ("mixed_text_in_numeric_col" in result.diagnostics["reasons"]) is needs_repair


@pytest.mark.parametrize("rows", [
    [["사업", "유형", "예산"], ["쉼터 조성", "시설", "1,240"], ["보행 정비", "계획", "△ 160"],
     ["골목 조명", "관리", "77.5 %"]],
    [["사업", "예산", "결산"], ["쉼터 조성", "1,240", "1,480"], ["보행 정비", "—", "1,400"],
     ["골목 조명", "680", "680"]],
])
def test_regular_text_and_numeric_columns_do_not_request_repair(rows):
    """이름, 독립 머리글이 있는 글자 열, 부호·단위가 분리된 정상 숫자는 허용한다."""
    page, words = _docling_page(rows)
    result = build_table(page["tables"][0], 1, _TABLE_ID, words)
    assert not result.needs_repair
    assert result.diagnostics["reasons"] == []
