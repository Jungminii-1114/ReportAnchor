"""합성 정답의 머리글 경로 규칙을 검증한다."""

import pytest

from eval.table_vlm_proto.table_build import header_path, link_headers, make_cell


_TABLE_ID = "p0001_t01"


def _paths(cells):
    """셀의 행·열 머리글 경로를 좌표별로 돌려준다."""
    by_id = {cell["cell_id"]: cell for cell in cells}
    return {(cell["row"], cell["col"]): header_path(cell, by_id) for cell in cells}


@pytest.mark.parametrize("legacy", [False, True], ids=["axis-flags", "legacy-header-flag"])
def test_two_level_header_paths_with_corner_and_inferred_row_header(legacy):
    """2단 머리글과 행 머리글 자체의 경로를 비운다."""
    column = {"is_header": True} if legacy else {"column_header": True}
    row = {"is_header": True} if legacy else {"row_header": True}
    cells = [
        make_cell(_TABLE_ID, 0, 0, "구분", row_span=2, **column),
        make_cell(_TABLE_ID, 0, 1, "2025년", col_span=2, **column),
        make_cell(_TABLE_ID, 0, 3, "운영", **column),
        make_cell(_TABLE_ID, 1, 1, "예산", **column),
        make_cell(_TABLE_ID, 1, 2, "결산", **column),
        make_cell(_TABLE_ID, 1, 3, "기간"),
        make_cell(_TABLE_ID, 2, 0, "시설", **row),
        make_cell(_TABLE_ID, 2, 1, "24"),
        make_cell(_TABLE_ID, 2, 2, "18"),
        make_cell(_TABLE_ID, 2, 3, "12"),
        make_cell(_TABLE_ID, 3, 0, "교통"),
        make_cell(_TABLE_ID, 3, 1, "35"),
        make_cell(_TABLE_ID, 3, 2, "30"),
        make_cell(_TABLE_ID, 3, 3, "11"),
    ]

    assert link_headers(cells) == ["row_header_inferred"]
    paths = _paths(cells)
    empty = {"row": [], "col": []}
    assert all(paths[cell["row"], cell["col"]] == empty
               for cell in cells if cell["row"] < 2 or cell["col"] == 0)
    for row_no, label in ((2, "시설"), (3, "교통")):
        assert paths[row_no, 1] == {"row": [label], "col": ["2025년", "예산"]}
        assert paths[row_no, 2] == {"row": [label], "col": ["2025년", "결산"]}
        assert paths[row_no, 3] == {"row": [label], "col": ["운영"]}

    assert link_headers(cells, infer_row_headers=False) == []
    paths = _paths(cells)
    assert paths[3, 0] == {"row": [], "col": ["구분", "시설"] if legacy else ["구분"]}
    assert paths[3, 1] == {"row": [], "col": ["2025년", "예산"]}


def test_unmarked_first_text_row_does_not_receive_corner_as_row_header():
    """맨 위의 미표시 글자 행과 아래 숫자 열을 구분한다."""
    cells = [
        make_cell(_TABLE_ID, 0, 0, "구분"),
        make_cell(_TABLE_ID, 0, 1, "본예산"),
        make_cell(_TABLE_ID, 0, 2, "추경"),
        make_cell(_TABLE_ID, 1, 0, "쉼터 조성"),
        make_cell(_TABLE_ID, 1, 1, "1,240"),
        make_cell(_TABLE_ID, 1, 2, "240"),
    ]
    assert link_headers(cells) == ["row_header_inferred"]
    paths = _paths(cells)
    assert all(paths[0, col] == {"row": [], "col": []} for col in range(3))
    assert paths[1, 1] == paths[1, 2] == {"row": ["쉼터 조성"], "col": []}
    assert all(not cell["is_header"] for cell in cells)


def test_numeric_first_row_keeps_inferred_body_row_header():
    """머리글 없이 숫자로 시작하는 표의 첫 본문 행도 연결한다."""
    cells = [
        make_cell(_TABLE_ID, 0, 0, "시설"),
        make_cell(_TABLE_ID, 0, 1, "24"),
        make_cell(_TABLE_ID, 1, 0, "교통"),
        make_cell(_TABLE_ID, 1, 1, "35"),
    ]
    link_headers(cells)
    paths = _paths(cells)
    assert paths[0, 1] == {"row": ["시설"], "col": []}
    assert paths[1, 1] == {"row": ["교통"], "col": []}


@pytest.mark.parametrize("value", ["24", "확정"])
def test_multiple_legacy_row_headers_keep_body_paths(value):
    """축 정보가 없는 여러 행 머리글이 본문 전체를 머리글 행으로 만들지 않는다."""
    cells = [
        make_cell(_TABLE_ID, 0, 0, "구분", is_header=True),
        make_cell(_TABLE_ID, 0, 1, "사업", is_header=True),
        make_cell(_TABLE_ID, 0, 2, "항목", is_header=True),
        make_cell(_TABLE_ID, 1, 0, "시설", is_header=True),
        make_cell(_TABLE_ID, 1, 1, "쉼터", is_header=True),
        make_cell(_TABLE_ID, 1, 2, value),
    ]
    link_headers(cells)
    assert _paths(cells)[1, 2] == {"row": ["시설", "쉼터"], "col": ["항목"]}
