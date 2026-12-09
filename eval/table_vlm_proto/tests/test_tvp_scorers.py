"""표, 이미지, 검색 및 답변 평가 지표에 대한 단위 테스트."""

import pytest

from eval.table_vlm_proto.scorers.e2e_layer import (
    Bm25Index, allowed_numbers_from_evidence, bbox_hit, recall_at_k, score_e2e,
    tokenize, ungrounded_numbers,
)
from eval.table_vlm_proto.scorers.grid import cells_to_html, koocr_rows_to_cells, occupancy, slot_text
from eval.table_vlm_proto.scorers.image_layer import (
    cer, chart_observation_f1, fabrication, numeric_exact, score_charts, score_image_tables, teds, text_cer,
)
from eval.table_vlm_proto.scorers.table_layer import (
    cell_link_stats, gold_grid_stats, kdoc_table_tests, mixed_header_violations, score_table_layer, unit_stats,
)
from eval.table_vlm_proto.table_build import empty_table, finalize_table, link_headers, make_cell


def test_koocr_grid_with_spans():
    """KoOCR의 행·열 병합을 펼치고 HTML을 이스케이프한다."""
    cells = koocr_rows_to_cells([
        [{"text": "A & B", "rs": 2}, {"text": "<합계>", "cs": 2, "noborder": True}],
        [{"text": "10"}, {"text": "20"}],
    ])
    assert [(cell["row"], cell["col"]) for cell in cells] == [(0, 0), (0, 1), (1, 1), (1, 2)]
    assert not any(cell["is_header"] for cell in cells)
    assert occupancy(cells)[1, 0] is cells[0]
    assert slot_text(cells)[0, 2] == "<합계>"
    assert cells_to_html(cells) == (
        '<table><tr><td rowspan="2">A &amp; B</td><td colspan="2">&lt;합계&gt;</td></tr>'
        '<tr><td>10</td><td>20</td></tr></table>'
    )


def test_koocr_grid_skips_rowspan_after_first_free_column():
    """가로 병합 범위에 기존 rowspan이 있으면 뒤의 빈 범위에 배치한다."""
    cells = koocr_rows_to_cells([
        [{"text": "A"}, {"text": "B", "rs": 2}, {"text": "C", "cs": 2}],
        [{"text": "D", "cs": 2}],
    ])
    assert cells[-1]["col"] == 2
    assert slot_text(cells)[1, 1] == "B"


def test_cell_links_reading_order_and_bbox():
    """Word ID 순서와 무관하게 PDF 읽기 순서로 연결을 확인한다."""
    table_id = "p0001_t01"
    cells = [
        make_cell(table_id, 0, 0, "연구 개발", bbox=[2, 2, 40, 12], word_ids=["w2", "w1"]),
        make_cell(table_id, 1, 0, "１,２３４", bbox=[4, 15, 25, 25], word_ids=["w3"]),
    ]
    words = [{"id": "w3", "text": "1,234", "bbox": [5, 16, 20, 24]},
             {"id": "w2", "text": "개발", "bbox": [20, 3, 34, 11]},
             {"id": "w1", "text": "연구", "bbox": [1, 3, 4, 11]}]
    table = {"page": 1, "cells": cells}
    stats = cell_link_stats([table], {1: words})
    assert stats["link_rate"] == stats["value_grounding_rate"] == 1.0
    assert stats["numeric"]["link_rate"] == 1.0

    cells[1]["bbox"] = [24, 15, 34, 25]
    cells.append(make_cell(table_id, 2, 0, "연구 개발"))
    cells.append(make_cell(table_id, 3, 0, "999", bbox=[2, 2, 40, 12], word_ids=["w4"]))
    cells.append(make_cell(table_id, 4, 0, "연구", bbox=[2, 2, 40, 12], word_ids=["w2"]))
    stats = cell_link_stats([table], {1: words, 2: [{"id": "w4", "text": "999", "bbox": [4, 4, 8, 8]}]})
    assert (stats["cells"], stats["linked"], stats["unlinkable"], stats["value_grounded"]) == (5, 1, 1, 4)
    assert stats["numeric"]["value_grounding_rate"] == 0.5


def test_value_grounding_uses_at_most_six_consecutive_words():
    """같은 쪽의 6단어 연속 일치를 세고 7단어나 비연속 일치를 제외한다."""
    words = [{"id": str(i), "text": f"가{i}", "bbox": [i * 8, 0, i * 8 + 5, 8]} for i in range(7)]
    cells = [make_cell("t", 0, 0, "가0 가1 가2 가3 가4 가5"),
             make_cell("t", 1, 0, "가0 가1 가2 가3 가4 가5 가6"),
             make_cell("t", 2, 0, "가0 가2")]
    assert cell_link_stats([{"page": 1, "cells": cells}], {1: words})["value_grounded"] == 1


def _header_table():
    """열 머리글과 행 머리글을 가진 표를 만든다."""
    table_id = "p0001_t01"
    table = empty_table(table_id, 1, [0, 0, 80, 60], "pdf_text")
    table["cells"] = [
        make_cell(table_id, 0, 0, "항목", is_header=True),
        make_cell(table_id, 0, 1, "2025년", is_header=True, col_span=2),
        make_cell(table_id, 1, 0, "예 산", is_header=True),
        make_cell(table_id, 1, 1, "연구<br />개발", col_span=2),
        make_cell(table_id, 2, 0, "결산"),
        make_cell(table_id, 2, 1, "10"),
        make_cell(table_id, 2, 2, "20"),
    ]
    link_headers(table["cells"])
    return finalize_table(table)


@pytest.mark.parametrize("constraint,value", [
    ("up", "2025년"), ("left", "예산"), ("top_heading", "2025년"), ("left_heading", "예산"),
    ("down", "20"),
])
def test_kdoc_pass_and_fail(constraint, value):
    """KDoc 제약은 같은 쪽의 문구와 정확히 일치해야 한다."""
    table = _header_table()
    tests = [
        {"id": "match", "type": "table", "page": 1, "cell": "연구\n개발", constraint: value},
        {"id": "wrong", "type": "table", "page": 1, "cell": "연구개발",
         constraint: "불일치", "max_diffs": 100},
        {"id": "page", "type": "table", "page": 2, "cell": "연구개발", constraint: value},
    ]
    stats = kdoc_table_tests([table], tests)
    assert (stats["tests"], stats["passed"], stats["cell_not_found"]) == (3, 1, 1)
    assert stats["by_constraint"][constraint] == {"n": 3, "passed": 1}
    assert [entry["id"] for entry in stats["failures_sample"]] == ["wrong", "page"]
    assert "정확 일치 기준" in stats["matching"]


def test_kdoc_constraints_must_match_one_candidate():
    """각 제약이 서로 다른 중복 셀에서만 맞으면 테스트를 실패시킨다."""
    table = {"page": 1, "cells": koocr_rows_to_cells([
        [{"text": "구분"}, {"text": "2025"}, {"text": "배정"}],
        [{"text": "예산"}, {"text": "10"}, {"text": "원"}],
        [{"text": "결산"}, {"text": "10"}, {"text": "천 원"}],
    ])}
    test = {"id": "mixed", "cell": "10", "left": "예산", "right": "천 원", "top_heading": "2025"}
    result = kdoc_table_tests([table], [test])
    assert result["passed"] == 0
    assert result["failures_sample"][0]["reason"] == "constraints_match_different_cells"
    assert result["by_constraint"]["right"]["passed"] == 1
    assert result["by_constraint"]["top_heading"]["passed"] == 1


def test_gold_grid_units_and_mixed_headers():
    """정답 격자·단위의 일치와 표 밖 머리글 Hard Gate를 확인한다."""
    table = _header_table()
    gold = [cell.copy() for cell in table["cells"]]
    gold[-1]["header_path"] = {"row": ["결산"], "col": ["2025 년"]}
    gold[-1]["text"] = "020"
    stats = gold_grid_stats(table, gold)
    assert stats["grid_size_match"] is True
    assert stats["value_match_rate"] == 8 / 9
    assert stats["numeric_match_rate"] == 0.5
    assert stats["header_attribution_rate"] == 1.0
    table["unit"] = {"text": "백만 원", "bbox": [1, 1, 10, 10]}
    assert unit_stats([table], {table["table_id"]: "백만원", "missing": "원"})["unit_match_rate"] == 0.5
    assert score_table_layer([table], words_by_page={})["hard_gate"]["pass"]

    cell = table["cells"][-1]
    cell["header_cell_ids"]["col"].extend(["p0002_t01_r00_c01", "p0001_t01_r09_c09"])
    assert mixed_header_violations([table]) == [
        f"{cell['cell_id']} -> p0002_t01_r00_c01", f"{cell['cell_id']} -> p0001_t01_r09_c09"
    ]
    score = score_table_layer([table], words_by_page={}, gold={table["table_id"]: gold},
                              vlm_calls=1, region_count=4, seconds=6.0, pages=2)
    assert score["hard_gate"] == {"mixed_header_violations": 2, "pass": False}
    assert score["units"]["unit_bbox_rate"] == 1.0
    assert score["vlm_call_ratio"] == 0.25
    assert score["seconds_per_page"] == 3.0


def test_image_table_scores():
    """TEDS의 내용·구조 비용과 숫자 및 문자 오류율을 확인한다."""
    gold = koocr_rows_to_cells([[{"text": "비용"}, {"text": "(1,200)"}, {"text": "2", "cs": 2}]])
    pred = koocr_rows_to_cells([[{"text": "이용"}, {"text": "△1200"}, {"text": "2"}, {"text": "3"}]])
    assert teds(gold, gold) == 1.0
    assert teds([], []) == 1.0
    assert 0.0 < teds(pred, gold) < teds(pred, gold, structure_only=True) < 1.0
    assert teds(pred, gold) == pytest.approx(teds(gold, pred))
    changed_text = [{**gold[0], "text": "이용"}, *gold[1:]]
    assert teds(changed_text, gold) == pytest.approx(1 - 0.5 / 5)
    assert teds(changed_text, gold, structure_only=True) == 1.0
    assert numeric_exact(pred, gold) == {"numeric_slots": 3, "matched": 2, "rate": 2 / 3}
    assert cer("ab", "acb") == 1 / 3
    assert cer("가", "") == 1.0
    assert text_cer(pred, gold) == 0.5
    result = score_image_tables([{"id": "table", "pred_cells": pred, "gold_cells": gold, "seconds": 0.2}])
    assert result["numeric_exact"] == numeric_exact(pred, gold)
    assert result["teds"] == teds(pred, gold)
    assert result["seconds"] == 0.2


def test_teds_counts_insertions_in_the_ordered_table_tree():
    """빈 트리의 루트와 각 행·셀 노드를 거리 정규화에 포함한다."""
    table = koocr_rows_to_cells([[{"text": "A"}], [{"text": "B"}]])
    assert teds(table, []) == pytest.approx(1 / 5)
    fewer_rows = koocr_rows_to_cells([[{"text": "A"}, {"text": "B"}]])
    assert teds(table, fewer_rows, structure_only=True) == pytest.approx(1 - 3 / 5)


def test_chart_f1_and_fabrication():
    """관찰 F1은 중복을 남기고 지어내기는 라벨 없는 계열과 축 추정을 구분한다."""
    gold = {"title": "투자액", "unit": "억 원", "legend": ["공공", "민간"], "categories": ["2025년"],
            "printed_values": [{"series": "공공", "category": "2025년", "value": "1,000"}],
            "unlabeled_series": ["민간"]}
    printed = {"kind": "data_label", "text": "1000", "value": "１,０００", "series": "공공",
               "category": "2025 년", "origin": "printed_label"}
    obs = [
        {"kind": "title", "text": "투자액", "origin": "printed_text"},
        {"kind": "unit", "text": "억원", "origin": "printed_text"},
        {"kind": "legend", "text": "민간", "origin": "printed_text"},
        {"kind": "category", "text": "2025년", "origin": "printed_text"},
        printed,
        {**printed, "series": "민간"},
        {**printed, "kind": "estimated_value", "series": "민간", "origin": "axis_estimate"},
    ]
    f1 = chart_observation_f1(obs, gold)
    assert f1["by_kind"]["data_label"]["precision"] == 0.5
    assert f1["overall"]["precision"] == f1["overall"]["recall"] == 5 / 6
    fabricated = {"printed_numeric_labels": 2, "fabricated": 1, "fabricated_unlabeled_series": 1,
                  "axis_estimates": 1, "rate": 0.5}
    assert fabrication(obs, gold) == fabricated
    scores = score_charts([{"id": "chart", "observations": obs, "gold": gold}])
    assert scores["observation_f1"] == f1
    assert scores["fabrication"] == fabricated


def test_bm25_and_recall():
    """한국어 2-gram이 공백 경계를 넘는 검색을 지원하고 Recall@5를 계산한다."""
    assert tokenize("연구 개발") == ["연구", "구개", "개발", "연구", "개발"]
    index = Bm25Index({"rd": "정부 연구 개발 투자", "tech": "기술 산업 연구", "policy": "교통 안전 정책"})
    assert index.search("연구개발", k=1)[0][0] == "rd"
    assert index.search("임업") == []
    assert Bm25Index({}).search("임업") == []
    assert recall_at_k(["rd", "rd", "tech", "four", "five", "policy"], {"rd", "policy"}) == 0.5


def test_e2e_evidence_and_bbox():
    """허용된 답변 숫자, 문항 예외, 좌표와 쪽 적중을 점검한다."""
    evidence = [
        {"usable_as_number": True, "value": "1,200", "text": "합계 1,200"},
        {"usable_as_number": False, "value": "900", "text": "설명에만 있는 900"},
        {"text": "허용 여부 없음 400"},
    ]
    allowed = allowed_numbers_from_evidence(evidence)
    assert allowed == {"1200"}
    assert ungrounded_numbers("2025년 1,200 및 900과 900", allowed, extra_allowed={"2025"}) == ["900", "900"]
    bbox = [0, 0, 10, 10]
    assert bbox_hit([0, 0, 5, 10], bbox, 2, 2)
    assert not bbox_hit(bbox, bbox, 2, 3)
    assert not bbox_hit(None, bbox, 2, 2)
    scored = score_e2e([
        {"id": "good", "ranked_ids": ["rd"], "gold_ids": ["rd"], "answer": "2025년 1,200, 8쪽",
         "evidence_rows": evidence, "extra_allowed": {"8"}, "pred_bbox": bbox, "gold_bbox": bbox, "page": 2},
        {"id": "bad", "ranked_ids": ["rd"], "gold_ids": ["other"], "answer": "900",
         "evidence_rows": evidence, "gold_bbox": bbox, "page": 2},
    ], extra_allowed={"2025"})
    assert scored["recall_at_5"] == scored["bbox_hit_rate"] == 0.5
    assert scored["hard_gate"] == {"ungrounded_numbers": 1, "pass": False}
    assert score_e2e([{"id": "zero", "ranked_ids": [], "gold_ids": [],
                       "answer": "0", "evidence_rows": [{"usable_as_number": True, "value": 0}]}])["hard_gate"]["pass"]
