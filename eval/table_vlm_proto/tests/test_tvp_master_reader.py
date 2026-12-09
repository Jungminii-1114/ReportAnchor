"""저장한 master JSONL과 Docling export 변환 테스트."""

import json

from eval.table_vlm_proto.adapters.master_reader import (
    master_table_from_record, read_master_records, tables_from_docling_export,
)
from eval.table_vlm_proto.scorers.table_layer import mixed_header_violations


def _write_jsonl(path, records):
    """테스트용 UTF-8 master 레코드를 저장한다."""
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def test_read_master_jsonl_tables_and_vlm_items(tmp_path):
    """표의 배타적 인덱스와 VLM의 중첩 문자열 값을 옮겨 담는다."""
    base = {"pdf_page": 2, "bbox": [4, 5, 100, 50], "kind": "table"}
    parser = {**base, "block_id": "doc:p0002:table_1", "extraction_method": "docling",
              "text": json.dumps({"rows": 3, "columns": 2, "cells": [
                  {"rows": [0, 1], "columns": [0, 2], "header": True, "text": "구분"},
                  {"rows": [1, 3], "columns": [1, 2], "header": False, "text": "1,000"},
              ]}, ensure_ascii=False)}
    vlm = {**base, "block_id": "doc:p0002:region_1", "extraction_method": "selection_and_supplement",
           "text": json.dumps({"items": [{"header_texts": ["지표"], "body_texts": [["첫째", "1"], ["둘째", 2]]},
                                         {"text": "주석"}],
                               "relationships": [{"type": "제외"}], "issues": ["제외"]}, ensure_ascii=False)}
    native = {**base, "kind": "text", "text": "문단"}
    selected = tmp_path / "rag_selected.jsonl"
    _write_jsonl(selected, [native, parser, vlm])
    _write_jsonl(tmp_path / "rag_candidates.jsonl", [parser])
    structured, flat = read_master_records(selected)
    assert read_master_records(tmp_path) == [structured, flat]
    assert len(read_master_records(tmp_path / "rag_candidates.jsonl")) == 1
    assert structured["source_path"] == "master_parser_only"
    assert structured["title"] is structured["unit"] is None
    assert structured["provenance"] == {"block_id": parser["block_id"], "extraction_method": "docling"}
    assert (structured["num_rows"], structured["num_cols"]) == (3, 2)
    header, value = structured["cells"]
    assert header["is_header"] and header["col_span"] == 2
    assert value["text"] == "1,000" and value["row_span"] == 2
    assert value["bbox"] is None and value["word_ids"] == []
    assert value["header_cell_ids"]["col"] == [header["cell_id"]]
    assert mixed_header_violations([structured]) == []
    assert flat["source_path"] == "master_vlm_items"
    assert flat["provenance"]["structure"] == "flat_items"
    assert flat["num_cols"] == 1
    assert [cell["text"] for cell in flat["cells"]] == ["지표", "첫째", "1", "둘째", "주석"]
    assert all(cell["bbox"] is None and cell["word_ids"] == [] for cell in flat["cells"])
    assert master_table_from_record(native) is None


def _export_fixture():
    """원점과 머리글 종류가 다른 Docling 표 셀을 제공한다."""
    bbox = {"l": 10, "t": 90, "r": 80, "b": 60, "coord_origin": "BOTTOMLEFT"}
    cell_bbox = {"l": 10, "t": 90, "r": 40, "b": 80, "coord_origin": "BOTTOMLEFT"}
    data = {"num_rows": 3, "num_cols": 2, "table_cells": [
        {"text": "  원문  ", "start_row_offset_idx": 0, "end_row_offset_idx": 1,
         "start_col_offset_idx": 0, "end_col_offset_idx": 2, "column_header": True, "bbox": cell_bbox},
        {"text": "분류", "start_row_offset_idx": 1, "end_row_offset_idx": 2,
         "start_col_offset_idx": 0, "end_col_offset_idx": 1, "row_header": True},
        {"text": " \n ", "start_row_offset_idx": 2, "end_row_offset_idx": 3,
         "start_col_offset_idx": 0, "end_col_offset_idx": 2},
    ]}
    page_two = {"self_ref": "#/tables/0", "prov": [{"page_no": 2, "bbox": bbox}], "data": data}
    page_three = {**page_two, "self_ref": "#/tables/1", "prov": [
        {"page_no": 3, "bbox": {"l": 10, "t": 20, "r": 80, "b": 40, "coord_origin": "TOPLEFT"}}
    ]}
    return {"tables": [page_two, page_three, {**page_two, "self_ref": "#/tables/2"}]}


def test_tables_from_docling_export():
    """쪽 안 순번과 좌표 변환을 확인하고 master에서 생략하는 빈 셀을 제외한다."""
    doc = _export_fixture()
    tables = tables_from_docling_export(doc, {2: 100, 3: 200})
    assert [table["table_id"] for table in tables] == ["p0002_t01", "p0003_t01", "p0002_t02"]
    assert tables[0]["bbox"] == [10, 10, 80, 40]
    assert tables[1]["bbox"] == [10, 20, 80, 40]
    assert (tables[0]["num_rows"], tables[0]["num_cols"]) == (3, 2)
    header, value = tables[0]["cells"]
    assert header["text"] == "  원문  " and header["is_header"]
    assert value["text"] == "분류" and not value["is_header"]
    assert header["bbox"] is None
    assert value["header_cell_ids"]["col"] == [header["cell_id"]]
    with_bbox = tables_from_docling_export(doc, {2: 100}, keep_bbox=True)
    assert [table["table_id"] for table in with_bbox] == ["p0002_t01", "p0002_t02"]
    assert with_bbox[0]["cells"][0]["bbox"] == [10, 10, 40, 20]
    assert with_bbox[0]["cells"][1]["bbox"] is None


def test_read_document_result_uses_current_page(tmp_path):
    """JSONL이 없으면 document_result의 각 쪽 Docling 표만 읽는다."""
    doc = _export_fixture()
    path = tmp_path / "document_result.json"
    path.write_text(json.dumps({"document": {"doc_id": "fixture"}, "pages": [
        {"pdf_page": 3, "page_size": [100, 200], "docling": doc},
        {"pdf_page": 2, "page_size": [100, 100], "docling": doc},
    ]}), encoding="utf-8")
    tables = read_master_records(tmp_path)
    assert tables == read_master_records(path)
    assert [table["table_id"] for table in tables] == ["p0002_t01", "p0002_t02", "p0003_t01"]
