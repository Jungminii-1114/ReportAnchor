from types import SimpleNamespace

import pytest

from reportanchor.rag_adapter import chunk_detail


@pytest.fixture
def source():
    block = {"kind": "table", "source_locator": {"bbox": [10, 20, 80, 40]}}
    demo = SimpleNamespace(version="v1", blocks={"table": block})
    text = "| 운영비 | 120 | 135 |"
    chunk = {
        "chunk_id": "table:tfchunk_002", "pdf_pages": [3], "text": text,
        "source_spans": [{"block_id": "table", "pdf_page": 3, "start_char": 50, "end_char": 50 + len(text)}],
    }
    return demo, chunk


def test_table_window_projects_header_paths_without_internal_cell_data(source):
    demo, chunk = source
    chunk["table_context"] = {
        "title": "연간 예산", "unit": "백만원", "source_path": "pdf_text",
        "cells": [
            {"value": "120", "row_header_path": ["지출", "운영비"], "column_header_path": ["2024"]},
            {"value": "135", "row_header_path": ["지출", "운영비"], "column_header_path": ["2025"]},
        ],
    }
    detail = chunk_detail(demo, chunk, "doc")
    assert detail["table_context"] == {
        "table_title": "연간 예산", "unit": "백만원",
        "row_headers": ["지출", "운영비"], "column_headers": ["2024", "2025"],
    }
    assert detail["context_text"] == chunk["text"]
    assert detail["source_refs"][0]["start_offset"] == 50


def test_display_labels_and_mixed_units(source):
    demo, chunk = source
    chunk["table_context"] = {"cells": [
        {"display_row_header_path": [" 인원 "], "row_header_path": ["인\n원"], "unit": "명"},
        {"row_header_path": ["비율", None], "column_header_path": ["", "2025"], "unit": "%"},
    ]}
    assert chunk_detail(demo, chunk, "doc")["table_context"] == {
        "row_headers": ["인원", "비율"], "column_headers": ["2025"],
    }


@pytest.mark.parametrize("context", [None, {}, {"table_id": "table", "cells": []}, {"title": " ", "cells": [None]}])
def test_missing_table_labels_preserve_original_shape(source, context):
    demo, chunk = source
    if context is None:
        demo.blocks["table"]["kind"] = "text"
    else:
        chunk["table_context"] = context
    assert "table_context" not in chunk_detail(demo, chunk, "doc")


def test_search_only_blocks_do_not_expose_table_labels(source):
    demo, chunk = source
    demo.blocks["table"]["search_only"] = True
    chunk.update(search_text="검색용", table_context={"title": "표 제목"})
    detail = chunk_detail(demo, chunk, "doc")
    assert detail["search_only"] is True
    assert "table_context" not in detail
