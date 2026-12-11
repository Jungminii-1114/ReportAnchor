"""NW 셀 단위 표 근거가 모든 워크플로에서 '열 머리 / 행 이름: 값' 줄로 읽히는지 확인한다."""
import json
import unittest

from rag.contracts import DocumentRef, RetrievalCandidate, RetrievalCandidates
from rag.nodes._numeric_criteria import _actual_values
from rag.nodes.get_source_context import build_chunk_lookup, get_source_context

DOC, VERSION, PAGE = "doc_t", "v" * 64, 109
LOCATOR = {"type": "pdf_page_bbox", "pdf_page": PAGE, "bbox": [10.0, 10.0, 500.0, 300.0],
           "units": "pt", "coordinate_space": "pymupdf_unrotated_page"}
UNIT_LOCATOR = {**LOCATOR, "bbox": [400.0, 2.0, 500.0, 9.0]}
CELLS = ["구 분", "예산(백만원)", "예산", "’24년", "’25년", "경상운영비", "4,532", "4,566"]


def table_block():
    text = json.dumps({"rows": 3, "columns": 3, "cells": [{"text": cell} for cell in CELLS]}, ensure_ascii=False)
    return text, {name: text.index(json.dumps(name, ensure_ascii=False)) + 1 for name in CELLS}


def ref(block_id, start, text):
    return {"source_span": {"block_id": block_id, "pdf_page": PAGE, "start_char": start,
                            "end_char": start + len(text), "source_locator": LOCATOR}}


def dataset(*, unit=True, broken_value=False, budget="예산(백만원)"):
    text, at = table_block()
    table_id, unit_id = f"{DOC}:p0109:table_1", f"{DOC}:p0109:native_3"
    blocks = {
        table_id: dict(doc_id=DOC, version_sha256=VERSION, block_id=table_id, pdf_page=PAGE, text=text,
                       source_locator=LOCATOR, review_required=True),
        unit_id: dict(doc_id=DOC, version_sha256=VERSION, block_id=unit_id, pdf_page=PAGE,
                      text="(단위 : 백만원)\n", source_locator=UNIT_LOCATOR, review_required=True),
    }
    cells = []
    for year, value in (("’24년", "4,532"), ("’25년", "4,566")):
        cells.append(dict(value="9,999" if broken_value else value, row_header_path=["경상운영비"],
                          column_header_path=[budget, year],
                          source_cell=ref(table_id, at[value], value),
                          row_header_sources=[ref(table_id, at["경상운영비"], "경상운영비")],
                          column_header_sources=[ref(table_id, at[budget], budget),
                                                 ref(table_id, at[year], year)]))
    context = dict(table_id="t1", cells=cells)
    if unit:
        context.update(unit="백만원", unit_source={"block_id": unit_id, "text": "(단위 : 백만원)"})
    chunk = dict(chunk_id="c1", doc_id=DOC, version_sha256=VERSION, pdf_pages=[PAGE], text=text,
                 source_span_layout="contiguous_original_window", review_required=True, table_context=context,
                 source_spans=[{"block_id": table_id, "pdf_page": PAGE, "start_char": 0,
                                "end_char": len(text), "source_locator": LOCATOR}])
    return build_chunk_lookup([chunk]), blocks


def evidence(approvals=None, **kwargs):
    chunks, blocks = dataset(**kwargs)
    retrieval = RetrievalCandidates("r1", [RetrievalCandidate("c1", DOC, VERSION, 1, {})], [], "test")
    result = get_source_context(retrieval, chunks, blocks, document_scope=[DocumentRef(DOC, VERSION)],
                                human_approvals=approvals)
    return result.data.evidence_items[0], blocks


APPROVED = {"c1": dict(fingerprint="f", approved_at="t", table_scope=None)}


class TableFactContextTest(unittest.TestCase):
    def test_approved_cells_render_as_labelled_rows_with_unit(self):
        item, blocks = evidence(APPROVED)
        self.assertEqual(item.context_text.splitlines(), [
            "(단위 : 백만원)", "예산(백만원) / ’24년 / 경상운영비: 4,532", "예산(백만원) / ’25년 / 경상운영비: 4,566"])
        for span in item.context_spans:
            source = blocks[span.block_id]["text"]
            length = span.context_end - span.context_start
            self.assertEqual(item.context_text[span.context_start:span.context_end],
                             source[span.source_start:span.source_start + length])
        value = item.table_context["exact_cell_positions"][1]["value"]
        self.assertEqual(item.context_text[slice(*value)], "4,566")

    def test_criteria_review_reads_the_approved_cell_value(self):
        item, _ = evidence(APPROVED)
        values, _ = _actual_values(2025, "경상운영비", "백만원", [item])
        self.assertIn("4,566", "".join(values.values()))
        self.assertNotIn("4,532", "".join(values.values()))

    def test_table_unit_label_supplies_unit_when_headers_have_none(self):
        item, _ = evidence(APPROVED, budget="예산")
        self.assertEqual(item.context_text.splitlines()[1], "예산 / ’24년 / 경상운영비: 4,532")
        values, _ = _actual_values(2024, "경상운영비", "백만원", [item])
        self.assertEqual(list(values.values()), ["4,532백만원"])
        without_label, _ = evidence(APPROVED, budget="예산", unit=False)
        self.assertEqual(_actual_values(2024, "경상운영비", "백만원", [without_label])[0], {})

    def test_unreviewed_table_keeps_nw_metadata_and_renders_anchored_cells(self):
        item, _ = evidence()
        chunks, _ = dataset()
        metadata = {key: value for key, value in item.table_context.items() if key != "exact_cell_positions"}
        self.assertEqual(metadata, chunks["c1"]["table_context"])
        self.assertTrue(item.review_required)
        self.assertEqual(len(item.table_context["exact_cell_positions"]), 2)
        self.assertEqual(list(_actual_values(2025, "경상운영비", "백만원", [item])[0].values()), ["4,566백만원"])

    def test_unresolved_cells_fall_back_without_blocking_line_reading(self):
        item, _ = evidence(APPROVED, broken_value=True)
        self.assertNotIn("exact_cell_positions", item.table_context)
        self.assertFalse(item.review_required)

    def test_missing_unit_source_renders_rows_only(self):
        item, _ = evidence(APPROVED, unit=False)
        self.assertEqual(item.context_text.splitlines()[0], "예산(백만원) / ’24년 / 경상운영비: 4,532")
        self.assertIsNone(item.table_context["exact_cell_positions"][0]["unit"])


class CellUnitContextTest(unittest.TestCase):
    """이슈 #34: NW table-context/5의 셀 단위(cells[].unit·unit_source)를 원문 위치로 다시 확인해 쓴다."""

    def cell_unit_dataset(self, *, status="anchored", text="예산(백만원)", label="백만원", tamper=False):
        chunks, blocks = dataset(budget="예산(백만원)")
        chunk = chunks["c1"]
        table_id = chunk["source_spans"][0]["block_id"]
        start = blocks[table_id]["text"].index(json.dumps("예산(백만원)", ensure_ascii=False)) + 1
        for cell in chunk["table_context"]["cells"]:
            cell.update(unit=label, unit_scope="column_header", unit_status={"status": status},
                        unit_source={"block_id": table_id, "pdf_page": PAGE, "text": "예산(백만원)" if tamper else text,
                                     "source_span": {"block_id": table_id, "pdf_page": PAGE, "start_char": start,
                                                     "end_char": start + len("예산(백만원)"),
                                                     "source_locator": LOCATOR}})
            if tamper:
                cell["unit_source"]["source_span"]["end_char"] -= 1
        return chunks, blocks

    def context(self, **kwargs):
        chunks, blocks = self.cell_unit_dataset(**kwargs)
        retrieval = RetrievalCandidates("r1", [RetrievalCandidate("c1", DOC, VERSION, 1, {})], [], "test")
        return get_source_context(retrieval, chunks, blocks, document_scope=[DocumentRef(DOC, VERSION)],
                                  human_approvals=APPROVED).data.evidence_items[0]

    def test_anchored_cell_unit_is_rendered_next_to_its_value(self):
        item = self.context()
        lines = item.context_text.splitlines()
        self.assertEqual(lines[1], "예산(백만원) / ’24년 / 경상운영비: 4,532 [예산(백만원)]")
        position = item.table_context["exact_cell_positions"][0]
        self.assertEqual(position["unit_label"], "백만원")
        self.assertEqual(item.context_text[slice(*position["unit"])], "예산(백만원)")

    def test_unanchored_or_mismatched_cell_units_fall_back_to_the_table_unit(self):
        for kwargs in ({"status": "unresolved"}, {"tamper": True}, {"label": "명"}):
            item = self.context(**kwargs)
            position = item.table_context["exact_cell_positions"][0]
            self.assertNotIn("unit_label", position, kwargs)
            self.assertEqual(item.context_text[slice(*position["unit"])], "(단위 : 백만원)", kwargs)

    def test_comparison_reads_the_cell_unit_when_neither_header_nor_table_has_one(self):
        from rag.contracts import ComparisonPeriod, ComparisonSpec, ComparisonTarget
        from rag.nodes.check_comparability import _anchored_table_rows

        def run(with_cell_unit):
            chunks, blocks = dataset(budget="예산", unit=False)
            note_id = f"{DOC}:p0109:native_3"
            for cell in chunks["c1"]["table_context"]["cells"]:
                if with_cell_unit:
                    cell.update(unit="백만원", unit_scope="table_note", unit_status={"status": "anchored"},
                                unit_source={"block_id": note_id, "pdf_page": PAGE, "text": "(단위 : 백만원)",
                                             "source_span": {"block_id": note_id, "pdf_page": PAGE, "start_char": 0,
                                                             "end_char": len("(단위 : 백만원)"),
                                                             "source_locator": UNIT_LOCATOR}})
            retrieval = RetrievalCandidates("r1", [RetrievalCandidate("c1", DOC, VERSION, 1, {})], [], "test")
            item = get_source_context(retrieval, chunks, blocks, document_scope=[DocumentRef(DOC, VERSION)],
                                      human_approvals=APPROVED).data.evidence_items[0]
            targets = [ComparisonTarget(f"t{year}", ComparisonPeriod(f"{year}년", year, "year"), DOC, VERSION)
                       for year in (2024, 2025)]
            spec = ComparisonSpec("r", "q", "경상운영비", targets, [], None, None, [])
            return [(c.extraction.raw_value_text, c.extraction.raw_unit)
                    for c in _anchored_table_rows(item, targets[1], spec, (2024, 2025), set())]

        self.assertEqual(run(False), [])
        self.assertEqual(run(True), [("4,566", "백만원")])

if __name__ == "__main__":
    unittest.main()
