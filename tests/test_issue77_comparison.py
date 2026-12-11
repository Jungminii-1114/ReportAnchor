import unittest

from rag.contracts import (
    ComparisonConstraint, ComparisonPeriod, ComparisonSpec, ComparisonTarget, DocumentRef,
    RetrievalCandidate, RetrievalCandidates, TargetBundle,
)
from rag.nodes.build_comparison import BuildComparisonNode
from rag.nodes.check_comparability import CheckComparabilityNode
from rag.nodes.get_source_context import get_source_context
import test_table_fact_context as nw
import test_table_figure_evidence as table_figure


class Issue77ComparisonTests(unittest.TestCase):
    def nw_context(self, units, *, search_only=False):
        chunks, blocks = nw.dataset(unit=False, budget="예산")
        chunk = chunks["c1"]
        chunk["search_only"] = search_only
        for fact, unit in zip(chunk["table_context"]["cells"], units):
            block_id = f"unit-{unit}"
            text = f"(단위: {unit})"
            blocks[block_id] = dict(block_id=block_id, doc_id=nw.DOC, version_sha256=nw.VERSION,
                                    pdf_page=nw.PAGE, text=text, source_locator=nw.LOCATOR)
            fact.update(unit=unit, unit_status={"status": "anchored"},
                        unit_source={"text": text, **nw.ref(block_id, 0, text)})
        retrieval = RetrievalCandidates("request", [RetrievalCandidate("c1", nw.DOC, nw.VERSION, 1, {})], {}, "test")
        result = get_source_context(retrieval, chunks, blocks, document_scope=[DocumentRef(nw.DOC, nw.VERSION)])
        self.assertEqual(result.status, "success", result)
        return result.data

    def check(self, bundle, *, years=(2024, 2025), constraints=()):
        item, = bundle.evidence_items
        targets = [ComparisonTarget(str(year), ComparisonPeriod(f"{year}년", year), item.document_id,
                                    item.document_version) for year in years]
        spec = ComparisonSpec(bundle.request_ref, "경상운영비 차이", table_figure.METRIC, targets, ["difference"],
                              targets[0].target_id, "default_earlier_period", list(constraints))
        target_bundles = [TargetBundle(target.target_id, "retrieved", bundle) for target in targets]
        result = CheckComparabilityNode(None, prefer_anchored_values=True).run(spec.request_ref, spec, target_bundles)
        self.assertEqual(result.status, "success", result)
        return spec, result

    def assert_difference(self, spec, result, value, unit):
        self.assertEqual(result.data.comparability, "comparable", result.data)
        built = BuildComparisonNode().run(spec.request_ref, spec, result)
        self.assertEqual(built.status, "success", built)
        difference, = built.data.calculations
        self.assertEqual((difference.exact_decimal_str, difference.unit), (value, unit))

    def test_unreviewed_nw_cells_compare_with_the_same_unregistered_unit(self):
        bundle = self.nw_context(("kg", "kg"))
        item, = bundle.evidence_items
        self.assertTrue(item.review_required)
        self.assertIsNone(item.human_review)
        self.assertEqual([fact["unit_label"] for fact in item.table_context["exact_cell_positions"]], ["kg", "kg"])

        spec, checked = self.check(bundle)
        self.assertEqual([record.raw_unit for record in checked.data.target_extractions], ["kg", "kg"])
        self.assert_difference(spec, checked, "34", "kg")

    def test_numeric_criteria_skip_unregistered_cell_units(self):
        from rag.nodes._numeric_criteria import _actual_values
        bundle = self.nw_context(("kg", "kg"))
        values, _ = _actual_values(2025, table_figure.METRIC, "원", bundle.evidence_items)
        self.assertEqual(values, {})

    def test_different_unregistered_units_produce_a_unit_issue(self):
        _, checked = self.check(self.nw_context(("kg", "톤")))
        report = checked.data
        self.assertEqual(report.comparability, "insufficient_evidence")
        self.assertIsNone(report.conversion_plan)
        self.assertEqual([record.raw_unit for record in report.target_extractions], ["kg", "톤"])
        self.assertIn(("unit", "UNIT_UNKNOWN"), {(issue.dimension, issue.code) for issue in report.insufficiency_reasons})

    def test_unregistered_unit_cannot_be_scaled_to_a_requested_unit(self):
        _, checked = self.check(self.nw_context(("kg", "kg")), constraints=[ComparisonConstraint("unit", "톤")])
        report = checked.data
        self.assertEqual(report.comparability, "insufficient_evidence")
        self.assertIsNone(report.conversion_plan)
        self.assertEqual([issue.code for issue in report.insufficiency_reasons], ["OUTPUT_UNIT_UNKNOWN"])

    def test_search_only_table_does_not_supply_comparison_values(self):
        bundle = self.nw_context(("kg", "kg"), search_only=True)
        item, = bundle.evidence_items
        self.assertNotIn("exact_cell_positions", item.table_context)
        _, checked = self.check(bundle)
        self.assertEqual([record.extraction_status for record in checked.data.target_extractions],
                         ["unresolved", "unresolved"])

    def test_unreviewed_exact_years_use_the_anchored_full_year_header(self):
        chunk, blocks = table_figure.table(review=True, headers=("1924년", "’25년"), values=("2026", "4,566"))
        bundle = table_figure.context([chunk], blocks).data
        spec, checked = self.check(bundle, years=(1924, 1925))
        self.assertEqual([record.raw_value_text for record in checked.data.target_extractions], ["2026", "4,566"])
        self.assert_difference(spec, checked, "2540", "백만원")

    def test_exact_table_cells_read_compound_won_amounts(self):
        for value in ("45억 3,200만원", "45억3,200만원"):
            with self.subTest(value=value):
                chunk, blocks = table_figure.table(values=(value, "4,566"))
                bundle = table_figure.context([chunk], blocks).data
                spec, checked = self.check(bundle, constraints=[ComparisonConstraint("unit", "원")])
                record = checked.data.target_extractions[0]
                self.assertEqual((record.parsed_decimal_str, record.raw_unit), ("45.32", "억원"))
                anchor = record.anchors["value"]
                self.assertEqual(blocks[anchor.block_id]["text"][anchor.source_start:anchor.source_end], value)
                self.assert_difference(spec, checked, "34000000", "원")

    def test_exact_table_cell_rejects_a_partial_compound_amount_match(self):
        chunk, blocks = table_figure.table(values=("45억 3,200만원 추정", "4,566"))
        _, checked = self.check(table_figure.context([chunk], blocks).data)
        self.assertEqual([record.extraction_status for record in checked.data.target_extractions],
                         ["unresolved", "extracted"])
