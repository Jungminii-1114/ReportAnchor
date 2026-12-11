"""Evidence contracts for the table-figure layer without loading an extractor."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from rag.contracts import (
    TABLE_FIGURE_LAYER, ComparisonTask, ConditionFinding, ContextExpansionConfig, Criterion,
    CriterionCondition, CriterionFinding, CriterionVerdict, DocumentRef, DraftClaim, NodeResult,
    RetrievalCandidate, RetrievalCandidates, ReviewDraft, RoutedTask, Verdict,
)
from rag.llm.ollama_client import OllamaClient
from rag.nodes._numeric_criteria import _actual_values
from rag.nodes._source_amounts import find_reported_changes
from rag.nodes._table_evidence import table_year_rows
from rag.nodes.draft_answer import DraftAnswerNode
from rag.nodes.evaluate_criterion import EvaluateCriterionNode
from rag.nodes.get_source_context import build_chunk_lookup, get_source_context
from rag.nodes.verify_grounding import VerifyGroundingNode
from rag.retrieval.bm25 import BM25Retriever
from rag.workflows.comparative_analysis import ComparativeAnalysisWorkflow
from rag.workflows.criteria_review import CriteriaReviewWorkflow
from rag.workflows.document_qa import DocumentQAWorkflow
from rag.workflows.document_summary import SummaryDocument, summarize_document


VERSION = "a" * 64
DOC = f"doc_{VERSION[:16]}"
SCOPE = [DocumentRef(DOC, VERSION)]
METRIC = "경상운영비"
UNIT = "(단위: 백만원)"
TABLE_ID = f"{DOC}:p0001:tf_p0001_t01"
FIGURE_ID = f"{DOC}:p0001:tf_p0001_f01"
APPROVAL = {"fingerprint": "fixture", "approved_at": "fixture"}


def block(block_id, text, *, page=1, index=0, box=None, **metadata):
    locator = dict(type="pdf_page_bbox", pdf_page=page, bbox=box or [10, 20, 300, 80],
                   units="pt", coordinate_space="pymupdf_unrotated_page")
    return dict(block_id=block_id, block_index=index, doc_id=DOC, version_sha256=VERSION,
                pdf_page=page, text=text, source_locator=locator, verification_status="unverified", **metadata)


def span(source, start=0, end=None):
    return dict(block_id=source["block_id"], pdf_page=source["pdf_page"], start_char=start,
                end_char=len(source["text"]) if end is None else end, source_locator=source["source_locator"])


def chunk(chunk_id, source, *, start=0, search_text=None, **metadata):
    text = source["text"][start:]
    return dict(schema_version="rag-chunk/1", chunk_id=chunk_id, doc_id=DOC, version_sha256=VERSION,
                document_title="사업계획", title_verified_by_human=False, source_url=None,
                verification_status="unverified", pdf_pages=[source["pdf_page"]],
                source_block_ids=[source["block_id"]], source_spans=[span(source, start)],
                text=text, char_count=len(text), search_text=search_text or text, **metadata)


def table(*, review=False, headers=("2024년 본예산 기관 전체", "2025년 본예산 기관 전체"),
          values=("4,532", "4,566")):
    header = f"| 구분 | {headers[0]} | {headers[1]} |"
    row = f"| {METRIC} | {values[0]} | {values[1]} |"
    layer = dict(layer=TABLE_FIGURE_LAYER, review_required=review, extraction_method="table_figure:pdf_text")
    source = block(TABLE_ID, f"{header}\n{row}", kind="table", index=2, **layer)
    unit = block(f"{TABLE_ID}_unit", UNIT, kind="table_unit", index=3, box=[20, 10, 100, 20], **layer)

    def cell(text, cell_id):
        start = source["text"].index(text)
        return dict(cell_id=cell_id, bbox_pdf_pt=[20, 25, 100, 30],
                    word_ids=[cell_id], source_span=span(source, start, start + len(text)))

    facts = [
        dict(value=value, cell_id=f"value-{index}", row_header_path=[METRIC], column_header_path=[year],
             source_cell=cell(value, f"value-{index}"), row_header_sources=[cell(METRIC, "metric")],
             column_header_sources=[cell(year, f"year-{index}")])
        for index, (year, value) in enumerate(zip(headers, values))
    ]
    context = dict(table_id=TABLE_ID, pdf_page=1, source_path="pdf_text", verification_status="unverified",
                   review_status="needs_review" if review else "ok", review_reasons=[], cells=facts,
                   unit="백만원", unit_source=dict(block_id=unit["block_id"], text=UNIT,
                                                   bbox_pdf_pt=unit["source_locator"]["bbox"]))
    table_chunk = chunk(
        f"{TABLE_ID}:tfchunk_001", source, start=len(header) + 1,
        search_text=f"{METRIC} {headers[0]} {values[0]} {headers[1]} {values[1]} {UNIT}",
        source_span_layout="contiguous_original_window", table_context=context, table_id=TABLE_ID,
        layer=TABLE_FIGURE_LAYER, extractor="table-figure-v1", chunker_version="table-figure-v1/1",
        review_required=review,
    )
    return table_chunk, {source["block_id"]: source, unit["block_id"]: unit}


def figure(*, chunk_marker=True, block_marker=True, page=1):
    figure_id = f"p{page:04d}_f01"
    block_id = f"{DOC}:p{page:04d}:tf_{figure_id}"
    source = block(block_id, "[그림 메타데이터]", page=page, index=4, layer=TABLE_FIGURE_LAYER,
                   kind="figure", extraction_method="table_figure:image_model", search_only=block_marker,
                   review_required=False)
    description = "2025년 경상운영비 9,999백만원"
    figure_context = dict(figure_id=figure_id, kind="chart", caption=None, observations=[],
                          description=dict(text=description, use="search_only"),
                          review=dict(status="needs_source_check", reasons=[]))
    return chunk(f"{block_id}:tffigure", source, search_text=description, figure_context=figure_context,
                 layer=TABLE_FIGURE_LAYER, extractor="table-figure-v1", chunker_version="table-figure-v1/1",
                 search_only=chunk_marker,
                 source_span_layout="contiguous_original_window", review_required=False), source


def context(chunks, blocks, **kwargs):
    candidates = [RetrievalCandidate(row["chunk_id"], DOC, VERSION, rank, {})
                  for rank, row in enumerate(chunks, 1)]
    return get_source_context(
        RetrievalCandidates("request", candidates, {}, "test"),
        build_chunk_lookup(chunks), blocks, document_scope=SCOPE, **kwargs,
    )


class TableFigureEvidenceTests(unittest.TestCase):
    def test_clean_table_renders_source_facts_without_approval(self):
        row, blocks = table()
        row["table_context"]["exact_cell_positions"] = [{"value": [0, 1]}]
        result = context([row], blocks)
        self.assertEqual(result.status, "success")
        item, = result.data.evidence_items
        self.assertFalse(item.review_required)
        self.assertIsNone(item.human_review)
        self.assertEqual(item.context_text.splitlines(), [
            UNIT, f"2024년 본예산 기관 전체 / {METRIC}: 4,532", f"2025년 본예산 기관 전체 / {METRIC}: 4,566",
        ])
        self.assertEqual(item.expanded_source_refs, [])
        for mapping in item.context_spans:
            length = mapping.context_end - mapping.context_start
            self.assertEqual(item.context_text[mapping.context_start:mapping.context_end],
                             blocks[mapping.block_id]["text"][mapping.source_start:mapping.source_start + length])
        positions = item.table_context["exact_cell_positions"]
        self.assertEqual([item.context_text[slice(*fact["value"])] for fact in positions], ["4,532", "4,566"])
        self.assertEqual(item.context_text[slice(*positions[0]["unit"])], UNIT)
        self.assertEqual(_actual_values(2025, METRIC, "백만원", [item])[0], {4566000000: "4,566백만원"})

    def test_clean_and_approved_tables_share_anchor_fallback_under_budget(self):
        clean, clean_blocks = table()
        reviewed, reviewed_blocks = table(review=True)
        config = ContextExpansionConfig(20, 20, len(clean["text"]))
        for row, blocks, approvals in (
            (clean, clean_blocks, None), (reviewed, reviewed_blocks, {reviewed["chunk_id"]: APPROVAL}),
        ):
            with self.subTest(approved=bool(approvals)):
                item, = context([row], blocks, config=config, human_approvals=approvals).data.evidence_items
                self.assertEqual(item.context_text, row["text"])
                self.assertNotIn("exact_cell_positions", item.table_context)
                self.assertEqual(item.expanded_source_refs, [])

    def test_review_table_renders_the_same_numeric_evidence_without_approval(self):
        row, blocks = table(review=True)
        pending, = context([row], blocks).data.evidence_items
        self.assertTrue(pending.review_required)
        self.assertIsNone(pending.human_review)
        self.assertIn("exact_cell_positions", pending.table_context)
        self.assertEqual(list(_actual_values(2025, METRIC, "백만원", [pending])[0].values()), ["4,566백만원"])
        approved, = context([row], blocks, human_approvals={row["chunk_id"]: APPROVAL}).data.evidence_items
        self.assertFalse(approved.review_required)
        self.assertEqual(approved.human_review, APPROVAL)
        self.assertEqual(approved.table_context, pending.table_context)
        self.assertEqual(approved.context_text, pending.context_text)

    def test_search_only_flag_on_either_row_forces_review_and_withholds_grounding(self):
        client = OllamaClient("mock", "http://localhost:11434")
        verifier = VerifyGroundingNode(client)
        for chunk_marker, block_marker in ((True, True), (True, False), (False, True)):
            with self.subTest(chunk_marker=chunk_marker, block_marker=block_marker):
                row, source = figure(chunk_marker=chunk_marker, block_marker=block_marker)
                bundle = context([row], {FIGURE_ID: source},
                                 human_approvals={row["chunk_id"]: APPROVAL}).data
                item, = bundle.evidence_items
                self.assertTrue(item.search_only)
                self.assertTrue(item.review_required)
                self.assertIsNone(item.human_review)
                self.assertEqual(item.context_text, "[그림 메타데이터]")
                claim = DraftClaim("c1", f"2025년 {METRIC}는 9,999백만원이다.", [item.chunk_id])
                with patch.object(client, "chat") as model, patch.object(verifier, "_collect_numeric_hints") as hints:
                    result = verifier.run("request", ReviewDraft("request", [claim], []), bundle)
                model.assert_not_called()
                hints.assert_not_called()
                check, = result.data.checks
                self.assertEqual(check.verdict, Verdict.INSUFFICIENT)
                self.assertIn("검색 전용", check.reason)
                self.assertEqual(check.source_refs, {})

    def test_page_expansion_excludes_the_layer_for_other_anchors(self):
        native = block("native", "사업 계획 본문")
        neighbor = block("neighbor", "다음 원문", index=1)
        body = chunk("native-chunk", native)
        row, tf_blocks = table(review=True)
        row.pop("table_context")
        # Both candidates use the normal expansion path with distinct permitted anchors.
        pending_body = dict(body, review_required=True)
        baseline, = context([pending_body], {"native": native, "neighbor": neighbor}).data.evidence_items
        blocks = {"native": native, **tf_blocks, "neighbor": neighbor}
        for rows in ([pending_body, row], [row, pending_body]):
            with self.subTest(order=[item["chunk_id"] for item in rows]):
                result = context(rows, blocks)
                self.assertEqual(result.status, "success")
                items = {item.chunk_id: item for item in result.data.evidence_items}
                native_item = items[body["chunk_id"]]
                self.assertEqual(native_item, replace(baseline, retrieval_rank=native_item.retrieval_rank))
                self.assertIn("4,566", items[row["chunk_id"]].context_text)
                self.assertNotIn(UNIT, items[row["chunk_id"]].context_text)

    def test_t01_uses_exact_table_window_and_source_bound_cells(self):
        row, blocks = table()
        generator = DraftAnswerNode("mock", "http://localhost:11434")
        task = RoutedTask("request", f"2025년 {METRIC}는 얼마인가요?", SCOPE,
                          "bm25-baseline-v1", "fixed-context-v1")
        workflow = DocumentQAWorkflow(BM25Retriever([row]), build_chunk_lookup([row]), blocks, generator)
        claim_text = f"2025년 {METRIC}는 4,566백만원이다."

        def respond(*, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            evidence, = payload["evidence"]
            self.assertIn(f"2025년 본예산 기관 전체 / {METRIC}: 4,566", evidence["context_text"])
            if "claim" in payload:
                return json.dumps(dict(claim_id=payload["claim"]["claim_id"], verdict="supported", reason="모의 확인"))
            return json.dumps(dict(claims=[dict(claim_text=claim_text, evidence_refs=[row["chunk_id"]])],
                                   unanswered_items=[]))

        with patch.object(generator.client, "chat", side_effect=respond) as model:
            state = workflow.run_with_state(task)
        self.assertEqual(model.call_count, 2)
        verified, = state["result"].verified_claims
        source, = verified.sources
        ref, = source.source_refs
        self.assertEqual(ref["source_locator"], blocks[TABLE_ID]["source_locator"])
        self.assertEqual(blocks[ref["block_id"]]["text"][ref["start_offset"]:ref["end_offset"]], row["text"])

    def test_grounding_reads_year_from_anchored_header(self):
        client = OllamaClient("mock", "http://localhost:11434")
        reply = json.dumps(dict(claim_id="c1", verdict="supported", reason="모의 확인"))
        for header, value, expected in (
            ("2025", "4,566", Verdict.SUPPORTED),
            ("비교값", "2025", Verdict.INSUFFICIENT),
            ("2025 예산", "4,566", Verdict.INSUFFICIENT),
            ("’25", "4,566", Verdict.INSUFFICIENT),
            # 금액 확인은 세기를 추론하지 않는다. 2자리 머리 연도는 같은 표기로만 인정한다.
            ("'25년", "4,566", Verdict.INSUFFICIENT),
        ):
            with self.subTest(header=header, value=value):
                row, blocks = table(headers=("2024", header), values=("4,532", value))
                bundle = context([row], blocks).data
                claim = DraftClaim("c1", f"2025년 {METRIC}는 {value}백만원이다.", [row["chunk_id"]])
                with patch.object(client, "chat", return_value=reply) as model:
                    report = VerifyGroundingNode(client, source_blocks=blocks).run(
                        "request", ReviewDraft("request", [claim], []), bundle,
                    )
                model.assert_called_once()
                check, = report.data.checks
                self.assertEqual(check.verdict, expected)
                if expected == Verdict.INSUFFICIENT:
                    self.assertTrue("주장의 연도" in check.reason or "표 칸 하나" in check.reason, check.reason)

    def test_t03_compares_clean_table_operands_with_exact_pdf_anchors(self):
        row, blocks = table()
        task = ComparisonTask("request", f"2024년 대비 2025년 {METRIC} 증가액을 알려줘", SCOPE)
        client = OllamaClient("mock", "http://localhost:11434")
        workflow = ComparativeAnalysisWorkflow(BM25Retriever([row]), build_chunk_lookup([row]), blocks, client,
                                               prefer_source_evidence=True)
        definition = dict(metric=METRIC, document_mentions=[], constraints=[], operations=[], unsupported=[])
        with patch.object(client, "chat", return_value=json.dumps(definition)) as model:
            state = workflow.graph.invoke(dict(task=task, index=0, target_bundles=[], errors=[]))
        result = state["result"]
        self.assertEqual(result.outcome, "comparison_confirmed", result)
        self.assertEqual(result.calculations[0].exact_decimal_str, "34")
        model.assert_called_once()
        values = {value.anchors["value"].text: value for value in result.verified_values}
        self.assertEqual(set(values), {"4,532", "4,566"})
        for text, value in values.items():
            anchor = value.anchors["value"]
            self.assertEqual(anchor.block_id, TABLE_ID)
            self.assertEqual(anchor.source_locator, blocks[TABLE_ID]["source_locator"])
            self.assertEqual(blocks[TABLE_ID]["text"][anchor.source_start:anchor.source_end], text)

        target_items = {
            target.target_id: {item.chunk_id: replace(item, search_only=True)
                               for item in target.evidence_bundle.evidence_items}
            for target in state["target_bundles"]
        }
        with patch("rag.workflows.comparative_analysis._collect_candidates") as collect:
            report = workflow._verify_source_values(state, target_items)
        collect.assert_not_called()
        self.assertEqual([check.verdict for check in report.data.checks], [Verdict.INSUFFICIENT] * 2)
        self.assertTrue(all("검색 전용" in check.reason for check in report.data.checks))

    def test_t01_never_drafts_from_search_only_figures(self):
        row, block = figure()
        generator = DraftAnswerNode("mock", "http://localhost:11434")
        workflow = DocumentQAWorkflow(BM25Retriever([row]), build_chunk_lookup([row]),
                                      {FIGURE_ID: block}, generator)
        task = RoutedTask("request", f"2025년 {METRIC}는 얼마인가요?", SCOPE,
                          "bm25-baseline-v1", "fixed-context-v1")
        with patch.object(generator.client, "chat") as model:
            state = workflow.run_with_state(task)
        self.assertTrue(state["n01"].data.candidates)
        self.assertEqual(state["result"].verified_claims, [])
        self.assertNotIn("n04", state)
        model.assert_not_called()

    def test_t02_does_not_quote_or_recheck_search_only_values(self):
        row, source = figure()
        bundle = context([row], {FIGURE_ID: source}).data
        item, = bundle.evidence_items
        bundle.evidence_items = [replace(item, context_text=f"{METRIC}는 9,999백만원이다.", review_required=False)]
        criterion_text = f"{METRIC}는 5,000백만원 이하"
        condition = CriterionCondition("condition", criterion_text, criterion_text)
        criterion = Criterion("criterion", 0, criterion_text, "all", [condition])
        client = OllamaClient("mock", "http://localhost:11434")
        with patch.object(client, "chat") as model:
            evaluated = EvaluateCriterionNode(client).run("request", criterion, bundle)
        self.assertEqual(evaluated.data.verdict, CriterionVerdict.UNDETERMINED)
        model.assert_not_called()
        self.assertEqual(_actual_values(None, METRIC, "백만원", bundle.evidence_items)[0], {})

        finding = ConditionFinding(condition.condition_id, "claim", CriterionVerdict.NOT_MET,
                                   bundle.evidence_items[0].context_text, "fixture", [item.chunk_id], [])
        record = dict(
            criterion=criterion, n02=NodeResult("success", bundle, {}, None),
            n06=NodeResult("success", CriterionFinding("request", criterion.criterion_id,
                                                      finding.verdict, [finding]), {}, None),
        )
        workflow = CriteriaReviewWorkflow(None, {}, {}, client)
        with patch("rag.workflows.criteria_review.compare_condition") as compare:
            report = workflow._verify_numeric("request", record)
        compare.assert_not_called()
        check, = report.data.checks
        self.assertEqual(check.verdict, Verdict.INSUFFICIENT)
        self.assertIn("검색 전용", check.reason)

    def test_summary_ignores_reviewed_or_clean_layer_blocks(self):
        row, blocks = table()
        body = block("native", "사업 계획 원문 및 목표", index=1)
        figure_chunk, figure_block = figure(page=2)
        document = SummaryDocument(SCOPE[0], "사업 계획", 2)
        baseline = summarize_document(document, {"native": body})
        layered = summarize_document(document, {"native": body, **blocks, figure_block["block_id"]: figure_block},
                                     [row, figure_chunk], {figure_chunk["chunk_id"]: APPROVAL})
        self.assertEqual(layered, baseline)

    def test_native_year_row_parser_and_reported_changes_exclude_the_layer(self):
        texts = ["❍ 지출계획", "백만원", "구분", "2024년\n2025년\n증감", f"{METRIC}\n4,532\n4,566\n34"]
        sources = [block(f"b{i}", text, index=i) for i, text in enumerate(texts)]
        row = chunk("row", sources[-1])
        result = context([row], {source["block_id"]: source for source in sources})
        self.assertEqual(len(table_year_rows(result.data.evidence_items[0])), 1)
        sources[-1]["layer"] = TABLE_FIGURE_LAYER
        result = context([row], {source["block_id"]: source for source in sources})
        self.assertEqual(table_year_rows(result.data.evidence_items[0]), [])

        printed = block("printed", f"{METRIC} 2024년 4,532백만원 → 2025년 4,566백만원 (34백만원 증가)")
        totals = ((2024, 4532000000), (2025, 4566000000))
        self.assertEqual(len(list(find_reported_changes({"printed": printed}, SCOPE[0], METRIC, totals))), 1)
        for flag in (dict(layer=TABLE_FIGURE_LAYER), dict(search_only=True)):
            self.assertEqual(list(find_reported_changes({"printed": dict(printed, **flag)}, SCOPE[0], METRIC, totals)), [])
