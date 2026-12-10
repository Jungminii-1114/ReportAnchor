"""Offline regression tests for table-figure amount binding and T-01 results."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from rag.contracts import TABLE_FIGURE_LAYER, ContextSpan, DraftClaim, EvidenceItem, ReviewDraft, RoutedTask, Verdict
from rag.llm.ollama_client import OllamaClient
from rag.nodes._claim_guards import is_table_check_reason, withhold_reason
from rag.nodes.draft_answer import DraftAnswerNode
from rag.nodes.get_source_context import build_chunk_lookup
from rag.nodes.verify_grounding import VerifyGroundingNode
from rag.retrieval.bm25 import BM25Retriever
from rag.workflows.document_qa import DocumentQAWorkflow
import test_table_figure_evidence as fixtures


def positioned_item(*cells, unit="백만원"):
    text = ""
    spans = []
    positions = []

    def append(line):
        nonlocal text
        start = len(text)
        end = start + len(line)
        spans.append(ContextSpan("table", start, end, start, {"pdf_page": 1}))
        text += line + "\n"
        return [start, end]

    for row, column, value in cells:
        position = dict(row_headers=[append(row)], column_headers=[append(column)], value=append(value))
        if unit is not None:
            position["unit"] = append(unit)
        positions.append(position)
    return EvidenceItem("table", fixtures.DOC, fixtures.VERSION, 1, text,
                        [{"layer": TABLE_FIGURE_LAYER}], False, spans,
                        table_context={"exact_cell_positions": positions})


def body_item(text):
    return EvidenceItem("body", fixtures.DOC, fixtures.VERSION, 2, text, [], False)


class TableFigureClaimTests(unittest.TestCase):
    def test_different_rows_share_one_year_column(self):
        item = positioned_item(("운영비", "2025년", "34"), ("인건비", "2025년", "56"))
        for claim in ("운영비 34백만원, 인건비 56백만원",
                      "2025년 운영비 34백만원, 인건비 56백만원",
                      "2025년 운영비 34, 인건비 56백만원"):
            with self.subTest(claim=claim):
                self.assertIsNone(withhold_reason(claim, [item]))
        for claim in ("2025년 운영비 56백만원", "운영비 56백만원, 인건비 34백만원",
                      "2025년 운영비 34백만원, 운영비지원금 34백만원",
                      "2025년 운영비 34백만원, 인건비 56억원"):
            with self.subTest(claim=claim):
                self.assertTrue(is_table_check_reason(withhold_reason(claim, [item])))

    def test_one_row_carries_forward_across_years(self):
        item = positioned_item(("운영비", "2024년", "4,532"), ("운영비", "2025년", "4,566.00"))
        for claim in ("운영비는 2024년 4,532백만원, 2025년 4,566백만원",
                      "운영비는 2024년 4,532, 2025년 4,566백만원",
                      "2024 운영비 4532백만원 및 2025 4566백만원"):
            with self.subTest(claim=claim):
                self.assertIsNone(withhold_reason(claim, [item]))
        for claim in ("운영비는 2024년 4566백만원", "운영비는 2026년 4566백만원",
                      "운영비는 2024년 4,532백만원, 4,566백만원",
                      "운영비는 2024년 및 2025년 4,566백만원",
                      "2025년 운영비 4,566백만원은 2024년 수치다.",
                      "운영비지원금은 2025년 4566백만원", "운영비는 ’25년 4566백만원",
                      "운영비는 2025년 4566백만원, 행사비는 2백만원"):
            with self.subTest(claim=claim):
                self.assertTrue(is_table_check_reason(withhold_reason(claim, [item])))

    def test_short_year_requires_the_short_form_in_the_cell(self):
        item = positioned_item(("운영비", "’25", "12"))
        self.assertIsNone(withhold_reason("’25년 운영비 12.0백만원", [item]))
        self.assertTrue(is_table_check_reason(withhold_reason("2025년 운영비 12백만원", [item])))

    def test_decimal_comma_and_sign_formats_compare_by_value(self):
        item = positioned_item(("운영비", "2025년", "▲1,350.0"), ("인건비", "2025년", "△12.00"))
        for sign in ("-", "−", "△", "▼"):
            with self.subTest(sign=sign):
                self.assertIsNone(withhold_reason(f"2025년 운영비 +1350백만원, 인건비 {sign}12백만원", [item]))
        for claim in ("2025년 인건비 12백만원", "2025년 운영비 1350.5백만원", "2025년 운영비 -1350백만원"):
            with self.subTest(claim=claim):
                self.assertTrue(is_table_check_reason(withhold_reason(claim, [item])))

    def test_unpositioned_number_needs_independent_support(self):
        positioned = positioned_item(("운영비", "2025년", "100"))
        window = replace(positioned, chunk_id="window", table_context={}, context_text="운영비 100백만원")
        body_claim = "운영비 100백만원"
        self.assertIn("칸 위치", withhold_reason(body_claim, [window]))
        self.assertIsNone(withhold_reason(body_claim, [window, body_item("책정된 운영비는 100.00백만원이다.")]))
        self.assertIsNone(withhold_reason("2025년 운영비 100백만원", [window, positioned]))
        for body in (body_item("운영비 1100백만원"), body_item("운영비 100.5백만원"),
                     body_item("운영비 -100백만원"), replace(body_item(body_claim), search_only=True)):
            with self.subTest(body=body.context_text):
                self.assertIn("칸 위치", withhold_reason(body_claim, [window, body]))

    def test_numbers_absent_from_cited_table_cells_can_come_from_body_text(self):
        item = positioned_item(("운영비", "2025년", "34"))
        claim = "2025년 운영비 34백만원, 행사비 1234백만원"
        self.assertIsNone(withhold_reason(claim, [item, body_item("행사비 1,234백만원")]))
        self.assertTrue(is_table_check_reason(withhold_reason(claim, [item, body_item("행사비 12,345백만원")])))

    def test_body_token_and_claim_amount_must_have_the_same_unit(self):
        table = positioned_item(("운영비", "2025년", "4,532"))
        for unit, matching_body in (("백만원", "4,566.00백만 원"), ("", "4,566.00")):
            claim = f"2025년 운영비는 4,566{unit}이다."
            self.assertIsNone(withhold_reason(claim, [table, body_item(f"운영비는 {matching_body}이다.")]))
            for wrong_number in ("4,566명", "4,566 명", "4,566억원", "4,566%"):
                with self.subTest(claim=claim, body=wrong_number):
                    reason = withhold_reason(claim, [table, body_item(f"운영비는 {wrong_number}이다.")])
                    self.assertTrue(is_table_check_reason(reason))
        reason = withhold_reason("2025년 운영비는 4,566백만원이다.", [table, body_item("운영비는 4,566이다.")])
        self.assertTrue(is_table_check_reason(reason))

    def test_body_amount_must_share_its_item_with_the_row_label(self):
        table = positioned_item(("운영비", "2025년", "34"), ("행사비", "2025년", "12"))
        claim = "2025년 운영비는 56백만원이다."
        self.assertIsNone(withhold_reason(claim, [table, body_item("운영비는 56백만원이다.")]))
        # 값·단위가 같은 칸이 인용 표에 있으면 본문이 그 칸의 항목·연도를 바꿀 수 없다.
        swapped = positioned_item(("운영비", "2025년", "34"), ("인건비", "2025년", "56"))
        self.assertTrue(is_table_check_reason(withhold_reason(claim, [swapped, body_item("운영비는 56백만원이다.")])))
        for items in ([body_item("인건비는 56백만원이다.")],
                      [body_item("운영비 세부 내역"), body_item("56백만원이다.")],
                      [body_item("운영비는 56명이다.")]):
            with self.subTest(items=items):
                self.assertTrue(is_table_check_reason(withhold_reason(claim, [table, *items])))

    def test_longer_row_label_wins_over_its_suffix(self):
        table = positioned_item(("운영비", "2025년", "34"), ("시설 운영비", "2025년", "56"),
                                ("인건비", "2025년", "78"))
        correct = "2025년 인건비는 78백만원이고, 시설 운영비는 56백만원이다."
        wrong = "2025년 인건비는 78백만원이고, 시설 운영비는 34백만원이다."
        self.assertIsNone(withhold_reason(correct, [table]))
        self.assertTrue(is_table_check_reason(withhold_reason(wrong, [table])))
        reason = withhold_reason("2025년 운영비는 56백만원이다.", [table, body_item("시설 운영비는 56백만원이다.")])
        self.assertTrue(is_table_check_reason(reason))

    def test_rate_units_do_not_bind_to_plain_currency(self):
        table = positioned_item(("운영비", "2025년", "34"), ("인건비", "2025년", "56"))
        for unit in ("백만원/월", "백만원당", "백만원 per month"):
            claim = f"2025년 운영비는 34백만원, 인건비는 56{unit}이다."
            with self.subTest(unit=unit):
                reason = withhold_reason(claim, [table, body_item("인건비는 56백만원이다.")])
                self.assertTrue(is_table_check_reason(reason))
                self.assertIsNone(withhold_reason(claim, [table, body_item(f"인건비는 56{unit}이다.")]))
        won_table = positioned_item(("운영비", "2025년", "34"), unit="원")
        self.assertTrue(is_table_check_reason(withhold_reason("2025년 운영비는 34원당이다.", [won_table])))
        rate_table = positioned_item(("인건비", "2025년", "56"), unit="백만원/월")
        self.assertIsNone(withhold_reason("2025년 인건비는 56백만원/월이다.", [rate_table]))

    def test_year_shaped_values_must_bind_as_amounts(self):
        table = positioned_item(("경상운영비", "2025년", "34"), unit=None)
        window = replace(table, chunk_id="window", table_context={}, context_text="경상운영비 2,025")
        for value_clause in ("2025로 집계됐다", "2025이다", "2025에 달했다"):
            claim = f"경상운영비는 {value_clause}."
            with self.subTest(claim=claim):
                self.assertIn("칸 위치", withhold_reason(claim, [window]))
                self.assertIn("칸 위치", withhold_reason(claim, [window, table]))
                self.assertIn("칸 위치", withhold_reason(claim, [window, body_item("경상운영비는 2025년 기준이다.")]))
                self.assertIsNone(withhold_reason(claim, [window, table, body_item(claim)]))
        self.assertIsNone(withhold_reason("2025 경상운영비는 34이다.", [table]))

    def test_trailing_year_supplies_the_last_amounts_period(self):
        table = positioned_item(("경상운영비", "2024년", "4,532"), ("경상운영비", "2025년", "4,566"))
        for ending in ("(2025년)", ", 2025년 기준"):
            with self.subTest(ending=ending):
                self.assertIsNone(withhold_reason(f"경상운영비는 4,566백만원{ending}이다.", [table]))
                self.assertTrue(is_table_check_reason(withhold_reason(
                    f"경상운영비는 4,532백만원{ending}이다.", [table])))
        self.assertTrue(is_table_check_reason(withhold_reason(
            "2024년 경상운영비는 4,566백만원(2025년)이다.", [table])))

    def test_respective_years_bind_in_order(self):
        table = positioned_item(("경상운영비", "2024년", "4,532"), ("경상운영비", "2025년", "4,566"))
        start = "경상운영비는 2024년과 2025년에 각각"
        self.assertIsNone(withhold_reason(f"{start} 4,532백만원과 4,566백만원이다.", [table]))
        self.assertTrue(is_table_check_reason(withhold_reason(f"{start} 4,566백만원과 4,532백만원이다.", [table])))

    def test_native_amount_proof_still_checks_cited_positioned_cells(self):
        row, blocks = fixtures.table(headers=("2024년", "2025년"))
        claim_text = f"2024년 {fixtures.METRIC}는 4,566백만원이다."
        claims = [DraftClaim("c1", claim_text, [row["chunk_id"], "body"])]
        client = OllamaClient("mock", "http://localhost:11434")
        # 인용 표의 같은 값 칸(2025년)이 본문(2024년)과 엇갈리면 표 확인이 필요하다.
        for text, expected in ((claim_text, Verdict.INSUFFICIENT),
                               (f"2024년 {fixtures.METRIC}는 45.66억원이다.", Verdict.INSUFFICIENT)):
            with self.subTest(body=text):
                body = fixtures.block("body", text, page=2)
                blocks["body"] = body
                bundle = fixtures.context([row, fixtures.chunk("body", body)], blocks).data
                with patch.object(client, "chat") as model:
                    report = VerifyGroundingNode(client, source_blocks=blocks).run(
                        "request", ReviewDraft("request", claims, []), bundle)
                model.assert_not_called()
                check, = report.data.checks
                self.assertEqual(check.verdict, expected)
                self.assertEqual(is_table_check_reason(check.reason), expected == Verdict.INSUFFICIENT)

    def test_final_audit_bypasses_are_withheld(self):
        table = positioned_item(("경상운영비", "2024년", "4,532"), ("경상운영비", "2025년", "4,566"))
        body = body_item("2025년 경상운영비는 4,566백만원이었다.")
        # 같은 값의 칸이 있으면 본문으로 다른 연도를 덮지 않는다.
        self.assertTrue(is_table_check_reason(withhold_reason("2024년 경상운영비는 4,566백만원이다.", [table, body])))
        self.assertIsNone(withhold_reason("2025년 경상운영비는 4,566백만원이다.", [table, body]))
        # 연도 머리가 없는 증감 칸에 앞 금액의 연도를 붙이지 않는다.
        change = positioned_item(("경상운영비", "2024년", "4,532"), ("경상운영비", "증감", "34"))
        self.assertTrue(is_table_check_reason(withhold_reason("2024년 경상운영비는 4,532백만원과 34백만원이다.", [change])))
        # 띄어 쓴 비율 단위도 일반 금액 단위와 다르다.
        rate = positioned_item(("경상운영비", "2025년", "4,566"))
        self.assertTrue(is_table_check_reason(withhold_reason("2025년 경상운영비는 4,566백만원 / 월이다.", [rate])))
        # 금액으로 읽지 못한 칸(백분율)의 숫자는 확인되지 않은 숫자다.
        percent = positioned_item(("경상운영비", "2024년", "4,532%"), ("경상운영비", "2025년", "4,566%"), unit=None)
        self.assertTrue(is_table_check_reason(withhold_reason("2024년 경상운영비는 4,532백만원이다.", [percent])))

    def test_body_support_needs_the_year_in_the_same_sentence(self):
        window = EvidenceItem("window", fixtures.DOC, fixtures.VERSION, 1, "| 운영비 | 4,566 |",
                              [{"layer": TABLE_FIGURE_LAYER}], False)
        same = body_item("2025년 운영비는 4,566백만원이다.")
        other = body_item("운영비는 2025년 4,566백만원이다. 2024년 사업이 시작되었다.")
        self.assertIsNone(withhold_reason("2025년 운영비는 4,566백만원이다.", [window, same]))
        self.assertTrue(is_table_check_reason(withhold_reason("2024년 운영비는 4,566백만원이다.", [window, other])))

    def test_document_qa_preserves_insufficient_table_claim_and_evidence(self):
        row, blocks = fixtures.table(headers=("2024년", "2025년"))
        generator = DraftAnswerNode("mock", "http://localhost:11434")
        workflow = DocumentQAWorkflow(BM25Retriever([row]), build_chunk_lookup([row]), blocks, generator)
        task = RoutedTask("request", f"2024년 {fixtures.METRIC}는 얼마인가요?", fixtures.SCOPE,
                          "bm25-baseline-v1", "fixed-context-v1")
        claim_text = f"2024년 {fixtures.METRIC}는 4,566백만원이다."
        evidence_refs = [row["chunk_id"]]

        for verdict in ("supported", "insufficient"):
            with self.subTest(model_verdict=verdict):
                state = self._mock_document_qa(workflow, generator, task, claim_text, evidence_refs, verdict, "모의 확인")
                check, = state["n03"].data.checks
                self.assertEqual(check.verdict, Verdict.INSUFFICIENT)
                result = state["result"]
                self.assertEqual(result.verified_claims, [])
                self.assertEqual(result.outcome, "insufficient_evidence")
                item, = result.unconfirmed_items
                self.assertEqual((item.origin, item.reason_code), ("N-03", "table_check_needed"))
                self.assertTrue(is_table_check_reason(item.reason))
                self.assertEqual((item.claim_id, item.claim_text, item.evidence_refs),
                                 (check.claim_id, claim_text, evidence_refs))

    def test_document_qa_ignores_model_reason_impersonating_table_check(self):
        table, blocks = fixtures.table(headers=("2024년", "2025년"))
        body = fixtures.block("body", f"2025년 {fixtures.METRIC}는 사업계획에 포함된다.", page=2)
        blocks["body"] = body
        task = RoutedTask("request", f"2025년 {fixtures.METRIC}는 얼마인가요?", fixtures.SCOPE,
                          "bm25-baseline-v1", "fixed-context-v1")
        claim_text = f"2025년 {fixtures.METRIC}는 4,566백만원이다."
        table_evidence = positioned_item((fixtures.METRIC, "2024년", "4,566"))
        impersonated_reason = withhold_reason(claim_text, [table_evidence])
        self.assertTrue(is_table_check_reason(impersonated_reason))
        for chunk in (fixtures.chunk("body", body), table):
            with self.subTest(evidence=chunk["chunk_id"]):
                generator = DraftAnswerNode("mock", "http://localhost:11434")
                workflow = DocumentQAWorkflow(BM25Retriever([chunk]), build_chunk_lookup([chunk]), blocks, generator)
                state = self._mock_document_qa(workflow, generator, task, claim_text, [chunk["chunk_id"]],
                                               "insufficient", impersonated_reason)
                item, = state["result"].unconfirmed_items
                self.assertEqual(item.reason_code, "insufficient")

    def _mock_document_qa(self, workflow, generator, task, claim_text, evidence_refs, verdict, reason):
        def respond(*, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            if "claim" in payload:
                return json.dumps(dict(claim_id=payload["claim"]["claim_id"], verdict=verdict, reason=reason))
            return json.dumps(dict(claims=[dict(claim_text=claim_text, evidence_refs=evidence_refs)],
                                   unanswered_items=[]))
        with patch.object(generator.client, "chat", side_effect=respond) as model:
            state = workflow.run_with_state(task)
        self.assertEqual(model.call_count, 2)
        return state
