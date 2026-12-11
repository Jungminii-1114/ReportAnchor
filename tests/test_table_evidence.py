"""Regression for retrieving two year-labelled amounts from a flattened PDF row."""
import json
import unittest
from unittest.mock import patch

from rag.contracts import ContextSpan, DraftClaim, EvidenceBundle, EvidenceItem, ReviewDraft, Verdict
from rag.nodes._table_evidence import (
    direct_table_values, direct_total_lookups, find_explicit_total, table_year_rows, verify_explicit_table_row,
    verify_explicit_table_total,
)
from rag.nodes.draft_answer import DraftAnswerNode
from rag.nodes.verify_grounding import VerifyGroundingNode


def evidence(*blocks):
    spans, parts = [], []
    offset = 0
    for index, (text, page) in enumerate(blocks):
        end = offset + len(text)
        parts.append(text)
        spans.append(ContextSpan(str(index), offset, end, 0, {"pdf_page": page}, len(text)))
        offset = end + 1
    return EvidenceItem("chunk", "doc", "v1", 1, "\n".join(parts), [], False, spans)


class TableEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.header = (
            ("❍조달재원\n", 109), ("예산(백만원)\n", 109), ("구   분\n", 109),
            ("주요 사유\n’24년\n’25년\n증감\n", 109),
        )
        self.row = ("출 연 금\n2,607\n2,638\n31 ∘ 공공요금 인상\n", 109)

    def test_generation_and_verification_get_the_same_year_cells(self):
        item = evidence(*self.header, self.row)
        expected = [dict(pdf_page=109, table_section="조달재원", row_label="출연금",
                         unit="백만원", year_values={"’24년": "2,607", "’25년": "2,638"})]
        self.assertEqual(table_year_rows(item), expected)
        draft = DraftAnswerNode("mock", "http://localhost:11434")
        self.assertEqual(draft._prepare_evidence(EvidenceBundle("r", [item], "p"))[0]["table_year_rows"], expected)
        verifier = VerifyGroundingNode(draft.client)
        messages = verifier._build_verification_messages(DraftClaim("c", "2025년 출연금은 2,638백만원이다.", ["chunk"]),
                                                       [item], {})
        self.assertEqual(json.loads(messages[1]["content"])["evidence"][0]["table_year_rows"], expected)

    def test_direct_lookup_handles_each_year_and_leaves_other_requests_to_model(self):
        item = evidence(("경상운영비 (’24년) 4,532백만원 → (’25년) 4,566백만원\n", 109),
                        *self.header, self.row)
        item.source_refs = [{"block_id": "5"}]
        question = "경상운영비 조달재원 출연금은?\n몇 페이지, 어디에 있는지 근거와 함께 알려줘"
        draft = DraftAnswerNode("mock", "http://localhost:11434")
        result = draft.run("r", question, EvidenceBundle("r", [item], "p"))
        self.assertEqual(result.diagnostics["call_ollama"].status, "skipped")
        self.assertEqual(result.data.unanswered_items, [])
        self.assertEqual([c.claim_text for c in result.data.claims], [
            "’24년 경상운영비 조달재원 출연금 금액은 2,607백만원이다.",
            "’25년 경상운영비 조달재원 출연금 금액은 2,638백만원이다.",
        ])
        selected = direct_table_values("’25년 경상운영비 조달재원 출연금은 얼마야?", [item])
        self.assertEqual(selected, [("’25년 경상운영비 조달재원 출연금 금액은 2,638백만원이다.", "chunk")])
        self.assertEqual(direct_table_values("인건비 조달재원 출연금은?", [item]), [])
        self.assertEqual(direct_table_values("경상운영비 조달재원 출연금이 얼마나 증가했어?", [item]), [])

    def test_row_questions_keep_year_and_check_signed_change(self):
        item = evidence(("경상운영비 운영 계획", 109), *self.header,
                        ("기타수입\n60\n39\n△21 ∘ 준비금 감액", 109))
        topic = "경상운영비 조달재원 기타수입"
        question = f"{topic}은 2024년과 2025년에 각각 얼마이고 얼마나 줄었어?"
        claims = direct_table_values(question, [item])
        self.assertEqual(len(claims), 3)
        self.assertIn("-21백만원", claims[2][0])
        for claim, _ in claims:
            self.assertTrue(verify_explicit_table_row(claim, item)[0])
        self.assertFalse(verify_explicit_table_row(claims[2][0].replace("-21", "21"), item)[0])
        self.assertFalse(verify_explicit_table_row(claims[1][0].replace("39", "60"), item)[0])

    def test_summary_request_gets_only_the_explicit_table_amounts(self):
        item = evidence(("❍지출계획", 109), *self.header[1:],
                        ("경상운영비\n4,532\n4,566\n34", 109), ("합 계\n4,532\n4,566\n34", 109))
        question = "사업 계획과 예산을 구분해 요약하고, 경상운영비 표의 2024·2025 금액을 따로 적어줘."
        values, pending = direct_total_lookups(question, [item])
        self.assertEqual([value for value, _ in values],
                         ["2024년 경상운영비 총액은 4,532백만원입니다.", "2025년 경상운영비 총액은 4,566백만원입니다."])
        self.assertEqual(len(pending), 1)
        self.assertIn("요약", pending[0])
        for claim, _ in values:
            self.assertTrue(verify_explicit_table_total(claim, item)[0])

    def test_explicit_total_from_a_plus_b_row(self):
        blocks = (
            ("(단위 : 백만원)", 112), ("구 분\n금 액\n비 고", 112),
            ("’24년 경상운영비(A)\n4,532", 112), ("특이소요\n+34 ∙증액", 112),
            ("’25년\n증감내역", 112), ("합 계(B)\n+34", 112), ("’25년 경상운영비(A+B)\n4,566", 112),
        )
        item = evidence(*blocks)
        total = find_explicit_total("2025", "경상운영비", [item])
        self.assertEqual(item.context_text[slice(*total.context_range)], blocks[-1][0])
        item.source_refs = [{"block_id": "6", "source_locator": {"pdf_page": 112}}]
        draft = DraftAnswerNode("mock", "http://localhost:11434")
        question = "문서에 나온 2025년 경상운영비 총액은 얼마야? 근거 페이지도 알려줘."
        bundle = EvidenceBundle("r", [item], "p")
        generated = draft.run("r", question, bundle)
        self.assertEqual(generated.data.unanswered_items, [])
        claim = generated.data.claims[0].claim_text
        self.assertEqual(claim, "2025년 경상운영비 총액은 4,566백만원입니다.")
        verifier = VerifyGroundingNode(draft.client)
        result = verifier.run("r", generated.data, bundle)
        self.assertEqual(result.data.checks[0].verdict, Verdict.SUPPORTED)
        self.assertEqual(result.data.checks[0].evidence_refs, ["chunk"])
        self.assertIn("112쪽", result.data.checks[0].reason)
        self.assertEqual(result.diagnostics["call_model"].status, "skipped")

        wrong = DraftClaim("wrong", "2025년 경상운영비 총액은 34백만원입니다.", ["chunk"])
        result = verifier.run("r", ReviewDraft("r", [wrong], []), bundle)
        self.assertEqual(result.data.checks[0].verdict, Verdict.CONTRADICTED)

        self.assertIsNone(verify_explicit_table_total(claim.replace("2025", "2024"), item))
        self.assertFalse(verify_explicit_table_total(claim.replace("백만원", "억원"), item)[0])
        self.assertTrue(verify_explicit_table_total(claim.replace("4,566백만원", "45.66억원"), item)[0])
        self.assertIsNone(verify_explicit_table_total(claim, evidence(*blocks[:-1], (blocks[-1][0], 113))))
        self.assertIsNone(verify_explicit_table_total(claim, evidence(*blocks[:-2], ("합 계(B)\n+35", 112), blocks[-1])))


    def test_independent_verifier_checks_plain_amount_without_asking_model(self):
        text = "2025년 사업비는 120백만원이다."
        item = evidence((text, 7), ("2025년 시설비는 300백만원이다.", 7))
        item.source_refs = [{"block_id": "0"}]
        raw = {s.block_id: dict(doc_id="doc", version_sha256="v1", pdf_page=7,
                               text=item.context_text[s.context_start:s.context_end],
                               source_locator=s.source_locator) for s in item.context_spans}
        claim = DraftClaim("c", "사업비는 2025년에 1.2억원으로 잡혀 있어", ["chunk"])
        verifier = VerifyGroundingNode(DraftAnswerNode("mock", "http://localhost:11434").client, source_blocks=raw)
        with patch.object(verifier, "_call_model", side_effect=AssertionError("model called")):
            result = verifier.run("r", ReviewDraft("r", [claim], []), EvidenceBundle("r", [item], "p"))
            self.assertEqual(result.data.checks[0].verdict, Verdict.SUPPORTED)
            self.assertEqual(result.diagnostics["verify_source_amount"].count, 1)
            anchor, = result.data.checks[0].source_refs["chunk"]
            self.assertTrue(anchor["verified_anchor"])
            self.assertEqual(anchor["block_id"], "0")
            raw["0"]["text"] = text.replace("120", "900")
            result = verifier.run("r", ReviewDraft("r", [claim], []), EvidenceBundle("r", [item], "p"))
            self.assertEqual(result.data.checks[0].verdict, Verdict.INSUFFICIENT)
            self.assertFalse(result.data.checks[0].source_refs)

    def test_independent_verifier_checks_direction_as_well_as_magnitude(self):
        source = "시설비 (’24년) 1,914백만원 → (’25년) 1,765백만원, △149백만원 감"
        item = evidence((source, 110))
        item.source_refs = [{"block_id": "0"}]
        claims = [DraftClaim("decrease", "2025년 시설비는 149백만원 줄었다.", ["chunk"]),
                  DraftClaim("increase", "2025년 시설비는 149백만원 늘었다.", ["chunk"]),
                  DraftClaim("wrong_amount", "2025년 시설비는 150백만원 감소했다.", ["chunk"])]
        verifier = VerifyGroundingNode(DraftAnswerNode("mock", "http://localhost:11434").client)
        with patch.object(verifier, "_call_model", side_effect=AssertionError("model called")):
            result = verifier.run("r", ReviewDraft("r", claims, []), EvidenceBundle("r", [item], "p"))
        self.assertEqual([check.verdict for check in result.data.checks],
                         [Verdict.SUPPORTED, Verdict.CONTRADICTED, Verdict.CONTRADICTED])
        self.assertEqual({check.source_refs["chunk"][0]["source_locator"]["pdf_page"]
                          for check in result.data.checks}, {110})

    def test_independent_verifier_reads_every_prior_year_wording(self):
        item = evidence(("운영비 (’24년) 1,914백만원 → (’25년) 1,765백만원, △149백만원 감", 4))
        item.source_refs = [{"block_id": "0"}]
        verifier = VerifyGroundingNode(DraftAnswerNode("mock", "http://localhost:11434").client)
        for word in ("전년 대비", "전년보다", "전년도보다", "전년도 대비", "작년보다", "작년 대비"):
            claims = [DraftClaim("down", f"2025년 운영비는 {word} 149백만원 줄었다.", ["chunk"]),
                      DraftClaim("up", f"2025년 운영비는 {word} 149백만원 늘었다.", ["chunk"])]
            with self.subTest(word), patch.object(verifier, "_call_model", side_effect=AssertionError("model called")):
                result = verifier.run("r", ReviewDraft("r", claims, []), EvidenceBundle("r", [item], "p"))
                self.assertEqual([check.verdict for check in result.data.checks],
                                 [Verdict.SUPPORTED, Verdict.CONTRADICTED])

    def test_independent_comparison_keeps_both_rows_of_the_same_table(self):
        heading = ("경상운영비 (’24년) 4,532백만원 → (’25년) 4,566백만원", 109)
        contract = ("수탁사업\n1,865\n1,889\n24 ∘ 수탁사업", 109)
        item = evidence(heading, *self.header, self.row, contract)
        item.source_refs = [{"block_id": "5"}, {"block_id": "6"}]
        claim = DraftClaim("compare", "2025년 경상운영비 조달재원에서 출연금은 수탁사업보다 크다.", ["chunk"])
        reversed_claim = DraftClaim("reverse", claim.claim_text.replace("크다", "작다"), ["chunk"])
        verifier = VerifyGroundingNode(DraftAnswerNode("mock", "http://localhost:11434").client)
        with patch.object(verifier, "_call_model", side_effect=AssertionError("model called")):
            result = verifier.run("r", ReviewDraft("r", [claim, reversed_claim], []),
                                  EvidenceBundle("r", [item], "p"))
        self.assertEqual([check.verdict for check in result.data.checks], [Verdict.SUPPORTED, Verdict.CONTRADICTED])
        self.assertEqual([ref["block_id"] for ref in result.data.checks[0].source_refs["chunk"]], ["5", "6"])

    def test_independent_verifier_holds_conflicting_matching_original_values(self):
        item = evidence(("2025년 사업비는 120백만원이다.", 7), ("2025년 사업비는 130백만원이다.", 8))
        item.source_refs = [{"block_id": "0"}]
        claim = DraftClaim("c", "2025년 사업비는 120백만원이다.", ["chunk"])
        verifier = VerifyGroundingNode(DraftAnswerNode("mock", "http://localhost:11434").client)
        with patch.object(verifier, "_call_model", side_effect=AssertionError("model called")):
            result = verifier.run("r", ReviewDraft("r", [claim], []), EvidenceBundle("r", [item], "p"))
            self.assertEqual(result.data.checks[0].verdict, Verdict.INSUFFICIENT)
            self.assertIn("서로 충돌", result.data.checks[0].reason)

    def test_total_confirmation_checks_proposed_value_and_cites_actual_row(self):
        item = evidence(
            ("(단위 : 백만원)", 112), ("구 분\n금 액\n비 고", 112),
            ("’24년 연구비(A)\n100", 112), ("합 계(B)\n+50", 112),
            ("’25년 연구비(A+B)\n150", 112),
        )
        for asked, expected in (
            ("500", "2025년 연구비 총액은 500백만원이 아니라 150백만원입니다."),
            ("150", "2025년 연구비 총액은 150백만원이 맞습니다."),
        ):
            question = f"2025년 연구비가 {asked}백만원이라는 말이 맞아? 원문으로 확인해줘."
            self.assertEqual(direct_table_values(question, [item]), [(expected, "chunk")])
            self.assertTrue(verify_explicit_table_total(expected, item)[0])

        bad_exclusion = "2025년 연구비 총액은 150백만원이 아니라 150백만원입니다."
        self.assertFalse(verify_explicit_table_total(bad_exclusion, item)[0])
        self.assertEqual(direct_table_values("2025년 연구비가 500억원이라는 말이 맞아?", [item]),
                         [("2025년 연구비 총액은 500억원이 아니라 150백만원입니다.", "chunk")])
        self.assertEqual(direct_table_values("2025년 연구비가 500백만원이라는 말이 맞아?", []), [])

    def test_two_digit_year_is_not_bound_to_requested_century(self):
        blocks = (("(단위 : 백만원)", 112), ("구 분\n금 액\n비 고", 112), ("’24년 경상운영비(A)\n4,532", 112),
                  ("합 계(B)\n+34", 112), ("’25년 경상운영비(A+B)\n4,566", 112))
        item = evidence(*blocks)
        for question in ("문서에 나온 {}년 경상운영비 총액은 얼마야?", "{}년 경상운영비가 4,566백만원이라는 말이 맞아? 원문으로 확인해줘."):
            self.assertEqual(direct_table_values(question.format(1925), [item]), [])
            self.assertEqual(len(direct_table_values(question.format(2025), [item])), 1)
        self.assertIsNone(verify_explicit_table_total("1925년 경상운영비 총액은 4,566백만원입니다.", item))
        amount_only = evidence(("기타 항목은 1925백만원이다.", 112), *blocks)
        self.assertEqual(direct_table_values("1925년 경상운영비 총액은 얼마야?", [amount_only]), [])
        self.assertEqual(len(direct_table_values("2025년 경상운영비 총액은 얼마야?", [amount_only])), 1)
        old = evidence(("1925년도 예산서", 112), *blocks)
        self.assertEqual(len(direct_table_values("1925년 경상운영비 총액은 얼마야?", [old])), 1)
        self.assertEqual(direct_table_values("2025년 경상운영비 총액은 얼마야?", [old]), [])

    def test_compound_totals_keep_supported_and_missing_subjects_separate(self):
        item = evidence(("연구직접비\n", 112), ("❍’24년 32,750백만원 ➡ ’25년 35,997백만원(+3,247백만원, +9.9% 증)\n", 112))
        item.source_refs = [{"block_id": "1", "source_locator": {"pdf_page": 112}}]
        draft = DraftAnswerNode("mock", "http://localhost:11434")
        bundle = EvidenceBundle("r", [item], "p")
        question = "2025년 연구직접비 총액과 2035년 경상운영비 총액을 각각 알려줘."
        with patch.object(draft.client, "chat", side_effect=AssertionError("No model call")):
            result = draft.run("r", question, bundle)
            checks = VerifyGroundingNode(draft.client).run("r", result.data, bundle).data.checks
        self.assertEqual([c.claim_text for c in result.data.claims], ["2025년 연구직접비 총액은 35,997백만원입니다."])
        self.assertEqual(result.data.unanswered_items, ["2035년 경상운영비 총액은 확보한 근거에서 확인할 수 없습니다."])
        self.assertEqual([(c.verdict, c.evidence_refs) for c in checks], [(Verdict.SUPPORTED, ["chunk"])])
        self.assertIsNone(verify_explicit_table_total("2035년 연구직접비 총액은 35,997백만원입니다.", item))

    def judge(self, claim, item):
        draft = DraftAnswerNode("mock", "http://localhost:11434")
        item.source_refs = [{"block_id": "0", "source_locator": {"pdf_page": 109}}]
        reply = json.dumps(dict(claim_id="c", verdict="supported", reason="모의 지지"), ensure_ascii=False)
        with patch.object(draft.client, "chat", return_value=reply):
            result = VerifyGroundingNode(draft.client).run("r", ReviewDraft("r", [DraftClaim("c", claim, ["chunk"])], []),
                                                           EvidenceBundle("r", [item], "p"))
        return result.data.checks[0].verdict

    def test_supported_claim_is_held_when_code_cannot_confirm_scope(self):
        prose = ("경상운영비 (’24년) 4,532백만원 → (’25년) 4,566백만원\n", 109)
        def item():
            return evidence(prose, *self.header, self.row)
        for claim in ("경상운영비의 2024년 금액은 2,607백만원, 2025년은 2,638백만원이다.",
                      "1925년 경상운영비는 4,566백만원이다.", "2035년 경상운영비는 4,566백만원이다.",
                      "117쪽 전체 핵심 내용은 경상운영비이다.", "보고서 전체는 예산을 다룬다."):
            with self.subTest(claim):
                self.assertEqual(self.judge(claim, item()), Verdict.INSUFFICIENT)
        for claim in ("2025년 경상운영비 조달재원 출연금은 2,638백만원입니다.", "2025년 경상운영비는 4,566백만원이다.",
                      "’24년 경상운영비는 4,532백만원이다."):
            with self.subTest(claim):
                self.assertEqual(self.judge(claim, item()), Verdict.SUPPORTED)

    def test_inconsistent_delta_clipped_row_or_other_page_get_no_binding(self):
        bad_delta = evidence(*self.header, (self.row[0].replace("31", "13"), 109))
        other_page = evidence(*self.header, (self.row[0], 110))
        clipped = evidence(*self.header, self.row)
        last = clipped.context_spans[-1]
        clipped.context_spans[-1] = ContextSpan(last.block_id, last.context_start, last.context_end,
                                             0, last.source_locator, last.block_length + 3)
        for item in (bad_delta, other_page, clipped):
            self.assertEqual(table_year_rows(item), [])


class RequestCopyTests(unittest.TestCase):
    def test_questions_and_requests_are_not_statements(self):
        from rag.nodes._claim_guards import is_request_not_statement
        question = "사업 계획과 예산을 구분해 요약하고, 경상운영비 표의 2024·2025 금액을 따로 적어줘."
        for claim in (question, "2025년 경상운영비가 4,566백만원이라는 말이 맞아?",
                      "경상운영비는 2025년에 총 4,566백만원으로 잡혀 있어?", "2025년 경상운영비를 알려줘.",
                      "2025년 경상운영비는 5,000백만원이 맞지"):
            with self.subTest(claim):
                self.assertTrue(is_request_not_statement(claim))
        for claim in ("2025년 경상운영비 총액은 4,566백만원이 맞습니다.", "2025년 경상운영비는 4,566백만원이다.",
                      "경상운영비는 2024년 4,532백만원에서 2025년 4,566백만원으로 증가한다."):
            with self.subTest(claim):
                self.assertFalse(is_request_not_statement(claim))
