"""N-03 묶음 응답·호출 예산과 N-03/N-04의 원문 위치 계약."""
import json
import unittest
from unittest.mock import patch

from rag.contracts import ClaimVerification, DraftClaim, EvidenceBundle, EvidenceItem, ReviewDraft, Verdict
from rag.llm.response_schemas import batch_verification_response_schema, verification_response_schema
from rag.nodes._claim_guards import scope_page_withhold_reason, withhold_reason
from rag.nodes.draft_answer import DraftAnswerNode
from rag.nodes.verify_grounding import VerifyGroundingNode


def check(claim_id, verdict="supported", reason="원문과 일치합니다."):
    return dict(claim_id=claim_id, verdict=verdict, reason=reason)


class FakeClient:
    provider = "local"
    model = "fake"
    base_url = "http://localhost:11434"
    timeout = 10

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, messages, *, response_format):
        self.calls.append((json.loads(messages[1]["content"]), response_format))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return json.dumps(response, ensure_ascii=False)


def evidence(chunk="a", doc="doc", page=5):
    return EvidenceItem(chunk, doc, "v1", 1, f"원문 {chunk}에 계획을 제시했다.",
                        [{"source_locator": {"pdf_page": page}}], False)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.claims = [DraftClaim(key, f"{key}의 계획을 제시했다.", [key]) for key in "abc"]
        self.bundle = EvidenceBundle("r", [evidence(key) for key in "abc"], "profile")

    def verify(self, node, **options):
        return node.run("r", ReviewDraft("r", self.claims, []), self.bundle, **options)

    def test_batch_size_range(self):
        for size in (0, 5, -1, True, 2.0):
            with self.subTest(size=size), self.assertRaises(ValueError):
                VerifyGroundingNode(FakeClient(), batch_size=size)

    def test_three_independent_checks_in_one_call_and_input_order(self):
        client = FakeClient({"checks": [check("c", "contradicted"), check("a"), check("b", "insufficient")]})
        result = self.verify(VerifyGroundingNode(client, batch_size=3))
        self.assertEqual(result.status, "success")
        self.assertEqual([item.claim_id for item in result.data.checks], list("abc"))
        self.assertEqual([item.verdict for item in result.data.checks],
                         [Verdict.SUPPORTED, Verdict.INSUFFICIENT, Verdict.CONTRADICTED])
        self.assertEqual(result.diagnostics["model_calls"].count, 1)
        self.assertEqual(len(client.calls), 1)
        payload, schema = client.calls[0]
        self.assertEqual(schema, batch_verification_response_schema(list("abc")))
        self.assertNotIn("evidence_pool", payload)
        for row, claim in zip(payload["claims"], self.claims):
            self.assertEqual(row["claim_id"], claim.claim_id)
            self.assertEqual([item["chunk_id"] for item in row["evidence"]], claim.evidence_refs)
            self.assertIn("numeric_hints", row)

    def test_shared_evidence_is_serialized_once_and_refs_stay_isolated(self):
        self.claims[1].evidence_refs = ["b", "a"]
        client = FakeClient({"checks": [check(key) for key in "abc"]})
        result = self.verify(VerifyGroundingNode(client, batch_size=4))
        payload, _ = client.calls[0]
        self.assertEqual(set(payload["evidence_pool"]), set("abc"))
        self.assertEqual(json.dumps(payload, ensure_ascii=False).count("원문 a"), 1)
        for claim, row, item in zip(self.claims, payload["claims"], result.data.checks):
            self.assertEqual(row["evidence_ids"], claim.evidence_refs)
            self.assertNotIn("evidence", row)
            self.assertEqual(item.evidence_refs, claim.evidence_refs)

    def test_bad_batch_is_discarded_and_all_claims_fall_back(self):
        for bad in ([], {}, {"checks": [check("a"), check("b")]},
                    {"checks": [check("a"), check("b"), check("a")]},
                    {"checks": [check("a"), check("b"), check("x")]},
                    {"checks": [check("a"), check("b"), check("c", "unknown")]},
                    {"checks": [check("a"), check("b"), check("c", reason="  ")]}):
            with self.subTest(bad=bad):
                client = FakeClient(bad, *(check(key, "contradicted") for key in "abc"))
                result = self.verify(VerifyGroundingNode(client, batch_size=3))
                self.assertEqual(result.status, "success")
                self.assertEqual(result.diagnostics["model_calls"].count, 4)
                self.assertEqual([row["claim"]["claim_id"] for row, _ in client.calls[1:]], list("abc"))
                self.assertEqual([item.verdict for item in result.data.checks], [Verdict.CONTRADICTED] * 3)

    def test_fallback_checks_deadline_and_limit_before_each_attempt(self):
        for options in (dict(max_model_calls=2), dict(deadline=8, clock=iter([1, 2, 8, 9]).__next__)):
            with self.subTest(options=options):
                client = FakeClient({"checks": []}, check("a"))
                result = self.verify(VerifyGroundingNode(client, batch_size=3), **options)
                self.assertEqual(result.status, "success")
                self.assertEqual(result.diagnostics["model_calls"].count, 2)
                self.assertEqual([item.reason_code for item in result.data.checks],
                                 [None, "budget_exhausted", "budget_exhausted"])
                self.assertEqual(result.diagnostics["verify_claims"].failed_items, [])

    def test_fallback_failure_is_isolated_and_next_batch_keeps_its_budget(self):
        self.claims.append(DraftClaim("d", "별도 계획을 제시했다.", ["a"]))
        client = FakeClient(ValueError("빈 응답"), check("a"), {}, {"checks": [check("d"), check("c")]})
        result = self.verify(VerifyGroundingNode(client, batch_size=2), max_model_calls=4)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.diagnostics["model_calls"].count, 4)
        self.assertEqual([item.claim_id for item in result.data.checks], ["a", "c", "d"])
        self.assertEqual([item.ref for item in result.diagnostics["verify_claims"].failed_items], ["b"])
        self.assertEqual([row["claim_id"] for row in client.calls[-1][0]["claims"]], ["c", "d"])

    def test_page_gate_precedes_grouping_and_preserves_order(self):
        self.claims[1].claim_text = "PDF 3쪽에 계획을 제시했다."
        client = FakeClient({"checks": [check("c"), check("a")]})
        result = self.verify(VerifyGroundingNode(client, batch_size=2))
        self.assertEqual([row["claim_id"] for row in client.calls[0][0]["claims"]], ["a", "c"])
        self.assertEqual([item.reason_code for item in result.data.checks], [None, "page_mismatch", None])
        self.assertEqual(result.diagnostics["model_calls"].count, 1)

    def test_exhausted_budget_does_not_skip_deterministic_checks(self):
        self.claims[1].claim_text = "PDF 2쪽에서 계획을 제시했다."
        for options in (dict(max_model_calls=0), dict(deadline=3, clock=lambda: 4)):
            with self.subTest(options=options):
                client = FakeClient()
                result = self.verify(VerifyGroundingNode(client, batch_size=2), **options)
                self.assertEqual(result.diagnostics["model_calls"].count, 0)
                self.assertEqual(result.diagnostics["model_calls"].status, "skipped")
                self.assertEqual([item.reason_code for item in result.data.checks],
                                 ["budget_exhausted", "page_mismatch", "budget_exhausted"])

    def test_http_retries_and_failed_calls_count_toward_limit(self):
        client = FakeClient(TimeoutError())
        client.http_attempts = lambda: 10 + len(client.calls) * 2
        result = self.verify(VerifyGroundingNode(client), max_model_calls=2)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.diagnostics["model_calls"].count, 2)
        self.assertEqual(result.diagnostics["verify_claims"].failed_items[0].ref, "a")
        self.assertEqual([item.reason_code for item in result.data.checks], ["budget_exhausted"] * 2)

    def test_invalid_input_still_has_zero_attempts(self):
        self.claims.append(self.claims[0])
        result = self.verify(VerifyGroundingNode(FakeClient()))
        self.assertEqual(result.status, "error")
        self.assertEqual(result.diagnostics["model_calls"].count, 0)

    def test_default_messages_and_single_response_schema(self):
        client = FakeClient(*(check(key) for key in "abc"))
        self.verify(VerifyGroundingNode(client, batch_size=1))
        self.assertEqual(len(client.calls), 3)
        for key, (payload, schema) in zip("abc", client.calls):
            self.assertEqual(list(payload), ["numeric_hints", "evidence", "claim"])
            self.assertEqual(payload["claim"]["claim_id"], key)
            self.assertEqual(schema, verification_response_schema(key))
            self.assertTrue({"title", "pdf_pages", "source_refs"}.isdisjoint(payload["evidence"][0]))


class PageGateTests(unittest.TestCase):
    def setUp(self):
        self.item = evidence()
        self.bundle = EvidenceBundle("r", [self.item], "profile")

    def verify(self, text, *, allow_whole_document=False, **settings):
        self.client = FakeClient(check("c"))
        node = VerifyGroundingNode(self.client, **settings)
        draft = ReviewDraft("r", [DraftClaim("c", text, ["a"])], [])
        result = node.run("r", draft, self.bundle, allow_whole_document=allow_whole_document)
        self.assertEqual(result.diagnostics["model_calls"].count, len(self.client.calls))
        return result.data.checks[0]

    def test_physical_page_mismatch_and_expanded_neighbors_are_not_proof(self):
        self.item.expanded_source_refs = [{"source_locator": {"pdf_page": 6}}]
        for text in ("PDF 6쪽", "PDF 6페이지", "PDF p.6", "6쪽", "p.6", "p6", "P. 6"):
            with self.subTest(text=text):
                result = self.verify(f"{text}에 계획을 제시했다.")
                self.assertEqual(result.verdict, Verdict.INSUFFICIENT)
                self.assertEqual(result.reason_code, "page_mismatch")
                self.assertEqual(self.client.calls, [])

    def test_specific_page_requires_original_source_even_with_label(self):
        self.item.source_refs = [{"source_locator": {"pdf_page": 7}}]
        result = self.verify("PDF 5쪽에 있다.", page_labels={("doc", 7): "5"})
        self.assertEqual(result.reason_code, "page_mismatch")
        self.assertEqual(self.client.calls, [])

    def test_printed_page_offset_and_label(self):
        self.assertEqual(self.verify("본문 1쪽").reason_code, "page_ambiguous")
        self.assertEqual(self.client.calls, [])
        self.assertEqual(self.verify("본문 1쪽", page_labels={("doc", 5): "1"}).verdict, Verdict.SUPPORTED)
        self.assertEqual(self.client.calls[0][0]["evidence"][0]["pdf_pages"], [5])
        self.assertEqual(self.verify("본문 1쪽", page_labels={("doc", 6): "1"}).reason_code, "page_mismatch")
        self.item.source_refs = [{"source_locator": {"pdf_page": 14}}]
        self.assertEqual(self.verify("본문 1쪽").reason_code, "page_mismatch")

    def test_ranges_lists_counts_and_non_page_numbers(self):
        self.item.source_refs = [{"source_locator": {"pdf_pages": [3, 7]}}]
        for text in ("2-3쪽", "2-3페이지", "3쪽과 7쪽", "5쪽 분량", "50쪽짜리", "2025년 5%", "10000쪽"):
            with self.subTest(text=text):
                self.assertIsNone(scope_page_withhold_reason(text, [self.item]))
        self.assertEqual(scope_page_withhold_reason("2쪽과 3쪽", [self.item])[0], "page_ambiguous")
        self.assertEqual(scope_page_withhold_reason("8-9쪽", [self.item])[0], "page_mismatch")

    def test_document_name_and_page_must_match_the_cited_document(self):
        names = {"doc": ["H1"], "other": ["H10"]}
        result = self.verify("H10에서 제시했다.", document_names=names)
        self.assertEqual(result.reason_code, "scope_mismatch")
        self.assertEqual(self.client.calls, [])
        items = [self.item, evidence("b", "other", 7)]
        hold = scope_page_withhold_reason("H1의 PDF 7쪽", items, document_names=names)
        self.assertEqual(hold[0], "page_mismatch")

    def test_supported_source_amount_still_passes_through_gate(self):
        proof = ClaimVerification("c", Verdict.SUPPORTED, "원문 대조 완료", ["a"])
        with patch("rag.nodes.verify_grounding.verify_source_amount", return_value=proof):
            result = self.verify("PDF 2쪽의 예산은 10원이다.")
        self.assertEqual(result.reason_code, "page_mismatch")
        self.assertEqual(self.client.calls, [])

    def test_whole_document_exception_preserves_other_guards(self):
        text = "보고서 전체에 계획을 제시했다."
        self.assertEqual(self.verify(text).verdict, Verdict.INSUFFICIENT)
        self.assertEqual(self.verify(text, allow_whole_document=True).verdict, Verdict.SUPPORTED)
        self.assertIsNotNone(withhold_reason("보고서 전체를 요약해 줘", [self.item], allow_whole_document=True))

    def test_location_fields_are_opt_in_short_and_original_only(self):
        self.item.source_refs.append({"pdf_pages": [5, 3]})
        self.item.expanded_source_refs = [{"source_locator": {"pdf_page": 7}}]
        names = {"doc": ["가" * 45, "H1"]}
        self.verify("H1의 계획", document_names=names)
        verify_entry = self.client.calls[0][0]["evidence"][0]
        node = DraftAnswerNode("fake", self.client.base_url, client=self.client, document_names=names)
        for entry in (verify_entry, node._prepare_evidence(self.bundle)[0]):
            self.assertEqual(entry["title"], "가" * 40)
            self.assertEqual(entry["pdf_pages"], [3, 5])
            self.assertNotIn("source_refs", entry)
        plain = DraftAnswerNode("fake", self.client.base_url, client=self.client)
        self.assertTrue({"title", "pdf_pages"}.isdisjoint(plain._prepare_evidence(self.bundle)[0]))
