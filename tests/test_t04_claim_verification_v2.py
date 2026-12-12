import hashlib
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from rag.contracts import (
    ClaimVerification, ContextExpansionConfig, EvidenceSource, NodeResult, StepDiagnostic,
    VerificationReport, Verdict,
)
from rag.nodes.get_source_context import build_chunk_lookup, group_blocks_by_page
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.dense import DenseRetriever, EmbeddingError, OllamaEmbeddingClient
from rag.retrieval.hybrid import HybridRetriever
from rag.workflows.claim_verification import (
    AtomFinding, ClaimReviewFinding, ClaimReviewTask, ClaimScope, ClaimVerificationWorkflow, _aggregate,
)

from test_dense_retrieval import FakeEmbedder, local_model_metadata
from test_issue77_gates import DOCUMENT, anchored_chunk, block


STATEMENT = "지역센터는 온라인 신청을 받는다."
COMPOUND = "센터는 신청을 받고, 상담하고, 심사하고, 결과를 공지한다."


class Client:
    def __init__(self, respond):
        self.respond = respond
        self.requests = []

    def chat(self, messages, *, response_format):
        payload = json.loads(messages[-1]["content"])
        self.requests.append((payload, response_format))
        return json.dumps(self.respond(payload), ensure_ascii=False)


class Retriever:
    tokenizer_version = "fixture"
    index = SimpleNamespace()

    def __init__(self, chunks):
        self.chunks = chunks
        self.questions = []
        self.primed = []
        self.cleared = 0

    def prime_queries(self, questions):
        self.primed.append(questions)

    def clear_query_cache(self):
        self.cleared += 1

    def search(self, question, top_k):
        self.questions.append(question)
        return [dict(chunk_id=row["chunk_id"], chunk=row, rank=i, score=1)
                for i, row in enumerate(self.chunks[:top_k], 1)]


class Verifier:
    def __init__(self, verdicts=(), reason="대조 완료"):
        self.verdicts = verdicts
        self.reason = reason
        self.calls = []

    def run(self, request_ref, draft, evidence, **options):
        self.calls.append((request_ref, draft, evidence, options))
        checks = []
        limit = options.get("max_model_calls", len(draft.claims))
        for i, claim in enumerate(draft.claims):
            verdict = self.verdicts[i] if i < len(self.verdicts) else Verdict.SUPPORTED
            check = ClaimVerification(claim.claim_id, verdict, self.reason, claim.evidence_refs)
            if i >= limit:
                check.verdict, check.reason_code = Verdict.INSUFFICIENT, "budget_exhausted"
            checks.append(check)
        diagnostic = StepDiagnostic("success", count=min(limit, len(checks)))
        return NodeResult("success", VerificationReport(request_ref, checks[::-1]), {"model_calls": diagnostic}, None)


def decomposition(*texts):
    def respond(payload):
        key = payload["statements"][0]["statement_id"]
        return {"atoms": [dict(statement_id=key, claim_text=text, kind="fact") for text in texts]}
    return respond


def extract_first(payload):
    first = payload["passages"][0]
    return {"claims": [dict(claim_text=first["text"], origin_refs=[first["ref"]], kind="fact")]}


def document_task(pages=(), **options):
    return ClaimReviewTask("req", [], [DOCUMENT], mode="document_claims",
                           claim_scope=ClaimScope(DOCUMENT, pages), **options)


class ClaimVerificationTests(unittest.TestCase):
    def workflow(self, *blocks, respond=extract_first, verifier=None, **options):
        blocks = blocks or [block("b", 1, STATEMENT)]
        chunks = [anchored_chunk(row) for row in blocks]
        self.retriever = Retriever(chunks)
        self.client = Client(respond)
        self.verifier = verifier or Verifier()
        return ClaimVerificationWorkflow(self.retriever, build_chunk_lookup(chunks),
                                         {row["block_id"]: row for row in blocks}, self.client,
                                         verifier=self.verifier, **options)

    def test_default_fields_single_review_hook_and_question(self):
        workflow = self.workflow()
        task = ClaimReviewTask("req", ["  " + STATEMENT, "맞나요?", STATEMENT], [DOCUMENT])
        with patch.object(workflow, "_review", wraps=workflow._review) as hook:
            result = workflow.run(task)
        self.assertEqual(hook.call_count, 3)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.mode, "user_statements")
        self.assertEqual(result.model_calls, 2)
        self.assertEqual([label for label, hits in result.searches], ["주장 1", "주장 3"])
        self.assertEqual([call[0] for call in self.verifier.calls], ["req:claim_0001", "req:claim_0003"])
        self.assertEqual([call[3] for call in self.verifier.calls], [{}, {}])
        finding, question, _ = result.findings
        self.assertEqual((finding.claim_id, finding.statement, finding.verdict, finding.reason,
                          finding.error_stage, finding.atoms),
                         ("claim_0001", STATEMENT, Verdict.SUPPORTED, "대조 완료", None, []))
        source = EvidenceSource("b", "doc", "v1", [dict(block_id="b", start_offset=0,
            end_offset=len(STATEMENT), source_locator=workflow.blocks["b"]["source_locator"],
            extraction_method="unknown", verification_status="unverified")], True)
        self.assertEqual(finding.sources, [source])
        self.assertEqual(finding.origin_sources, [])
        self.assertEqual(question.reason, "확인할 사실을 평서문으로 입력하세요.")
        self.assertEqual(self.client.requests, [])

    def test_mixed_verdicts_and_narrowed_citations(self):
        texts = ["신청을 받는다.", "상담한다.", "심사한다.", "결과를 공지한다."]
        verifier = Verifier([Verdict.SUPPORTED] * 3 + [Verdict.CONTRADICTED], f'"{STATEMENT}"')
        workflow = self.workflow(block("b", 1, "안내문. " + STATEMENT), respond=decomposition(*texts),
                                 verifier=verifier, decompose=True, batch_size=4)
        result = workflow.run(ClaimReviewTask("req", [COMPOUND], [DOCUMENT]))
        parent, = result.findings
        self.assertEqual((parent.verdict, parent.confirmed_count, parent.total_atoms),
                         (Verdict.INSUFFICIENT, 3, 4))
        self.assertIn("mixed_verdicts", parent.reason_codes)
        self.assertEqual(len(parent.sources), 1)
        self.assertEqual(parent.sources[0].source_refs[0]["start_offset"], len("안내문. "))
        for atom in parent.atoms[:3]:
            self.assertEqual(atom.support_sources, parent.sources)
            self.assertEqual(atom.counter_sources, [])
        self.assertEqual(parent.atoms[-1].counter_sources, parent.sources)
        self.assertEqual(parent.atoms[-1].support_sources, [])
        self.assertEqual(len(verifier.calls), 1)
        self.assertEqual(self.retriever.primed, [texts])
        self.assertEqual(self.retriever.cleared, 1)

    def test_only_compound_or_uncertain_statements_go_to_decomposition(self):
        target = "목표를 12%로 정했다."

        def respond(payload):
            self.assertEqual(len(payload["statements"]), 1)
            kinds = [("좋다.", "opinion"), ("추진할 계획이다.", "plan"), ("늘어날 전망이다.", "forecast"),
                     ("그것이 증가했다.", "ambiguous"), (target, "fact")]
            return {"atoms": [dict(statement_id="claim_0002", claim_text=text, kind=kind)
                              for text, kind in kinds]}

        workflow = self.workflow(respond=respond, decompose=True)
        result = workflow.run(ClaimReviewTask("req", [STATEMENT, "좋고 늘어날 전망이며 " + target], [DOCUMENT]))
        parent = result.findings[1]
        self.assertEqual(self.retriever.questions, [STATEMENT, target])
        self.assertEqual([atom.reason_codes for atom in parent.atoms],
                         [["not_verifiable"]] * 3 + [["ambiguous_context"], []])
        self.assertEqual((parent.confirmed_count, parent.total_atoms), (1, 1))

    def test_final_citation_outside_the_written_page_is_withheld(self):
        page3, page7 = block("p3", 3, STATEMENT), block("p7", 7, STATEMENT)

        class OtherPageVerifier(Verifier):
            def run(self, request_ref, draft, evidence, **options):
                result = super().run(request_ref, draft, evidence, **options)
                for check in result.data.checks:  # 판정이 다른 쪽 원문을 직접 인용한 경우
                    check.source_refs = {ref: [dict(block_id="p7", start_offset=0, end_offset=len(STATEMENT),
                                                    source_locator=page7["source_locator"])]
                                         for ref in check.evidence_refs}
                return result

        workflow = self.workflow(page3, page7, verifier=OtherPageVerifier(), batch_size=2)
        task = ClaimReviewTask("req", [STATEMENT], [DOCUMENT], statement_locators=[{"pages": [3]}])
        atom, = workflow.run(task).findings[0].atoms
        self.assertEqual((atom.verdict, atom.reason_codes), (Verdict.INSUFFICIENT, ["page_mismatch"]))
        self.assertEqual(atom.support_sources, [])
        self.assertEqual(len(self.verifier.calls), 1)  # 후보는 3쪽 게이트를 통과했고, 최종 인용에서 보류됐다

    def test_decomposition_that_drops_a_fact_falls_back_to_the_whole_statement(self):
        statement = "매출은 12억원이고, 직원은 30명이다."
        workflow = self.workflow(respond=decomposition("매출은 12억원이다."), decompose=True)
        result = workflow.run(ClaimReviewTask("req", [statement], [DOCUMENT]))
        self.assertEqual([atom.claim_text for atom in result.findings[0].atoms], [statement])

    def test_malformed_or_new_number_falls_back_to_statement(self):
        for respond in (lambda payload: {"wrong": []}, decomposition("예산이 93원이다.")):
            with self.subTest(respond=respond):
                workflow = self.workflow(respond=respond, decompose=True)
                result = workflow.run(ClaimReviewTask("req", [COMPOUND], [DOCUMENT]))
                self.assertEqual(self.retriever.questions, [COMPOUND])
                self.assertEqual(result.model_calls, 2)

    def test_limit_budget_and_request_caches(self):
        texts = [f"{letter} 사업을 운영한다." for letter in "ABCDEFGHI"]
        workflow = self.workflow(respond=decomposition(*texts), decompose=True)
        # 분해 결과가 원문 내용어를 모두 담도록 원자 문장을 이어 붙인 복합문을 쓴다(_covers).
        task = ClaimReviewTask("req", [", ".join(texts)], [DOCUMENT])
        deadline = time.monotonic() + 60
        with patch("rag.nodes.get_source_context.group_blocks_by_page", wraps=group_blocks_by_page) as group, \
                patch("rag.nodes.retrieve_evidence.hashlib", wraps=hashlib) as hashing:
            result = workflow.run(task, deadline=deadline)
            self.assertEqual(group.call_count, 1)
            self.assertEqual(hashing.sha256.call_count, 1)
            workflow.run(task)
            self.assertEqual(group.call_count, 2)
            self.assertEqual(hashing.sha256.call_count, 2)
        self.assertEqual(result.model_calls, 9)
        self.assertEqual(len(result.searches), 8)
        self.assertEqual(result.unprocessed, [dict(claim_text=texts[-1], reason_code="claim_limit")])
        self.assertEqual(self.verifier.calls[0][3], dict(deadline=deadline, max_model_calls=8))

    def test_expired_deadline_stops_before_decomposition_or_search(self):
        workflow = self.workflow(decompose=True)
        result = workflow.run(ClaimReviewTask("req", [COMPOUND], [DOCUMENT]), deadline=0)
        self.assertEqual(result.findings[0].atoms[0].reason_codes, ["budget_exhausted"])
        self.assertEqual(result.model_calls, 0)
        self.assertFalse(self.client.requests or self.retriever.primed or self.verifier.calls)

    def test_http_attempts_reduce_remaining_verification_budget(self):
        texts = [f"{letter} 사업을 운영한다." for letter in "ABCDEFGH"]
        workflow = self.workflow(respond=decomposition(*texts), decompose=True)
        self.client.http_attempts = lambda: 2 * len(self.client.requests)
        result = workflow.run(ClaimReviewTask("req", [", ".join(texts)], [DOCUMENT]))
        self.assertEqual(self.verifier.calls[0][3], dict(max_model_calls=7))
        self.assertEqual(result.model_calls, 9)
        self.assertEqual(result.findings[0].atoms[-1].reason_codes, ["budget_exhausted"])

    def test_partial_context_and_statement_locator(self):
        workflow = self.workflow(block("a", 1, STATEMENT), block("b", 2, STATEMENT), batch_size=2)
        locator = dict(document_id=DOCUMENT.document_id, pages=[2])
        task = ClaimReviewTask("req", [STATEMENT], [DOCUMENT], statement_locators=(locator,))
        parent, = workflow.run(task).findings
        self.assertEqual([source.chunk_id for source in parent.sources], ["b"])
        del workflow.chunks["a"]
        parent, = workflow.run(task).findings
        self.assertEqual(parent.verdict, Verdict.INSUFFICIENT)
        self.assertEqual(parent.atoms[0].reason_codes, ["partial_context"])
        self.assertFalse(parent.atoms[0].support_sources)

    def test_missing_extraction_scope_never_searches_or_calls_model(self):
        workflow = self.workflow()
        result = workflow.run(ClaimReviewTask("req", [], [], mode="document_claims"))
        self.assertEqual((result.status, result.reason, result.model_calls), ("success", "needs_claim_scope", 0))
        self.assertFalse(result.findings or self.client.requests or self.retriever.primed or self.verifier.calls)

    def test_origin_only_is_not_support(self):
        workflow = self.workflow()
        result = workflow.run(document_task())
        parent, = result.findings
        atom, = parent.atoms
        self.assertEqual(parent.origin_refs, [f"b:0:{len(STATEMENT)}"])
        self.assertEqual(atom.verdict, Verdict.INSUFFICIENT)
        self.assertEqual(atom.reason_codes, ["single_occurrence_uncorroborated"])
        self.assertEqual(atom.evidence_note, "single_occurrence_uncorroborated")
        self.assertEqual(parent.reason_codes, atom.reason_codes)
        self.assertEqual(parent.origin_sources, atom.origin_sources)
        source, = atom.origin_sources
        self.assertEqual((source.chunk_id, source.document_id, source.document_version), ("b", "doc", "v1"))
        ref, = source.source_refs
        self.assertEqual((ref["block_id"], ref["start_offset"], ref["end_offset"]), ("b", 0, len(STATEMENT)))
        self.assertEqual(ref["source_locator"], workflow.blocks["b"]["source_locator"])
        self.assertFalse(atom.support_sources or parent.sources or self.verifier.calls)

    def test_origin_crosses_overlapping_chunk_windows(self):
        original = block("a", 1, STATEMENT)
        workflow = self.workflow(original)
        chunks = []
        for key, start, end in (("first", 0, 10), ("last", 7, len(STATEMENT))):
            chunk = anchored_chunk(original)
            chunk.update(chunk_id=key, text=STATEMENT[start:end], search_text=STATEMENT[start:end])
            chunk["source_spans"][0].update(start_char=start, end_char=end)
            chunks.append(chunk)
        workflow.chunks = build_chunk_lookup(chunks)
        workflow.retriever.chunks = chunks
        parent, = workflow.run(document_task()).findings
        self.assertEqual([(source.chunk_id, ref["start_offset"], ref["end_offset"])
                          for source in parent.origin_sources for ref in source.source_refs],
                         [("first", 0, 10), ("last", 10, len(STATEMENT))])
        self.assertFalse(parent.sources or self.verifier.calls)

    def test_parent_deduplicates_origins_and_distinguishes_mixed_holds(self):
        code = "single_occurrence_uncorroborated"
        source = EvidenceSource("c", "doc", "v1", [], False)
        for other_code in (code, "budget_exhausted"):
            atoms = [AtomFinding(str(i), "parent", STATEMENT, Verdict.INSUFFICIENT,
                                 reason_codes=[reason], origin_sources=[source])
                     for i, reason in enumerate((code, other_code))]
            parent = ClaimReviewFinding("parent", STATEMENT, None, "", atoms=atoms)
            _aggregate(parent)
            self.assertEqual(parent.origin_sources, [source])
            self.assertEqual(code in parent.reason_codes, other_code == code)

    def test_verbatim_origin_with_insufficient_cross_evidence(self):
        prefix = "이전 문장이다. "
        original = STATEMENT.replace("온라인 신청", "온라인   신청")
        origin = block("page:1", 1, prefix + original)
        other = block("other", 2, "센터는 오전에 문을 연다.")

        def respond(payload):
            passage = payload["passages"][1]
            return {"claims": [dict(claim_text=STATEMENT, origin_refs=[passage["ref"]], kind="fact")]}

        workflow = self.workflow(origin, other, respond=respond, verifier=Verifier([Verdict.INSUFFICIENT]))
        # The extraction passage need not be a search hit, and chunk and block IDs can differ.
        chunk = workflow.chunks.pop("page:1")
        chunk["chunk_id"] = "origin-chunk"
        workflow.chunks["origin-chunk"] = chunk
        workflow.retriever.chunks = [workflow.chunks["other"]]
        parent, = workflow.run(document_task((1,))).findings
        atom, = parent.atoms
        self.assertEqual(len(self.verifier.calls), 1)
        self.assertEqual((parent.verdict, atom.verdict), (Verdict.INSUFFICIENT, Verdict.INSUFFICIENT))
        self.assertEqual(atom.evidence_note, "single_occurrence_uncorroborated")
        self.assertIn(atom.evidence_note, atom.reason_codes)
        self.assertIn(atom.evidence_note, parent.reason_codes)
        self.assertFalse(atom.support_sources or atom.counter_sources or parent.sources)
        self.assertEqual(parent.origin_sources, atom.origin_sources)
        source, = parent.origin_sources
        self.assertEqual(source.chunk_id, "origin-chunk")
        ref, = source.source_refs
        self.assertEqual((ref["block_id"], ref["start_offset"], ref["end_offset"]),
                         ("page:1", len(prefix), len(prefix + original)))
        self.assertEqual(ref["source_locator"], origin["source_locator"])

    def test_insufficient_paraphrase_is_not_a_verbatim_occurrence(self):
        def respond(payload):
            response = extract_first(payload)
            response["claims"][0]["claim_text"] = "지역센터는 인터넷으로 신청을 받는다."
            return response

        workflow = self.workflow(block("a", 1, STATEMENT), block("b", 2, "다른 내용이다."),
                                 respond=respond, verifier=Verifier([Verdict.INSUFFICIENT]))
        parent, = workflow.run(document_task((1,))).findings
        self.assertEqual(parent.verdict, Verdict.INSUFFICIENT)
        self.assertIsNone(parent.atoms[0].evidence_note)
        self.assertNotIn("single_occurrence_uncorroborated", parent.reason_codes)

    def test_contradiction_keeps_origin_separate_from_counter_evidence(self):
        workflow = self.workflow(block("a", 1, STATEMENT), block("b", 2, "지역센터는 온라인 신청을 받지 않는다."),
                                 verifier=Verifier([Verdict.CONTRADICTED]))
        parent, = workflow.run(document_task((1,))).findings
        atom, = parent.atoms
        self.assertEqual(parent.verdict, Verdict.CONTRADICTED)
        self.assertIsNone(atom.evidence_note)
        self.assertNotIn("single_occurrence_uncorroborated", parent.reason_codes)
        self.assertEqual([source.chunk_id for source in parent.origin_sources], ["a"])
        self.assertEqual([source.chunk_id for source in atom.counter_sources], ["b"])
        self.assertEqual(parent.sources, atom.counter_sources)

    def test_user_statement_matching_source_has_no_extraction_note(self):
        workflow = self.workflow(verifier=Verifier([Verdict.INSUFFICIENT]), batch_size=2)
        parent, = workflow.run(ClaimReviewTask("req", [STATEMENT], [DOCUMENT])).findings
        atom, = parent.atoms
        self.assertEqual(parent.verdict, Verdict.INSUFFICIENT)
        self.assertIsNone(atom.evidence_note)
        self.assertFalse(parent.reason_codes or atom.reason_codes or parent.origin_sources or atom.origin_sources)

    def test_extraction_scope_and_second_page_evidence(self):
        def respond(payload):
            self.assertEqual(payload["focus_text"], "온라인")
            self.assertEqual([row["text"] for row in payload["passages"]], [STATEMENT])
            response = extract_first(payload)
            response["claims"].append(dict(claim_text="잘못된 참조", origin_refs=["fake"], kind="fact"))
            return response

        workflow = self.workflow(block("b", 2, STATEMENT, section="신청"),
                                 block("a", 1, STATEMENT, section="신청"),
                                 block("c", 1, "다른 절", section="상담"),
                                 block("d", 1, "그림", section="신청", search_only=True), respond=respond,
                                 context_config=ContextExpansionConfig(before_chars=0, after_chars=0))
        workflow.retriever.chunks = workflow.retriever.chunks[:2]
        task = ClaimReviewTask("req", [], [DOCUMENT], mode="document_claims",
                               claim_scope=ClaimScope(DOCUMENT, (1,), "신청"), focus_text="온라인")
        result = workflow.run(task)
        parent, = result.findings
        self.assertEqual(parent.atoms[0].evidence_note, "same_document_consistency")
        self.assertEqual(parent.verdict, Verdict.SUPPORTED)
        self.assertEqual([source.chunk_id for source in parent.sources], ["b"])
        self.assertEqual([source.chunk_id for source in parent.origin_sources], ["a"])
        self.assertEqual(result.model_calls, 2)

    def test_overlapping_offsets_removed_and_disjoint_same_block_kept_per_atom(self):
        second = "신청은 센터 웹사이트에서 접수한다."

        def respond(payload):
            return {"claims": [dict(claim_text=p["text"], origin_refs=[p["ref"]], kind="fact")
                               for p in payload["passages"]]}

        workflow = self.workflow(block("a:1", 1, STATEMENT + "\n" + second), respond=respond)
        result = workflow.run(document_task())
        _, draft, bundle, _ = self.verifier.calls[0]
        lookup = {item.chunk_id: item for item in bundle.evidence_items}
        self.assertEqual(len(lookup), 2)
        for parent, claim, expected in zip(result.findings, draft.claims, [second, STATEMENT]):
            item = lookup[claim.evidence_refs[0]]
            self.assertEqual(item.context_text, expected)
            source, = parent.atoms[0].support_sources
            self.assertEqual(source.chunk_id, "a:1")
            ref, = source.source_refs
            self.assertEqual(workflow.blocks["a:1"]["text"][ref["start_offset"]:ref["end_offset"]], expected)

    def test_document_budget_and_limit(self):
        def respond(payload):
            first = payload["passages"][0]
            return {"claims": [dict(claim_text=f"사업 {first['pdf_page']}-{index}을 운영한다.",
                                    origin_refs=[first["ref"]], kind="fact") for index in range(3)]}

        workflow = self.workflow(*(block(str(i), i, STATEMENT) for i in (3, 2, 1)), respond=respond)
        result = workflow.run(document_task())
        self.assertEqual([payload["passages"][0]["pdf_page"] for payload, _ in self.client.requests], [1, 2, 3])
        self.assertEqual(result.model_calls, 11)
        self.assertEqual(self.verifier.calls[0][3], {"max_model_calls": 8})
        self.assertEqual(len(result.findings), 8)
        self.assertEqual(result.unprocessed, [dict(claim_text="사업 3-2을 운영한다.", reason_code="claim_limit")])
        result = workflow.run(document_task(max_claims=2))
        self.assertEqual((len(result.findings), len(result.unprocessed)), (2, 7))

    def test_failed_batch_keeps_hybrid_fallback_without_repeating_embedding(self):
        chunks = [anchored_chunk(block("a", 1, STATEMENT))]
        embedder = FakeEmbedder()
        hybrid = HybridRetriever(BM25Retriever(chunks), DenseRetriever(chunks, embedder))
        with patch.object(embedder, "embed", side_effect=EmbeddingError("offline")) as embed:
            questions = [STATEMENT, "센터에서 신청을 받는다."]
            hybrid.prime_queries(questions)
            for question in questions:
                _, diagnostics = hybrid.search_with_diagnostics(question)
                self.assertTrue(diagnostics["dense_fallback"])
            embed.assert_called_once_with(questions)
        hybrid.clear_query_cache()
        _, diagnostics = hybrid.search_with_diagnostics(STATEMENT)
        self.assertFalse(diagnostics["dense_fallback"])

    def test_model_change_does_not_reuse_primed_query(self):
        embedder = FakeEmbedder()
        dense = DenseRetriever([anchored_chunk(block("a", 1, STATEMENT))], embedder)
        dense.prime_queries([COMPOUND])
        embedder.model = "fixture-v2"
        dense.search(COMPOUND)
        self.assertEqual(embedder.calls.count([COMPOUND]), 2)

    def test_batch_embedding_matches_single_queries_and_clears_after_run(self):
        batches = []

        def respond(request):
            if request.url.path != "/api/embed":
                return local_model_metadata(request.url.path)
            texts = json.loads(request.content)["input"]
            batches.append(texts)
            vectors = [[1, sum(map(ord, text)) % 11] for text in texts]
            return httpx.Response(200, json={"embeddings": vectors})

        blocks = [block("a", 1, STATEMENT), block("b", 2, "센터는 온라인 상담을 한다.")]
        chunks = [anchored_chunk(row) for row in blocks]
        client = OllamaEmbeddingClient(model="fixture", transport=httpx.MockTransport(respond))
        dense = DenseRetriever(chunks, client)
        hybrid = HybridRetriever(BM25Retriever(chunks), dense)
        questions = [f"센터의 {i}번 사업이 완료됐다." for i in range(8)]
        expected = [hybrid.search_with_diagnostics(q) for q in questions]
        batches.clear()
        hybrid.prime_queries(questions)
        self.assertEqual([hybrid.search_with_diagnostics(q) for q in questions], expected)
        self.assertEqual(batches, [questions])
        hybrid.clear_query_cache()
        batches.clear()
        workflow = ClaimVerificationWorkflow(hybrid, build_chunk_lookup(chunks),
            {row["block_id"]: row for row in blocks}, None, verifier=Verifier(), batch_size=4)
        result = workflow.run(ClaimReviewTask("req", questions, [DOCUMENT]))
        self.assertEqual(result.status, "success")
        self.assertEqual(batches, [questions])
        hybrid.search(questions[0])
        self.assertEqual(batches[-1], questions[:1])


if __name__ == "__main__":
    unittest.main()
