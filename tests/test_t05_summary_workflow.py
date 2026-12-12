import json
import unittest
from dataclasses import replace
from unittest.mock import Mock

from rag.contracts import (
    ClaimVerification, DocumentRef, NodeResult, StepDiagnostic, TABLE_FIGURE_LAYER, VerificationReport, Verdict,
)
from rag.workflows.document_summary import SummaryDocument, summarize_document
from rag.workflows.summary_writer import (
    GroundedSummaryWriter, LOCAL_SUMMARY_BUDGET, OutputFormat, SummaryCache, SummaryCacheKey,
    _input_size, _tokens, distribute_sentences, relayout,
)


KEY = SummaryCacheKey("doc", "v1", "hash", "rev", "structure", "model")


def block(page, text, **metadata):
    return dict(doc_id="doc", version_sha256="v1", pdf_page=page, text=text,
                source_locator=dict(pdf_page=page, type="pdf_page_bbox", bbox=[0, 0, 5, 5]), **metadata)


def summarize(blocks, count, **options):
    for key, value in blocks.items():
        value["block_id"] = key
    document = SummaryDocument(DocumentRef("doc", "v1"), "문서", count)
    return summarize_document(document, blocks, **options)


class Client:
    def __init__(self):
        self.maps = []
        self.reductions = []
        self.costs = []
        self.map_result = None
        self.reduce_result = None

    def chat(self, *, messages, response_format):
        # 스키마는 시스템 지시에 이미 들어 있으므로 실제 프롬프트 크기는 보낸 메시지만 센다.
        self.costs.append(_tokens(json.dumps(messages, ensure_ascii=False, separators=(",", ":"))))
        data = json.loads(messages[-1]["content"])
        if "claims" in response_format["properties"]:
            self.maps.append(data)
            refs = response_format["properties"]["claims"]["items"]["properties"]["evidence_refs"]["items"]["enum"]
            claims = [{"claim_text": "자료를 공개한다.", "evidence_refs": [ref]} for ref in refs[:3]]
            return json.dumps({"claims": self.map_result or claims}, ensure_ascii=False)
        self.reductions.append(data)
        claims = data["claims"]
        sentences = [{"text": text, "parent_claim_ids": [claims[index % len(claims)]["claim_id"]]}
                     for index, text in enumerate(["자료를 공개한다.", "성과를 발표한다.", "조사를 진행한다."])]
        return json.dumps({"sentences": self.reduce_result or sentences}, ensure_ascii=False)


class Verifier:
    def __init__(self):
        self.calls = []
        self.rejected = set()

    def run(self, request_ref, draft, evidence_bundle, *, deadline, max_model_calls,
            allow_whole_document=False, clock=None):
        self.calls.append((draft, evidence_bundle, max_model_calls, allow_whole_document, deadline))
        checks = []
        for i, claim in enumerate(draft.claims):
            reason = None
            verdict = Verdict.SUPPORTED
            if i >= max_model_calls:
                verdict = Verdict.INSUFFICIENT
                reason = "budget_exhausted"
            elif claim.claim_id in self.rejected:
                verdict = Verdict.CONTRADICTED
            checks.append(ClaimVerification(claim.claim_id, verdict, "판정", claim.evidence_refs, reason_code=reason))
        count = min(max_model_calls, len(checks))
        return NodeResult("success", VerificationReport(request_ref, checks),
                          {"model_calls": StepDiagnostic("success", count=count)}, None)


class StructureTests(unittest.TestCase):
    def test_outline_uses_next_level_and_discards_invalid_pages(self):
        blocks = {str(page): block(page, "원문을 공개한다.") for page in range(1, 6)}
        outline = [(1, "문서", 1), (2, "범위 밖", 0), (2, "시작", 1), (2, "다음", 4),
                   (2, "역순", 2), (2, "범위 밖", 6)]
        result = summarize(blocks, 5, outline=outline)
        self.assertEqual(result.structure_source, "outline")
        self.assertEqual([p.section for p in result.pages], ["시작"] * 3 + ["다음"] * 2)
        self.assertEqual([(s["first_page"], s["last_page"]) for s in result.sections], [(1, 3), (4, 5)])

    def test_toc_folding_preserves_late_matches_but_supplies_no_model_evidence(self):
        toc = "\n".join(f"주제 {i}······ {i}" for i in range(1, 26))
        blocks = {"toc": block(1, toc), "head": block(2, "주제 24"), "body": block(2, "본문을 공개한다.")}
        result = summarize(blocks, 2)
        self.assertEqual(result.structure_source, "toc")
        self.assertTrue(result.toc_folded)
        self.assertEqual(result.toc_count, 25)
        self.assertEqual(len(result.sections[0]["passage_refs"]), 8)
        self.assertEqual(result.pages[1].section, "주제 24")
        client = Client()
        writer = GroundedSummaryWriter(client, verifier=Verifier(), budget=LOCAL_SUMMARY_BUDGET)
        written = writer.write(result, blocks, request_ref="r", cache_key=KEY)
        self.assertFalse(any(p.kind == "toc" for p in written.excerpts.values()))
        self.assertEqual(client.reductions[0]["unconfirmed_pages"], [1])

    def test_numbered_heading_and_page_range(self):
        for prefix in ("1.", "1)", "(1)", "제1장", "제1절", "Ⅰ.", "I.", "가.", "붙임 1"):
            with self.subTest(prefix=prefix):
                title = f"{prefix} 관찰 결과"
                result = summarize({"h": block(1, title), "b": block(1, "기록을 남긴다.")}, 1)
                self.assertEqual((result.structure_source, result.pages[0].section), ("layout", title))
        result = summarize({"a": block(1, "기록을 남긴다."), "b": block(7, "자료를 공개한다.")}, 7)
        self.assertEqual(result.structure_source, "page_range")
        self.assertEqual([s["title"] for s in result.sections], ["1-5쪽", "6-7쪽"])

    def test_actual_pending_spans_and_page_reasons(self):
        blocks = {"pending": block(1, "대기 내용이다."), "valid": block(1, "원문이다. 다음 문장이다."),
                  "ocr": block(2, "이미지 판독이다.", extraction_method="ocr", review_required=True),
                  "held": block(3, "검토 중이다."), "failed": block(5, None)}
        result = summarize(blocks, 5, view="by_page", pending_block_ids={"pending", "held"})
        self.assertEqual(result.examined_pages, [1, 2])
        self.assertEqual(result.pending_pages, [1, 3])
        self.assertEqual(result.unavailable_pages, [4])
        self.assertEqual(result.unprocessed_pages, [5])
        self.assertEqual(result.status, "partial")
        self.assertEqual([len(p.passages) for p in result.pages], [1, 1, 0, 0, 0])
        self.assertEqual([p.pending_spans for p in result.pages], [1, 0, 1, 0, 0])
        self.assertEqual([p.status for p in result.pages[2:]], ["pending_review", "no_extracted_text", "unprocessed"])
        self.assertEqual(result.pages[0].passages[0].text, "원문이다.")
        verifier = Verifier()
        writer = GroundedSummaryWriter(Client(), verifier=verifier, budget=LOCAL_SUMMARY_BUDGET)
        writer.write(result, blocks, request_ref="r", cache_key=KEY)
        self.assertFalse(verifier.calls[0][3])
        self.assertTrue(verifier.calls[0][1].evidence_items[1].review_required)

    def test_table_row_includes_labels_and_preserves_offsets(self):
        meta = dict(layer=TABLE_FIGURE_LAYER, extraction_method="table_figure:image_model")
        blocks = {"t": block(1, "| 연도 | 값 |\n| --- | --- |\n| 2025 | 4 |\n| 2026 | 5 |", kind="table", **meta),
                  "t_title": block(1, "대상 인원", kind="table_title", **meta),
                  "t_unit": block(1, "단위 명", kind="table_unit", **meta)}
        result = summarize(blocks, 1, view="by_page")
        passage, = result.pages[0].passages
        self.assertTrue(passage.text.endswith("| 2025 | 4 |"))
        self.assertEqual(len(result.pages[0].table_labels), 2)
        writer = GroundedSummaryWriter(None, verifier=None, budget=LOCAL_SUMMARY_BUDGET)
        written = writer.write(result, blocks, request_ref="r", cache_key=KEY)
        self.assertEqual(written.sentences[0].text, "대상 인원\n단위 명\n" + passage.text)

    def test_no_mid_sentence_cut(self):
        first = "기록을 남긴다. 공개한다!"
        blocks = {"a": block(1, "  " + first + " " + "긴 문장 " * 90),
                  "b": block(2, "끊기지 않는\n문장 " * 60)}
        result = summarize(blocks, 2)
        passage, = result.pages[0].passages
        self.assertEqual((passage.text, passage.ref), (first, f"a:2:{2 + len(first)}"))
        self.assertEqual(result.pages[1].passages, [])


class WriterTests(unittest.TestCase):
    def setUp(self):
        self.client = Client()
        self.verifier = Verifier()
        self.blocks = {"a": block(1, "자료를 공개한다."), "b": block(2, "성과를 발표한다."),
                       "c": block(3, "조사를 진행한다.")}
        self.summary = summarize(self.blocks, 3)

    def write(self, *, budget=LOCAL_SUMMARY_BUDGET, fmt=OutputFormat(), deadline=None, **options):
        writer = GroundedSummaryWriter(self.client, verifier=self.verifier, budget=budget, **options)
        return writer.write(self.summary, self.blocks, request_ref="r", cache_key=KEY, output_format=fmt,
                            deadline=deadline)

    def test_all_pages_fit_local_budget_and_yield_between_calls(self):
        self.blocks = {f"b{i}": block(i, "자료를" * 42 + f" {i}번째로 공개한다.")
                       for i in range(1, 121)}
        self.summary = summarize(self.blocks, 120)
        callback = Mock()
        written = self.write(yield_lock=callback)
        pages = [row["page"] for batch in self.client.maps for row in batch]
        self.assertEqual(sorted(pages + written.omitted_pages), list(range(1, 121)))
        self.assertFalse(written.omitted_pages)
        self.assertGreater(len(self.client.maps), 1)
        self.assertLessEqual(len(self.client.maps), 6)
        self.assertEqual(callback.call_count, len(self.client.maps) - 1)
        self.assertEqual(written.model_calls, len(self.client.maps) + 1)
        self.assertTrue(all(cost <= 4096 for cost in self.client.costs))

    def test_parent_subset_and_invalid_claims(self):
        refs = [page.passages[0].ref for page in self.summary.pages]
        self.client.map_result = [{"claim_text": "공개한다.", "evidence_refs": refs[:2]},
                                  {"claim_text": "999회 공개한다.", "evidence_refs": refs[:1]},
                                  {"claim_text": "잘못된 근거다.", "evidence_refs": ["unknown"]}]
        self.client.reduce_result = [{"text": "성과를 발표한다.", "parent_claim_ids": ["c1_0001"]},
                                     {"text": "허위 문장이다.", "parent_claim_ids": ["c1_0002"]},
                                     {"text": "외부 인용이다.", "parent_claim_ids": ["c1_0001"],
                                      "evidence_refs": refs[2:]}]
        written = self.write()
        sentence, = written.sentences
        self.assertEqual(sentence.evidence_refs, refs[1:2])
        self.assertEqual(sentence.parent_claim_ids, ["c1_0001"])
        self.assertEqual(len(self.client.reductions[0]["claims"]), 1)

    def test_small_page_share_uses_shorter_complete_source_span(self):
        first = "자료를" * 95 + " 공개한다."
        self.blocks = {str(i): block(i, first + " 기록을 남긴다.") for i in range(1, 21)}
        self.summary = summarize(self.blocks, 20)
        written = self.write(budget=replace(LOCAL_SUMMARY_BUDGET, map_calls=1))
        self.assertEqual(written.omitted_pages, [])
        self.assertEqual(len(self.client.maps[0]), 20)
        for passage in written.excerpts.values():
            self.assertEqual(passage.text, "기록을 남긴다.")
            self.assertEqual(passage.source_ref["start_offset"], len(first) + 1)
            self.assertEqual(passage.source_ref["end_offset"], len(first) + 1 + len(passage.text))

    def test_missing_budget_and_changed_source_do_not_generate_whole_document(self):
        limited = self.write(budget=replace(LOCAL_SUMMARY_BUDGET, input_tokens=10))
        self.assertEqual(limited.omitted_pages, [1, 2, 3])
        self.assertEqual(limited.mode, "extractive")
        self.blocks["a"]["version_sha256"] = "different"
        stale = self.write()
        self.assertEqual(stale.omitted_pages, [1])
        self.assertFalse(self.client.maps)
        self.assertEqual(stale.sentences[0].text, self.blocks["b"]["text"])

    def test_reduce_failure_keeps_map_but_never_publishes_an_invalid_parent(self):
        cache = SummaryCache()
        self.client.reduce_result = [{"text": "근거가 없다.", "parent_claim_ids": ["unknown"]}] * 3
        invalid = self.write(cache=cache)
        self.assertEqual(invalid.mode, "extractive")
        self.assertFalse(self.verifier.calls)
        self.client.reduce_result = None
        recovered = self.write(cache=cache)
        self.assertEqual(recovered.mode, "generated")
        self.assertEqual(recovered.model_calls, 1)
        self.assertEqual(len(self.client.maps), 1)

    def test_c2_first_and_per_sentence_replacement(self):
        written = self.write(budget=replace(LOCAL_SUMMARY_BUDGET, verify_calls=2), fmt=OutputFormat(length="detailed"))
        self.assertEqual(written.verify_calls, 2)
        self.assertEqual(written.mode, "mixed")
        self.assertEqual([s.origin for s in written.sentences], ["c2", "c2"] + ["excerpt"] * 4)
        self.assertEqual(written.sentences[2].text, self.blocks["c"]["text"])
        self.assertIsNone(written.sentences[2].verdict)
        self.assertEqual(written.sentences[2].reason_code, "budget_exhausted")
        draft, bundle, limit, whole, _ = self.verifier.calls[0]
        self.assertEqual((limit, whole), (2, True))
        self.assertTrue(all(c.claim_id.startswith("c2_") for c in draft.claims))
        self.assertEqual(bundle.evidence_items[0].context_text, self.blocks["a"]["text"])

    def test_remaining_verification_budget_and_rejection(self):
        self.verifier.rejected.add("c2_0002")
        written = self.write(fmt=OutputFormat(length="detailed"))
        self.assertEqual([call[2] for call in self.verifier.calls], [4, 1])
        self.assertEqual([s.origin for s in written.sentences], ["c2", "excerpt", "c2", "c1", "excerpt", "excerpt"])
        self.assertEqual(written.sentences[1].reason_code, "contradicted")

    def test_failures_only_return_excerpts(self):
        for failure in ("no_client", "generation_failed", "invalid_response", "verification_failed"):
            with self.subTest(failure=failure):
                self.client = Client()
                if failure == "no_client":
                    self.client = None
                elif failure == "generation_failed":
                    self.client.chat = Mock(side_effect=RuntimeError())
                elif failure == "invalid_response":
                    self.client.chat = Mock(return_value="invalid")
                else:
                    self.verifier.run = Mock(side_effect=RuntimeError())
                written = self.write()
                self.assertEqual(written.mode, "extractive")
                self.assertIn(failure, written.reasons)
                self.assertEqual(written.sentences[0].text, self.blocks["a"]["text"])
                self.assertIsNone(written.sentences[0].verdict)

    def test_distribute_sentences_in_document_order(self):
        for total, available, expected in (
            (3, [5, 5, 5], [1, 1, 1]),
            (3, [5, 0, 5], [2, 0, 1]),
            (3, [1, 5], [1, 2]),
            (5, [2, 2], [2, 2]),
            (2, [3, 3, 3], [1, 1, 0]),
            (0, [1, 2], [0, 0]),
            (3, [], []),
        ):
            with self.subTest(total=total, available=available):
                self.assertEqual(distribute_sentences(total, available), expected)

    def test_relayout_uses_each_documents_share_of_the_limit(self):
        written = self.write(fmt=OutputFormat(max_sentences=3))
        self.assertEqual(len(written.sentences), 3)
        shares = distribute_sentences(3, [len(written.sentences), 0, len(written.sentences)])
        summaries = [relayout(written, OutputFormat(max_sentences=count)) for count in shares if count]
        self.assertEqual([len(summary.sentences) for summary in summaries], [2, 1])

    def test_cached_stages_and_relayout_are_reversible(self):
        cache = SummaryCache()
        self.write(cache=cache, budget=replace(LOCAL_SUMMARY_BUDGET, verify_calls=1))
        result = self.write(cache=cache)
        self.assertEqual(result.model_calls, 0)
        self.assertEqual(result.verify_calls, 2)
        self.assertEqual(len(self.client.maps), 1)
        partial = cache.get(KEY)
        partial.checks.clear()
        cache.put(KEY, partial)
        result = self.write(cache=cache, fmt=OutputFormat("table", "short"))
        self.assertEqual((result.model_calls, result.verify_calls), (0, 0))
        self.assertEqual(len(result.sentences), 2)
        self.assertIn("| 요약 |", result.text)
        bullets = relayout(result, OutputFormat("bullets"))
        self.assertEqual(len(bullets.sentences), 3)
        self.assertTrue(bullets.text.startswith("- "))
        self.assertIn("## 문서 요약", relayout(bullets, OutputFormat("outline")).text)
        self.assertEqual(len(self.client.reductions), 1)
        self.assertEqual(len(self.verifier.calls), 2)

    def test_deadline_before_and_after_map(self):
        expired = self.write(clock=lambda: 10, deadline=10)
        self.assertEqual(expired.model_calls, 0)
        self.assertIn("deadline_exceeded", expired.reasons)
        partial = self.write(clock=lambda: 10 if self.client.maps else 1, deadline=10)
        self.assertEqual((partial.model_calls, partial.verify_calls), (1, 0))
        self.assertFalse(self.client.reductions)
        self.assertEqual(partial.mode, "extractive")

    def test_deadline_after_reduce_keeps_each_sentence_evidence(self):
        result = self.write(clock=lambda: 10 if self.client.reductions else 1, deadline=10)
        self.assertEqual((result.model_calls, result.verify_calls), (2, 0))
        self.assertEqual([s.text for s in result.sentences], [b["text"] for b in self.blocks.values()])
        self.assertTrue(all(s.reason_code == "deadline_exceeded" for s in result.sentences))
        self.assertFalse(self.verifier.calls)
