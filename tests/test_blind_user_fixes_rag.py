"""Offline regressions for document selection, PDF continuations and follow-up questions."""
import unittest
from dataclasses import replace

from rag.web.document_scope import ScopeDocument, extract_topic_terms, resolve_document_scope
from rag.web.query_router import claim_request, route_question, yes_no_question
from rag.workflows.summary_writer import (
    GroundedSummaryWriter, LOCAL_SUMMARY_BUDGET, OutputFormat, SummarySentence, WrittenSummary, relayout,
)
from test_t05_summary_workflow import KEY, Client, Verifier, block, summarize


class ContentScopeTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            ScopeDocument("one", "H1_mfds.pdf", content_title="의료기기 소프트웨어 허가·심사 가이드라인(민원인 안내서)"),
            ScopeDocument("four", "H4_kcti.pdf", content_title="2025년 4분기 외래관광객조사 보고서"),
            ScopeDocument("five", "H5_kdca.pdf", content_title="2025년 청소년건강행태조사 결과"),
        ]

    def test_extract_compounds_particles_and_normalized_words(self):
        terms = extract_topic_terms(["2025년도 청소년건강행태조사 결과", "건강을", "ＢＵＤＧＥＴ budget 보고서 자료"])
        self.assertTrue({"청소년건강행태조사", "청소년", "건강", "행태", "조사", "budget"} <= set(terms))
        self.assertFalse({"건강을", "2025", "년도", "결과", "보고서", "자료"} & set(terms))
        self.assertEqual(len(terms), len(set(terms)))
        self.assertEqual(extract_topic_terms(iter(["건강", "분야"]), limit=1), ("건강",))
        self.assertEqual(extract_topic_terms(["건강"], limit=0), ())

    def test_title_or_terms_narrow_selection(self):
        cases = [
            ("청소년 건강조사 문서가 무슨 내용인지 쉽게 알려줘", 2),
            ("외래관광객 4분기 조사에서 평균 체재기간이랑 1인 지출 경비가 얼마야?", 1),
            ("식약처 가이드라인에 따르면 모든 의료기기 소프트웨어는 무조건 C등급이 맞아?", 0),
            ("의료기기 소프트웨어 관련 내용", 0),
            ("야 청소년꺼 핵심만 요약좀", 2),
            ("관광객거 4분기 얼마쓰고감?", 1),
            ("의료기기쪽 등급 알려줘", 0),
            ("청소년파일에서 핵심만", 2),
            ("관광객 자료는 어때?", 1),
            ("청소년것도 정리해 줘", 2),
            ("의료기기편을 찾아줘", 0),
            ("관광객문서의 결과", 1),
            ("청소년보고서에는 뭐가 있어?", 2),
        ]
        terms = [replace(doc, content_title=None, topic_terms=extract_topic_terms([doc.content_title]))
                 for doc in self.docs]
        terms[0] = replace(terms[0], topic_terms=terms[0].topic_terms + ("식약처",))
        for docs in (self.docs, terms):
            for question, index in cases:
                with self.subTest(question=question, title=docs[index].content_title):
                    doc = docs[index]
                    scope = resolve_document_scope(question, docs)
                    self.assertEqual((scope.reason, scope.matched_by), ("narrowed", "content"))
                    self.assertEqual(scope.mentioned, [doc.key])
                    self.assertEqual(scope.executed, [doc.key])
                    self.assertEqual(scope.notice, f"질문 내용과 맞는 {doc.title} 문서만 대상으로 했습니다.")

    def test_generic_shared_or_competing_topics_do_not_narrow(self):
        for question in ("사업 목적이 뭐야?", "2025년 결과를 알려줘", "조사 결과 요약해줘",
                         "청소년 건강과 의료기기 소프트웨어 비교", "이거 요약좀", "그거 3줄로",
                         "청소년꺼랑 관광객거", "세 문서에서 청소년꺼 찾아줘"):
            scope = resolve_document_scope(question, self.docs)
            self.assertEqual(scope.reason, "no_mention")
            self.assertEqual(scope.executed, scope.requested)
        shared = [*self.docs, ScopeDocument("another", "extra.pdf", topic_terms=("청소년", "건강"))]
        self.assertEqual(resolve_document_scope("청소년 건강", shared).reason, "no_mention")

    def test_only_selected_content_and_explicit_name_precedence(self):
        scope = resolve_document_scope("청소년 건강", self.docs[:2], known=self.docs)
        self.assertEqual(scope.reason, "no_mention")
        for question in ("H5 문서 요약", "H5 문서의 의료기기 소프트웨어"):
            scope = resolve_document_scope(question, self.docs)
            self.assertEqual((scope.matched_by, scope.executed), ("name", ["five"]))
        scope = resolve_document_scope("H8 청소년 건강", self.docs)
        self.assertEqual(scope.reason, "unmatched")


class JoinedSummaryTests(unittest.TestCase):
    def write(self, pieces, generated=None, *, view="overview", verifier=None):
        blocks = {str(i): block(1, piece) for i, piece in enumerate(pieces)}
        summary = summarize(blocks, 1, view=view)
        self.client = Client() if generated else None
        if self.client:
            # The model cites only the last fragment. The writer must restore the full sentence.
            ref = summary.pages[0].passages[-1].ref
            self.client.map_result = [dict(claim_text=generated, evidence_refs=[ref])]
            self.client.reduce_result = [dict(text=generated, parent_claim_ids=["c1_0001"])] * 3
        writer = GroundedSummaryWriter(self.client, verifier=verifier or Verifier(), budget=LOCAL_SUMMARY_BUDGET)
        result = writer.write(summary, blocks, request_ref="r", cache_key=KEY)
        for passage in result.excerpts.values():
            source = passage.source_ref
            raw = blocks[source["block_id"]]["text"]
            self.assertEqual(passage.text, raw[source["start_offset"]:source["end_offset"]])
        return result

    def test_excerpt_and_map_keep_continuations_with_original_offsets(self):
        for pieces in (["  위험 ", " 음주율도 남 0.7%p 감소했다. "],
                       ["흡연율은 2024년과", "유사한 수준(남 37.6%, 여 10.7%)이었다."],
                       ["흡연율은 2024년과\n   유사한 수준(남 37.6%, 여 10.7%)이었다."]):
            with self.subTest(pieces=pieces):
                expected = " ".join(" ".join(pieces).split())
                for view in ("overview", "by_page"):
                    result = self.write(pieces, view=view)
                    self.assertEqual(result.text, expected)
                    self.assertEqual(len(result.cited_refs()), len(pieces))
                result = self.write(pieces, expected)
                row = self.client.maps[0][0]
                self.assertEqual(row.get("sentence", next(iter(row["passages"].values()))), expected)
                self.assertEqual(result.mode, "generated")
                self.assertEqual(result.cited_refs(), list(row["passages"]))

    def test_verified_subset_keeps_both_parts(self):
        class LastOnly(Verifier):
            def run(self, *args, **kwargs):
                report = super().run(*args, **kwargs)
                for check in report.data.checks:
                    check.evidence_refs = check.evidence_refs[-1:]
                return report

        result = self.write(["위험", "음주율도 남 0.7%p 감소했다."],
                            "남학생의 위험음주율은 0.7%p 하락했다.", verifier=LastOnly())
        self.assertEqual(result.mode, "generated")
        self.assertEqual(len(result.sentences[0].evidence_refs), 2)

    def test_only_the_trailing_and_leading_slices_are_quoted(self):
        first = "이전 항목이다.  2024년과"
        second = "  유사한 수준이다. 다음 항목이다."
        result = self.write([first, second])
        self.assertEqual(result.text, "2024년과 유사한 수준이다.")
        self.assertEqual(result.cited_refs(), [f"0:{first.index('2024')}:{len(first)}",
                                               f"1:2:{second.index('.') + 1}"])

    def test_missing_year_or_wrong_metric_overrides_supported_verdict(self):
        for pieces, generated, reason in (
            (["흡연율은 2024년과", "유사한 수준(남 37.6%, 여 10.7%)이었다."],
             "흡연율은 남 37.6%, 여 10.7%이다.", "year_mismatch"),
            (["위험", "음주율도 남 0.7%p 감소했다."], "음주율은 남 0.7%p 감소했다.", "metric_mismatch"),
            (["위험\n음주율도 남 0.7%p 감소했다."], "현재 음주율은 남 0.7%p 감소했다.", "metric_mismatch"),
            (["이용률은 17%, 해지율은 5%다."], "해지율은 17%, 이용률은 5%다.", "metric_mismatch"),
        ):
            with self.subTest(generated=generated):
                result = self.write(pieces, generated)
                self.assertEqual(result.mode, "extractive")
                self.assertIn("c2_0001", result.failed_checks)
                self.assertIn(reason, result.reasons)
                self.assertEqual(result.sentences[0].text, " ".join(" ".join(pieces).split()))
                self.assertEqual(len(result.cited_refs()), len(pieces))

    def test_year_comparison_and_spacing_paraphrase_survive(self):
        result = self.write(["위험 음주율도 2024년보다 남 0.7%p 감소했다."],
                            "2024년 대비 남학생의 위험음주율은 0.7%p 하락했다.")
        self.assertEqual(result.mode, "generated")
        self.assertFalse(result.failed_checks)

    def test_do_not_merge_complete_sentences_pages_or_markdown_rows(self):
        blocks = {"a": block(1, "앞 문장이다."), "b": block(1, "다음 문장이다."),
                  "c": block(2, "새 문단의 시작"), "d": block(3, "별도 쪽의 문장이다."),
                  "e": block(3, "| 항목 | 값 |\n| --- | --- |\n| 표본 | 20 |\n| 기타 | 10 |")}
        summary = summarize(blocks, 3)
        writer = GroundedSummaryWriter(None, verifier=None, budget=LOCAL_SUMMARY_BUDGET)
        written = writer.write(summary, blocks, request_ref="r", cache_key=KEY)
        self.assertEqual(written.text, "앞 문장이다.")
        self.assertEqual([p.text for p in written.excerpts.values()],
                         ["앞 문장이다.", "새 문단의 시작", "별도 쪽의 문장이다.", "| 항목 | 값 |\n| --- | --- |\n| 표본 | 20 |"])


class LayoutTests(unittest.TestCase):
    def test_cap_prefers_generated_then_different_sections_and_restores_order(self):
        sentences = [
            SummarySentence("발췌", "excerpt", ["a"], [], section="서론"),
            SummarySentence("첫째", "c2", ["b", "c"], [], "supported", section="목표"),
            SummarySentence("반복", "c2", ["d"], [], "supported", section="목표"),
            SummarySentence("둘째", "c2", ["c", "e"], [], "supported", section="방법"),
            SummarySentence("셋째", "c2", ["f"], [], "supported", section="결과"),
        ]
        original = WrittenSummary("doc", "v1", "mixed", sentences, {}, [], 0, 0, [], OutputFormat())
        for length in ("short", "normal", "detailed"):
            brief = relayout(original, OutputFormat("bullets", length, max_sentences=3))
            self.assertEqual(brief.text, "- 첫째\n- 둘째\n- 셋째")
            self.assertEqual(brief.mode, "generated")
            self.assertEqual(brief.cited_refs(), ["b", "c", "e", "f"])
            self.assertEqual(relayout(brief, OutputFormat()).sentences, sentences)
        four = relayout(original, OutputFormat(max_sentences=4))
        self.assertEqual(four.sentences, sentences[1:])

    def test_cap_bounds(self):
        for value in (0, -1, 11, 2.5, True, "3"):
            with self.assertRaises(ValueError):
                OutputFormat(max_sentences=value)
        for value in (1, 10, None):
            self.assertEqual(OutputFormat(max_sentences=value).max_sentences, value)


class ConfirmationTests(unittest.TestCase):
    def test_non_numeric_confirmations_are_qa(self):
        for question in ("식약처 가이드라인에 따르면 모든 의료기기 소프트웨어는 무조건 C등급이 맞아?",
                         "아닌데 식약처 의료기기 등급 얘기하는건데 다 C등급 맞지?",
                         "대상인 게 맞아?", "면제라는 게 사실이야?", "무조건 의무야?", "신고해야 하는 거 맞지?",
                         "문서 전체를 요약해야 하는 거 맞지?"):
            with self.subTest(question=question):
                self.assertTrue(yes_no_question(question))
                self.assertIsNone(claim_request(question))
                self.assertEqual(route_question(question), ("qa", question))

    def test_criteria_explicit_claims_and_open_questions(self):
        for question in ("평가 기준에 맞아?", "지원자가 5명 이상인지 확인해줘", "지원자가 5명이 맞아?",
                         "검증: 의무가 맞아?", "의무라는 주장을 검증해 줘", "지원 대상이 누구야?"):
            self.assertFalse(yes_no_question(question))
        self.assertEqual(route_question("평가 기준에 맞아?")[0], "criteria_review")
        self.assertEqual(route_question("검증: 의무가 맞아?")[0], "claim_verification")

    def test_quantitative_forms_still_supply_a_statement(self):
        for question in ("지원자가 50명이라는 게 사실이야?", "지원자가 50명인 게 맞아?"):
            self.assertFalse(yes_no_question(question))
            self.assertEqual(claim_request(question), "지원자가 50명이다.")
            self.assertEqual(route_question(question), ("claim_verification", "지원자가 50명이다."))

    def test_quantity_confirmations_strip_only_document_prefixes(self):
        cases = [
            ("관광 보고서에서 2025년 4분기 평균 체재기간이 12.5일이라는 게 사실이야?",
             "2025년 4분기 평균 체재기간이 12.5일이다."),
            ("2025년 4분기 평균 체재기간이 12.5일이라는 게 사실이야?",
             "2025년 4분기 평균 체재기간이 12.5일이다."),
            ("보고서에 따르면 1인 지출 경비가 US$1,821.9라는데 맞아?", "1인 지출 경비가 US$1,821.9이다."),
            ("H4 문서에서 체재기간이 6.3일인 게 맞나요?", "체재기간이 6.3일이다."),
            ("2025년 4분기에서 신청자가 30명이라는 말이 맞아?", "2025년 4분기에서 신청자가 30명이다."),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertFalse(yes_no_question(question))
                self.assertEqual(claim_request(question), expected)
                self.assertEqual(route_question(question), ("claim_verification", expected))

    def test_source_phrases_and_confirmation_endings(self):
        for prefix in ("자료에 의하면", "조사에는", "파일엔", "가이드라인상으로는", "A12 기준으로"):
            for ending in ("사실이야", "맞아", "맞지", "맞나요"):
                question = f"{prefix} 신청자가 30명이라는 게 {ending}?"
                with self.subTest(question=question):
                    self.assertEqual(claim_request(question), "신청자가 30명이다.")
