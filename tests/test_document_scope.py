"""문서 이름과 자동 식별자가 질문의 실행 범위를 바꾸는 조건."""
import unittest

from rag.web.document_scope import ScopeDocument, document_names, resolve_document_scope


class DocumentScopeTests(unittest.TestCase):
    def setUp(self):
        self.selected = [
            ScopeDocument("one", "H1_사업.pdf"),
            ScopeDocument("four", "H4-예산.pdf"),
            ScopeDocument("five", "H5 결산.pdf"),
        ]

    def test_topic_nouns_that_end_like_document_suffixes_stay_intact(self):
        docs = [ScopeDocument("bike", "a.pdf", content_title="자전거 이용 현황"),
                ScopeDocument("flight", "b.pdf", topic_terms=("항공편",))]
        self.assertEqual(resolve_document_scope("자전거는 어때?", docs).executed, ["bike"])
        self.assertEqual(resolve_document_scope("항공편 요약해 줘", docs).executed, ["flight"])

    def test_identifier_narrows_and_explains_scope(self):
        result = resolve_document_scope("H5 문서에 대해 알려줘", self.selected)
        self.assertEqual(result.requested, ["one", "four", "five"])
        self.assertEqual(result.mentioned, ["five"])
        self.assertEqual(result.executed, ["five"])
        self.assertEqual(result.reason, "narrowed")
        self.assertEqual(result.notice, "질문에 적힌 H5 문서만 대상으로 했습니다.")

    def test_particles_and_multiple_mentions_keep_selection_order(self):
        for question in ("H1과 H5 비교", "H5의 내용과 H1에서", "H5랑 H1 비교"):
            with self.subTest(question=question):
                result = resolve_document_scope(question, self.selected)
                self.assertEqual(result.executed, ["one", "five"])
        self.assertEqual(result.notice, "질문에 적힌 H5, H1 문서만 대상으로 했습니다.")
        all_docs = resolve_document_scope("H1, H4, H5", self.selected)
        self.assertEqual(all_docs.reason, "all_mentioned")
        self.assertIsNone(all_docs.notice)

    def test_identifier_boundaries_and_unknown_names(self):
        for identifier in ("H10", "H11", "AH1", "H7"):
            with self.subTest(identifier=identifier):
                result = resolve_document_scope(f"{identifier}의 내용", self.selected)
                self.assertEqual(result.mentioned, [])
                self.assertEqual(result.reason, "unmatched")
                self.assertEqual(result.unmatched_mentions, [identifier])
                self.assertEqual(result.executed, result.requested)
        self.assertEqual(resolve_document_scope("ABCH1 H1A", self.selected).reason, "no_mention")
        self.assertEqual(resolve_document_scope("H7", [ScopeDocument("a", "계획서")]).reason, "no_mention")

    def test_years_and_generic_prefixes_do_not_narrow(self):
        documents = [ScopeDocument(str(year), f"{year}_report.pdf") for year in (2024, 2025)]
        result = resolve_document_scope("2024년과 2025년 비교해줘", documents)
        self.assertEqual(result.reason, "no_mention")
        self.assertEqual(result.executed, result.requested)
        self.assertIsNone(result.notice)
        for title in ("2025_report", "2025_report.pdf"):
            self.assertEqual(resolve_document_scope(title, documents).executed, ["2025"])
        for prefix in ("report", "draft", "final", "copy", "보고서", "최종", "v1", "V2", "ver2",
                       "HQ1234", "ABCD1"):
            doc = ScopeDocument("file", f"{prefix}_자료.pdf")
            self.assertNotIn(prefix, document_names(doc))
        self.assertEqual(resolve_document_scope("v1과 Ver2", self.selected).reason, "no_mention")

    def test_original_filename_alias_and_unicode_spelling(self):
        doc = ScopeDocument("new", "새 제목.pdf", "HQ12.결산.PDF", ("Annual Report",))
        documents = self.selected + [doc]
        self.assertEqual(document_names(doc), [
            "새 제목.pdf", "새 제목", "HQ12.결산.PDF", "HQ12.결산", "Annual Report", "HQ12",
        ])
        for spelling in ("Ｈｑ１２", "HQ12.결산", "hq12.결산.pdf", "ANNUAL   report", "새  제목"):
            with self.subTest(spelling=spelling):
                result = resolve_document_scope(f"  {spelling}에서", documents)
                self.assertEqual(result.executed, ["new"])
                self.assertEqual(result.notice, f"질문에 적힌 {spelling} 문서만 대상으로 했습니다.")
        # 앞쪽 합자가 풀리고 뒤쪽 공백이 줄어들면 전체 길이는 같아도 이름 위치가 달라진다.
        result = resolve_document_scope("ﬁ 부록의 Ｈ５  문서", documents)
        self.assertEqual(result.notice, "질문에 적힌 Ｈ５ 문서만 대상으로 했습니다.")

    def test_longest_name_suppresses_shorter_overlapping_alias(self):
        docs = self.selected + [ScopeDocument("extra", "기타", aliases=("H5", "결산"))]
        result = resolve_document_scope("H5 결산.pdf에서", docs)
        self.assertEqual(result.executed, ["five"])
        self.assertEqual(result.ambiguous_mentions, [])

    def test_ambiguous_alias_takes_priority_over_unknown(self):
        docs = [ScopeDocument("a", "U3_보고서", aliases=("자료집",)),
                ScopeDocument("b", "D1_계획", aliases=("자료집",))]
        result = resolve_document_scope("자료집과 H7 비교", docs)
        self.assertEqual(result.reason, "ambiguous")
        self.assertEqual(result.ambiguous_mentions, ["자료집"])
        self.assertEqual(result.unmatched_mentions, ["H7"])
        self.assertEqual(result.executed, result.requested)
        self.assertIsNone(result.notice)

    def test_known_but_unselected_document_prevents_narrowing(self):
        result = resolve_document_scope("H1과 지난 결산 비교", self.selected,
                                        known=[ScopeDocument("old", "지난 결산.pdf")])
        self.assertEqual(result.reason, "unmatched")
        self.assertEqual(result.unmatched_mentions, ["지난 결산"])
        self.assertEqual(result.executed, result.requested)
        self.assertIsNone(result.notice)
