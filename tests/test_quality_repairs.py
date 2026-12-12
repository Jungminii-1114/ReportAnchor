from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from rag.contracts import ComparisonTask, DocumentRef, Verdict
from rag.ingest.table_figure.common import Word, norm_number
from rag.ingest.table_figure.path_a import _separate_amounts, _repair_total_headers, _rejoin_notes
from rag.nodes._numeric_criteria import _actual_values
from rag.nodes.define_comparison import DefineComparisonNode, _different_measures
from rag.workflows.claim_verification import _schedule_evidence
from rag.workflows.document_summary import SummaryPassage, _focus_terms, _focused


def cell(row, col):
    return dict(row=row, col=col, row_span=1, col_span=1, column_header=row == 0)


def word(text, x, y=10):
    return Word(f"{x}-{y}", 1, text, (x-10, y, x, y+10), (0, 0))


class QualityTest(unittest.TestCase):
    def test_only_geometry_can_split_amounts(self):
        for offset in (0, 15):
            cells = [cell(r, c) for r in range(3) for c in (1, 2)] + [cell(3, 1)]
            words = {2: [word("11", 20)], 3: [word("12", 60)], 4: [word("20", 20, 25)],
                     5: [word("21", 60, 25)], 6: [word("2,638", 20, 40), word("31", 60+offset, 40)]}
            before = sorted(w.word_id for ws in words.values() for w in ws)
            moved, ambiguous = _separate_amounts(cells, words)
            self.assertEqual(ambiguous, bool(offset))
            self.assertEqual(len(moved), 0 if offset else 1)
            self.assertEqual(before, sorted(w.word_id for ws in words.values() for w in ws))
            if not offset:
                self.assertEqual(words[7][0].text, "31")
        self.assertIsNone(norm_number("2,638 31"))

    def test_label_merged_with_an_amount_requires_two_numeric_anchors(self):
        cells = [cell(0, 1), cell(1, 1), cell(2, 1), dict(cell(3, 0), col_span=2)]
        words = {0: [word("금액", 55)], 1: [word("40", 60)], 2: [word("42", 59)],
                 3: [word("총액", 25), word("51", 60)]}
        moved, ambiguous = _separate_amounts(cells, words)
        self.assertTrue(moved)
        self.assertFalse(ambiguous)
        self.assertEqual([words[3][0].text, words[4][0].text], ["총액", "51"])

    def test_split_total_needs_amounts(self):
        cells = [cell(1, c) for c in range(4)]
        words = {i: [word(t, 20*i)] for i, t in enumerate(["합", "계", "5", "설명"])}
        self.assertEqual(_repair_total_headers(cells, words), [])
        words[3] = [word("9", 60)]
        self.assertEqual(_repair_total_headers(cells, words), [1])
        self.assertEqual(cells[0]["col_span"], 2)
        self.assertEqual([w.text for w in words[0]], ["합", "계"])

    def test_notes_require_one_bullet_and_no_independent_number(self):
        cells = [cell(0, 0), cell(0, 1), cell(1, 0), cell(1, 1), cell(1, 2)]
        words = {i: [word(t, 20*i)] for i, t in enumerate(["값", "비고", "10", "∙사유", "20"])}
        self.assertFalse(_rejoin_notes(cells, words))
        words[4] = [word("설명", 80)]
        self.assertTrue(_rejoin_notes(cells, words))
        self.assertEqual(len(words[3]), 2)

    def test_mismatch_before_model(self):
        client = Mock()
        q = "2024년 인건비 예산과 2025년 경상운영비 예산의 차이를 계산해 줘"
        task = ComparisonTask("ref", q, [DocumentRef("d", "v")])
        result = DefineComparisonNode(client).run(task)
        self.assertEqual(result.outcome, "unsupported_comparison")
        client.chat.assert_not_called()
        self.assertFalse(_different_measures(q.replace("경상운영비", "인건비")))
        self.assertFalse(_different_measures("2024년과 2025년 경상운영비 비교"))

    def test_exact_metric_with_spaced_unit_and_conflicts(self):
        def values(text):
            return _actual_values(None, "지원 금액", "억원", [SimpleNamespace(
                context_text=text, search_only=False)])[0]
        self.assertIn(Fraction(120000000), values("지원금액은 1.2억 원이다."))
        self.assertFalse(values("누적지원금액은 1.2억 원이다."))
        self.assertEqual(len(values("지원 금액 1억 원, 지원금액 2억원")), 2)

    def test_month_is_not_a_join_key(self):
        q = "민주화운동기념관 개관 일정은 4월이다."
        item = SimpleNamespace(search_only=False, review_required=False,
                               context_text="신규 청년마을 선정 4월\n민주화운동기념관 개관 6월")
        self.assertFalse(_schedule_evidence(q, [item], Verdict.SUPPORTED))
        self.assertEqual(_schedule_evidence(q, [item], Verdict.CONTRADICTED)[0][0], "민주화운동기념관 개관 6월")
        item.context_text += "\n민주화운동기념관 개관 4월"
        self.assertFalse(_schedule_evidence(q, [item], Verdict.CONTRADICTED))
        self.assertIsNone(_schedule_evidence(q, [item], Verdict.INSUFFICIENT))

    def test_single_serialized_row(self):
        q = "지역 축제 개막은 7월이다."
        item = SimpleNamespace(search_only=False, review_required=False, context_text="지역 축제 개막\n7월")
        self.assertTrue(_schedule_evidence(q, [item], Verdict.SUPPORTED))
        item.context_text += "\n축제 폐막 8월"
        self.assertFalse(_schedule_evidence(q, [item], Verdict.SUPPORTED))

    def test_focus_uses_only_extracted_text(self):
        p = SummaryPassage("id", 2, "연구 성과와 특허 실적을 공개한다.", "text", {})
        self.assertIs(_focused([p], _focus_terms("보고서를 특허 중심으로 요약해줘")), p)
        self.assertIsNone(_focused([p], ["시설비"]))
