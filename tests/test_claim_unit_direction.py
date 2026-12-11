"""N-03 withholds a supported claim whose unit or change direction contradicts the source."""
import unittest

from rag.contracts import EvidenceItem
from rag.nodes._claim_guards import withhold_reason

TABLE = "구 분\n예산(백만원)\n2024년\n2025년\n증감\n사업비\n2,500\n2,700\n200\n기타 수입\n80\n53\n△27\n"
PROSE = "시설비 (2024년) 1,200백만원 → (2025년) 1,100백만원, △100백만원 감\n인건비는 2025년 300백만원 증가했다.\n"


def reason(claim, *texts):
    return withhold_reason(claim, [EvidenceItem(f"c{i}", "d", "v", i, text, [], False)
                                   for i, text in enumerate(texts, 1)])


class UnitTests(unittest.TestCase):
    def test_same_number_in_another_unit_is_withheld(self):
        self.assertEqual(reason("2025년 사업비는 2,700억원이다.", TABLE), "주장의 금액 단위가 원문과 다르다.")
        self.assertEqual(reason("2025년 시설비는 1,100천원이다.", PROSE), "주장의 금액 단위가 원문과 다르다.")

    def test_equal_or_converted_amounts_pass(self):
        for claim in ("2025년 사업비는 2,700백만원이다.", "2025년 사업비는 2,700 백만 원이다.", "2025년 사업비는 27억원이다."):
            self.assertIsNone(reason(claim, TABLE), claim)

    def test_number_matching_one_of_two_printed_units_passes(self):
        self.assertIsNone(reason("2025년 사업비는 2,700억원이다.", TABLE, "2025년 전체 사업비는 2,700억원이다."))

    def test_unknown_unit_compound_amount_and_other_units_pass(self):
        self.assertIsNone(reason("2025년 사업비는 2,700억원이다.", "2025년 사업비\n2,700\n"))
        self.assertIsNone(reason("2025년 사업비는 1억 2,700만원이다.", TABLE))
        self.assertIsNone(reason("2025년 참가비는 5천원이다.", "2025년 (단위: 백만원)\n5명 참가, 참가비 안내\n"))


class DirectionTests(unittest.TestCase):
    def test_opposite_direction_is_withheld(self):
        for claim, text in (("기타수입은 전년보다 27백만원 늘었다.", TABLE), ("시설비는 100백만원 증가했다.", PROSE),
                            ("인건비는 300백만원 줄었다.", PROSE)):
            self.assertEqual(reason(claim, text), "주장의 증감 방향이 원문과 다르다.", claim)

    def test_same_direction_passes(self):
        for claim, text in (("기타수입은 전년보다 27백만원 줄었다.", TABLE), ("시설비는 100백만원 감소했다.", PROSE),
                            ("인건비는 300백만원 늘었다.", PROSE)):
            self.assertIsNone(reason(claim, text), claim)

    def test_unsigned_other_row_and_negated_changes_pass(self):
        self.assertIsNone(reason("사업비는 200백만원 줄었다.", TABLE))  # 부호 없는 칸은 방향을 단정하지 않는다.
        self.assertIsNone(reason("사업비는 27백만원 늘었다.", TABLE))  # 다른 행의 △27
        self.assertIsNone(reason("기타수입은 27백만원 늘지 않았다.", TABLE))


if __name__ == "__main__":
    unittest.main()
