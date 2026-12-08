import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('checked_extraction_audit', Path(__file__).resolve().parents[1] / 'extraction_audit.py')
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)


class DisagreementReview(unittest.TestCase):
    def audit(self, ocr, vlm, kind='diagram'):
        extraction = {'items': [{'text': vlm}]}
        original = copy.deepcopy(extraction)
        result = audit_module.audit_extraction(extraction, [{'text': ocr, 'source_ref': '#/texts/1'}], {'kind': kind})
        self.assertEqual(extraction, original)
        self.assertEqual(result['semantic_accuracy'], 'unverified')
        return result

    def test_three_syllable_spelling_difference_is_reviewed(self):
        result = self.audit('소프트웨어를 멋지게 만든 셈이다', '소프트웨어를 맞지게 만든 셈이다')
        self.assertEqual(result['status'], 'review_required')
        self.assertIn('ocr_vlm_spelling_disagreement_requires_review', [f['code'] for f in result['flags']])

    def test_table_label_difference_is_not_silently_ignored(self):
        self.assertEqual(self.audit('본원 및 지역연구본부', '본원 및 지역연구부', 'table')['status'], 'review_required')

    def test_identical_text_has_no_spelling_flag(self):
        self.assertEqual(self.audit('소프트웨어를 멋지게 만든 셈이다', '소프트웨어를 멋지게 만든 셈이다')['flags'], [])

    def test_whitespace_alone_is_not_a_spelling_difference(self):
        self.assertEqual(self.audit('지역 연구본부', '지역연구본부')['flags'], [])

    def test_ocr_may_be_wrong_and_is_not_used_as_a_correction(self):
        result = self.audit('맞지게', '멋지게')
        self.assertEqual(result['status'], 'review_required')
        self.assertIn('no automatic correction', str(result['flags']))

    def test_existing_model_uncertainty_is_still_reviewed(self):
        result = audit_module.audit_extraction({'items': [{'text': '동일한 내용'}], 'issues': ['판독이 어려워 확인 필요']}, [], {'kind': 'diagram'})
        self.assertEqual(result['status'], 'review_required')


if __name__ == '__main__':
    unittest.main()
