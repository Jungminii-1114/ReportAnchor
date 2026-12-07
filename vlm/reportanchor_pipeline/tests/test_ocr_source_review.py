import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from source_text_audit import audit_source_text
from rag_selection import select_records


class OCRSourceReview(unittest.TestCase):
    def flags(self, text, **kwargs):
        return audit_source_text(text, method='docling_native_or_easyocr', **kwargs)

    def test_incomplete_reference_year_is_flagged_without_guessing(self):
        flags = self.flags('(202년~2024년 기준)')
        self.assertEqual(flags[0]['code'], 'ocr_year_format_anomaly')
        self.assertEqual(flags[0]['observed'], '202년')
        self.assertNotIn('corrected', str(flags))

    def test_valid_years_duration_and_ancient_year_are_not_errors(self):
        for text in ['(2021년~2024년 기준)', '3년간 수행', '기원전 202년', '2024. 2. 29. 기준']:
            self.assertEqual(self.flags(text), [], text)

    def test_invalid_calendar_date_and_mixed_quantity(self):
        self.assertEqual(self.flags('2023. 2. 29. 기준')[0]['code'], 'ocr_invalid_calendar_date')
        self.assertEqual(self.flags('세계 최초 20OGbps 무선 시연')[0]['code'], 'ocr_mixed_letter_digit_quantity')
        self.assertEqual(self.flags('200Gbps TDX-10 기술'), [])

    def test_native_text_is_not_relabelled_as_ocr(self):
        self.assertEqual(audit_source_text('(202년 기준)', method='pymupdf', standalone=True), [])

    def test_valid_looking_unknown_word_still_needs_review_when_ocr_only(self):
        flags = self.flags('UAPAN', standalone=True)
        self.assertEqual([f['code'] for f in flags], ['ocr_only_text_requires_source_review'])

    def test_low_confidence_and_replacement_character(self):
        flags = self.flags('원문\ufffd', ocr={'records': [{'text_raw': '원문', 'confidence_raw': .3}]})
        self.assertEqual({f['code'] for f in flags}, {'ocr_replacement_character', 'ocr_low_confidence'})

    def test_selected_ocr_text_and_review_policy_survive_without_text_correction(self):
        record = {'block_id': 'd:p0011:docling_1', 'extraction_method': 'docling_native_or_easyocr',
                  'kind': 'text', 'text': '(202년~2024년 기준)', 'bbox': [10,10,100,20]}
        entry = {'pdf_page': 11, 'page_size': [200,200], 'status': 'selected'}
        result = select_records([record], entry)[0]
        self.assertTrue(result['review_required'])
        self.assertEqual(result['primary_text'], '(202년~2024년 기준)')
        self.assertEqual(result['answer_policy'], 'cite_with_uncertainty_do_not_resolve_conflicts')
        self.assertEqual({f['code'] for f in result['review_reasons']},
                         {'ocr_only_text_requires_source_review', 'ocr_year_format_anomaly'})


if __name__ == '__main__':
    unittest.main()
