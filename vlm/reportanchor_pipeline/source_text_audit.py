"""Advisory OCR checks. Never repair text or certify an OCR result."""
import datetime
import re

VERSION = 'ocr-source-review-1'


def audit_source_text(text, *, method, ocr=None, standalone=False):
    flags = []
    text = str(text)
    is_ocr = method in {'docling_native_or_easyocr', 'easyocr', 'ocr'} or bool(ocr)
    if not is_ocr:
        return flags
    if standalone:
        flags.append({'code': 'ocr_only_text_requires_source_review',
                      'meaning': 'No native-text or VLM corroboration for this standalone source; not a proven error'})
    # A short year is suspicious only in an explicit reference-date/range field.
    # Do not label a duration such as 3년, or an ancient date, an OCR error.
    date_context = bool(re.search(r'기준|발행일|작성일|분석기간|[~〜–-]\s*\d{4}\s*년', text))
    if date_context:
        for m in re.finditer(r'(?<!\d)(\d{3}|\d{5,})\s*년', text):
            flags.append({'code': 'ocr_year_format_anomaly', 'observed': m.group(0),
                          'meaning': 'Unexpected year width in a reference date/range; check original'})
    date_patterns = [r'(?<!\d)(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일',
                     r'(?<!\d)(\d{4})\s*[./-]\s*(\d{1,2})\s*[./-]\s*(\d{1,2})(?!\d)']
    for pattern in date_patterns:
        for m in re.finditer(pattern, text):
            try:
                datetime.date(*map(int, m.groups()))
            except ValueError:
                flags.append({'code': 'ocr_invalid_calendar_date', 'observed': m.group(0),
                              'meaning': 'Invalid calendar date; the source document itself may contain a typo'})
    for m in re.finditer(r'(?<![A-Za-z0-9])\d+[OIl]\d*(?=\s*(?:[GMKT]?bps|km|cm|mm|MHz|GHz|%|건|개)(?![A-Za-z]))', text):
        flags.append({'code': 'ocr_mixed_letter_digit_quantity', 'observed': m.group(0),
                      'meaning': 'Possible letter/digit confusion in a quantity; do not auto-correct'})
    if '\ufffd' in text:
        flags.append({'code': 'ocr_replacement_character', 'meaning': 'Unrecognized character in extracted text'})
    for row in (ocr or {}).get('records', []):
        c = row.get('confidence_raw')
        if isinstance(c, (int, float)) and not isinstance(c, bool) and 0 <= c < .5:
            flags.append({'code': 'ocr_low_confidence', 'text_raw': row.get('text_raw'),
                          'confidence_raw': c, 'threshold': .5,
                          'meaning': 'OCR confidence is low; not a correctness probability'})
    return flags
