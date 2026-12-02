"""Flag source/OCR disagreements without treating either extraction as ground truth."""
import re
import unicodedata
from difflib import SequenceMatcher

VERSION = 'source-disagreement-audit-2'


def canonical(value):
    return re.sub(r'[^\w]', '', unicodedata.normalize('NFKC', str(value))).casefold()


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for child in value:
            yield from strings(child)
    elif isinstance(value, dict):
        for key, child in value.items():
            if key not in {'id', 'type', 'bbox', 'source_ref'}:
                yield from strings(child)


def audit_extraction(extraction, context, region):
    """Missing OCR anchors indicate disagreement, NOT verified missing source text.

    This intentionally does not fix the model output, infer missing words, or
    certify semantic accuracy. A model may have correctly repaired the OCR.
    """
    texts = list(strings(extraction.get('items', [])))
    output = canonical(' '.join(texts))
    flags = []
    notes = []
    output_tokens = re.findall(r'[A-Za-z][A-Za-z0-9+._-]{2,}|[가-힣]{3,}', ' '.join(texts))
    def similar_anchor(anchor):
        a = canonical(anchor)
        confused = str.maketrans({'o':'0','i':'1','l':'1'})
        return any(SequenceMatcher(None, a, canonical(t)).ratio() >= .65
                   or (any(c.isdigit() for c in a+canonical(t))
                       and a.translate(confused)==canonical(t).translate(confused)) for t in output_tokens)
    required_refs = {v['source_ref'] for v in region.get('context_candidates', [])}
    required_refs.update(v['source_ref'] for v in region.get('required_source_notes', []))
    # Table cells are audited by table_structure.py. Keep this text-level audit
    # specific to diagrams, timelines and recovered prose to avoid numeric noise.
    if region.get('kind') != 'table':
        for item in context:
            source = item.get('text', '')
            if not isinstance(source, str) or not source.strip():
                continue
            ref = item.get('source_ref')
            # Proper-name anchors and long Korean words flag e.g. a missing
            # parenthesized product name, including names not known in advance.
            anchors = re.findall(r'[A-Za-z][A-Za-z0-9+._-]{3,}|[가-힣]{4,}', source)
            missing = [v for v in anchors if canonical(v) not in output]
            unmatched = [v for v in missing if not similar_anchor(v)]
            variants = [v for v in missing if v not in unmatched]
            if variants:
                notes.append({'code': 'possible_ocr_spelling_variation', 'source_ref': ref,
                              'source_text_ocr': source, 'unmatched_anchors': variants,
                              'verification_status': 'unverified_not_automatically_accepted'})
            if unmatched:
                flags.append({'code': 'ocr_anchor_disagreement', 'source_ref': ref,
                              'source_text_ocr': source, 'unmatched_anchors': unmatched,
                              'meaning': 'possible omission, correction or OCR error; not an automatic verdict'})
            if ref in required_refs and canonical(source) not in output:
                record={'code': 'source_context_not_exactly_retained', 'source_ref': ref,
                        'source_text_ocr': source, 'meaning': 'OCR agreement is not ground truth'}
                (flags if unmatched or not anchors else notes).append(record)
    if not texts:
        flags.append({'code': 'empty_extraction_items'})
    for relation in extraction.get('relationships', []):
        kind = str(relation.get('type', relation.get('relation', '')))
        if any(word in kind for word in ('보고', '직속', 'reports_to', 'direct_report')):
            flags.append({'code': 'relationship_semantics_require_source_review',
                          'relationship': relation})
        if region.get('kind') == 'timeline_band' and kind not in {'visual_adjacent', 'chronological_next'}:
            flags.append({'code': 'timeline_relationship_basis_unspecified',
                          'relationship': relation})
    for issue in extraction.get('issues', []):
        masked_note = bool(region.get('separate_text_regions')) and '마스킹' in issue and '추출하지' in issue
        uncertain = re.search(r'확인\s*필요|판독.*어려|불명확|누락|모호|추측|읽을\s*수\s*없|불확실', issue)
        explanatory = re.search(r'OCR.*보정|조직도/관계도가 아니므로|별도 각주는 확인되지 않', issue)
        record={'code': 'model_note' if masked_note or (explanatory and not uncertain) else 'model_reported_issues',
                'issues': [issue]}
        (notes if record['code']=='model_note' else flags).append(record)
    return {'version': VERSION, 'status': 'review_required' if flags else 'notes_only_unverified' if notes else 'no_disagreement_flagged',
            'semantic_accuracy': 'unverified', 'flags': flags, 'notes': notes,
            'limitations': 'OCR agreement cannot prove correctness or completeness; source-image review required'}
