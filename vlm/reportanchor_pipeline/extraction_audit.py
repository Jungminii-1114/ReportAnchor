"""Flag source/OCR disagreements without treating either extraction as ground truth."""
import re
import unicodedata
from difflib import SequenceMatcher

VERSION = 'source-disagreement-audit-6-unsplit-source-cells'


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


def _cell_text(value):
    # Keep numbers, decimal separators and signs. Normalize spacing and dash
    # glyph variants only; neither extraction is a reference answer.
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', value)).translate(
        str.maketrans({'−':'-', '–':'-', '—':'-', '‐':'-', '‑':'-'}))


def split_cell_disagreements(extraction, context):
    """Check original source cell identity, never find a value elsewhere in table.

    Only canonical split cells have the identity needed for this check. Original
    context / model strings and coordinates are kept verbatim in review flags.
    No text is corrected, reordered or marked as verified.
    """
    by_ref = {}
    for source in context:
        by_ref.setdefault(source.get('source_ref'), []).append(source)
    flags = []
    for cell in extraction.get('items', []):
        if not isinstance(cell, dict) or cell.get('type')!='table_cell' or not cell.get('part_id'):
            continue
        index = cell.get('source_cell_index')
        if type(index) is not int or not isinstance(cell.get('source_ref'),str):
            continue
        ref = cell['source_ref']+'/cells/'+str(index)
        sources = [x for x in by_ref.get(ref,[]) if x.get('row_range')==cell.get('rows')
                   and x.get('column_range')==cell.get('columns')]
        identity = dict(part_id=cell['part_id'], source_ref=ref, source_cell_index=index,
                        row_range=cell.get('rows'), column_range=cell.get('columns'))
        if len(sources)!=1 or not isinstance(sources[0].get('text'),str):
            flags.append(dict(code='split_cell_source_mapping_unavailable_requires_review',**identity))
            continue
        source = sources[0]
        value = cell.get('text')
        if value is not None and not isinstance(value,str):
            continue  # Schema validation owns invalid value types.
        a,b = _cell_text(source['text']),_cell_text(value or '')
        if a==b: continue
        code = ('split_cell_nonempty_source_returned_blank_requires_review' if a and not b
                else 'split_cell_content_disagreement_requires_review')
        flags.append(dict(code=code, **identity, source_text_unverified=source['text'],
                          vlm_text=value, source_bbox_pdf_pt=source.get('bbox_pdf_pt'),
                          vlm_bbox_pdf_pt=cell.get('bbox_pdf_pt'),
                          meaning='Either extraction may be wrong; review original cell image. No automatic correction.'))
    return flags


def _table_values(obj, scalar=False):
    """Read content fields only. IDs, issues and metadata are not evidence text."""
    if isinstance(obj,str):
        if scalar: yield obj
    elif isinstance(obj,list):
        for x in obj: yield from _table_values(x,scalar)
    elif isinstance(obj,dict):
        for key,value in obj.items():
            if key in {'text','value','label','title','header_texts','body_texts','cells'}:
                yield from _table_values(value,True)
            elif isinstance(value,(dict,list)) and key not in {
                    'issues','relationships','bbox','bbox_pdf_pt','evidence','split_row_context'}:
                yield from _table_values(value,False)


def _table_content(value):
    # Layout bullets / punctuation are ignored; letters, digits and signs remain.
    return re.sub(r'[^\w△▲+%.,-]','',_cell_text(value)).casefold()


def unsplit_table_disagreements(extraction,context,region):
    if region.get('kind')!='table': return []
    if any(isinstance(x,dict) and x.get('part_id') for x in extraction.get('items',[])):
        return []  # Canonical split cells use their stricter identity check.
    refs=set(region.get('source_refs',[]))
    if not refs: return []
    output=_table_content(' '.join(_table_values(extraction.get('items',[]))))
    flags=[]
    for source in context:
        ref=source.get('source_ref','')
        if '/cells/' not in ref or ref.rsplit('/cells/',1)[0] not in refs: continue
        text=source.get('text')
        if not isinstance(text,str) or not _table_content(text): continue
        if _table_content(text) in output: continue
        flags.append(dict(code='table_source_cell_text_not_retained_requires_review',
                          source_ref=ref,row_range=source.get('row_range'),
                          column_range=source.get('column_range'),
                          source_bbox_pdf_pt=source.get('bbox_pdf_pt'),
                          source_text_unverified=text,
                          meaning='Source cell text may be changed, missing or rearranged; source extraction may also be wrong. No automatic correction or cell remapping.'))
    return flags


def audit_extraction(extraction, context, region):
    """Missing OCR anchors indicate disagreement, NOT verified missing source text.

    This intentionally does not fix the model output, infer missing words, or
    certify semantic accuracy. A model may have correctly repaired the OCR.
    """
    texts = list(strings(extraction.get('items', [])))
    output = canonical(' '.join(texts))
    flags = split_cell_disagreements(extraction, context)
    flags.extend(unsplit_table_disagreements(extraction,context,region))
    conflicts=region.get("table_source_boundary_review",[])
    if conflicts:
        flags.append(dict(code="table_source_cell_boundary_requires_review",conflicts=conflicts))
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
    # Similar spellings are still disagreements. Neither OCR nor VLM is a
    # reference answer: retain both, and ask for source-image review.
    # Three-syllable words matter too (e.g. 멋지게 / 맞지게).
    for item in context:
        source = item.get('text', '')
        if not isinstance(source, str) or not source.strip():
            continue
        variants = []
        for anchor in dict.fromkeys(re.findall(r'[가-힣]{3,}|[A-Za-z][A-Za-z0-9+._-]{3,}', source)):
            a = canonical(anchor)
            if a in output:
                continue
            matches = [t for t in output_tokens if canonical(t) != a
                       and SequenceMatcher(None, a, canonical(t)).ratio() >= .65]
            if matches:
                match = max(matches, key=lambda t: SequenceMatcher(None, a, canonical(t)).ratio())
                variants.append({'source_text_ocr': anchor, 'vlm_text': match})
        if variants:
            flags.append({'code': 'ocr_vlm_spelling_disagreement_requires_review',
                          'source_ref': item.get('source_ref'), 'variants': variants,
                          'meaning': 'Either extraction may be wrong; no automatic correction or approval'})
    # Whole-table text anchors cannot establish cell alignment. Canonical split
    # cells are compared individually above; prose anchor checks remain separate.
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
    if region.get('kind') == 'raster_text_recovery':
        # Preserve raw extraction and original references; flag exact redundant
        # context copies instead of deleting strings or conflating table values.
        items=[i for i in extraction.get('items',[]) if isinstance(i,dict)]
        key=lambda i:re.sub(r'\s+',' ',str(i.get('text',''))).strip()
        body={key(i) for i in items if i.get('type')!='context' and len(key(i))>=8}
        duplicated=sorted({key(i) for i in items if i.get('type')=='context' and key(i) in body})
        if duplicated:
            flags.append({'code':'duplicate_context_text_requires_review','texts':duplicated})
        ids={i['id'] for i in items if isinstance(i.get('id'),str)}
        for rel in extraction.get('relationships',[]):
            valid=(rel.get('type')=='visual_edge' and rel.get('basis')=='visible_line'
                   and type(rel.get('directed')) is bool
                   and isinstance(rel.get('from'),str) and isinstance(rel.get('to'),str)
                   and rel.get('from') in ids and rel.get('to') in ids
                   and rel.get('from')!=rel.get('to'))
            flags.append({'code':'model_visual_relationship_requires_source_review' if valid
                          else 'recovery_relationship_contract_requires_review',
                          'relationship':rel})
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
