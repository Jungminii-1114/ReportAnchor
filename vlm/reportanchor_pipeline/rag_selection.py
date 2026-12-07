"""Retrieval coverage with uncertainty; never certify extracted claims."""
import collections
import json
import re
import unicodedata
from source_text_audit import audit_source_text

VERSION='retrieval-with-review-3-ocr-source-review'
ACTIVE={'vlm_candidate','review_required'}


def canonical(s):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',str(s)))


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def overlap(a,b):
    return area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])/max(area(a),1e-9)


def bbox(p,height):
    b=p['bbox']
    return [b['l'],height-b['t'],b['r'],height-b['b']] if b.get('coord_origin')=='BOTTOMLEFT' else [b['l'],b['t'],b['r'],b['b']]


def extraction_text(extraction):
    return json.dumps({k:extraction.get(k,[]) for k in ('items','relationships','issues')},ensure_ascii=False)


def table_text(data):
    cells=[{'rows':[c.get('start_row_offset_idx'),c.get('end_row_offset_idx')],
            'columns':[c.get('start_col_offset_idx'),c.get('end_col_offset_idx')],
            'header':bool(c.get('column_header')),'text':c.get('text','')}
           for c in data.get('table_cells',[]) if str(c.get('text','')).strip()]
    return json.dumps({'rows':data.get('num_rows'),'columns':data.get('num_cols'),'cells':cells},ensure_ascii=False) if cells else ''


def source_text(record):
    if record['extraction_method']=='selection_and_supplement':
        ocr=record.get('ocr') or {}
        if ocr.get('status')=='extracted_unverified':
            return '\n'.join(v['text_raw'] for v in ocr.get('records',[]) if v.get('text_raw','').strip())
        return ''
    if record['kind']=='table':
        data=record.get('corrected_structured_data') if record.get('preferred_structure')=='corrected_structured_data' else record.get('structured_data')
        return table_text(data or {})
    return record.get('text','')


def same_source_piece(piece,combined):
    """Exact containment can deduplicate splits, never 10 vs 100."""
    piece,combined=canonical(piece),canonical(combined)
    if not piece:
        return False
    if piece==combined or collections.Counter(piece)==collections.Counter(combined):
        return True
    for match in re.finditer(re.escape(piece),combined):
        before=combined[match.start()-1:match.start()] if match.start() else ''
        after=combined[match.end():match.end()+1]
        if piece[0].isdigit() and before and before in '0123456789.,':
            continue
        if piece[-1].isdigit() and after and after in '0123456789.,%':
            continue
        return True
    return False


def select_records(records,entry):
    regions=entry.get('selection',{}).get('regions',[])
    routes={r['region_id']:r for r in regions}
    material={r['block_id']:source_text(r) for r in records}
    native=[r for r in records if r['extraction_method']=='pymupdf']
    pn=entry['pdf_page'];height=entry['page_size'][1]
    margins=[bbox(p,height) for t in entry.get('docling',{}).get('texts',[])
             if t.get('label') in {'page_header','page_footer'}
             for p in t.get('prov',[]) if int(p['page_no'])==pn]

    def is_margin(record):
        text=material[record['block_id']]
        return (record['kind'] in {'page_header','page_footer'} or
                any(overlap(record['bbox'],m)>=.5 for m in margins) or
                (record['bbox'][1]>.9*height and bool(re.fullmatch(r'[-–—]?\s*\d+\s*[-–—]?',text.strip()))))

    def add_alternative(owner,record):
        if record is owner or not material[record['block_id']].strip():
            return
        if not any(a['block_id']==record['block_id'] for a in owner['source_alternatives']):
            owner['source_alternatives'].append({'block_id':record['block_id'],
                'extraction_method':record['extraction_method'],'text':material[record['block_id']],
                'bbox':list(record['bbox']),'pdf_page':pn,'verification_status':'unverified'})
        for i,native in enumerate(record.get('native_alternatives',[])):
            key=record['block_id']+':native_alternative_'+str(i)
            if native.get('text','').strip() and not any(a['block_id']==key for a in owner['source_alternatives']):
                owner['source_alternatives'].append({'block_id':key,'source_record_id':record['block_id'],
                    'extraction_method':'pymupdf_table_alternative','text':native['text'],
                    'bbox':native['bbox'],'pdf_page':pn,'verification_status':'unverified'})

    def allow(record,reason,review=False,details=None):
        record.update(rag_eligible=True,rag_selection_reason=reason)
        if review:
            record['review_required']=True
        if details:
            record['review_reasons'].extend(details)

    for record in records:
        record.update(rag_eligible=False,rag_policy_version=VERSION,retrieval_status='withheld',
            needs_source_review=True,review_required=False,review_reasons=[],source_alternatives=[],
            verification_status='unverified',rag_selection_reason='empty_or_routing_metadata',
            answer_policy='not_an_answer_source')
        record.pop('deduplicated_into',None)
        record['text']=material[record['block_id']]

    # One record carries the model output and raw alternatives. Missing model
    # output falls back to identified source text instead of hiding that region.
    owners=[]
    for record in records:
        if record['extraction_method']!='selection_and_supplement':
            continue
        decision=record.get('decision');rid=record['block_id'].rsplit(':',1)[-1]
        route=routes.get(rid,{})
        if decision=='merged_into_parent':
            record['rag_selection_reason']='merged_region_uses_parent_record'
            parent=record.get('merged_into_region_id')
            if parent:
                record['deduplicated_into']=record['block_id'].rsplit(':',1)[0]+':'+parent
            continue
        if decision not in ACTIVE and decision!='review_unresolved':
            if decision=='ocr_candidate' and record['text'].strip():
                allow(record,'targeted_ocr_candidate_unverified')
            else:
                record['rag_selection_reason']='routing_metadata_not_embedding_text'
            continue
        sources=[r for r in records if r is not record and material[r['block_id']].strip()
                 and (r['extraction_method']!='selection_and_supplement' or r.get('decision')=='ocr_candidate')
                 and overlap(r['bbox'],record['bbox'])>=.5 and not is_margin(r)]
        vlm=record.get('vlm') or {};extraction=vlm.get('extraction') or {}
        complete=vlm.get('status')=='schema_valid_content_unverified' and bool(extraction.get('items'))
        if complete:
            record['text']=extraction_text(extraction)
            audit=vlm.get('quality_audit') or {}
            review=audit.get('status') not in {'no_disagreement_flagged','notes_only_unverified'}
            details=list(audit.get('flags',[]))
            row_inferences=[rel for rel in extraction.get('relationships',[])
                            if rel.get('type')=='table_row_parent' and
                            rel.get('verification_status')=='numbering_inferred_unverified']
            if row_inferences:
                review=True
                details.append({'code':'split_row_parent_inferred_from_numbering',
                                'relationship_count':len(row_inferences),
                                'verification_status':'unverified'})
            if review and not details:
                details=[{'code':'supplement_quality_unverified','audit_status':audit.get('status')}]
            allow(record,'supplement_retrievable_with_review' if review else 'structured_supplement_candidate_unverified',review,details)
        elif sources:
            record['text']=''
            record['fallback_source_block_ids']=[r['block_id'] for r in sources]
            allow(record,'source_fallback_for_incomplete_supplement',True,[{
                'code':'supplement_incomplete','region_id':rid,'decision':decision,
                'vlm_status':vlm.get('status','not_run'),'error':vlm.get('error'),
                'selection_reasons':route.get('reason',[])}])
        else:
            record['rag_selection_reason']='no_readable_text_for_region'
        if record['rag_eligible']:
            owners.append(record)
            for source in sources:
                add_alternative(record,source)

    for record in records:
        if any(record is r for r in owners) or record['extraction_method']=='selection_and_supplement':
            continue
        if is_margin(record):
            record['rag_selection_reason']='page_header_footer_or_page_number'
            continue
        if not record['text'].strip():
            continue
        covered=[r for r in owners if overlap(record['bbox'],r['bbox'])>=.5]
        if covered:
            owner=min(covered,key=lambda r:area(r['bbox']))
            add_alternative(owner,record)
            record.update(rag_selection_reason='source_alternative_bundled_with_region',deduplicated_into=owner['block_id'])
        elif record['kind']=='table':
            route=next((r for r in regions if record.get('source_ref') in r.get('source_refs',[]) and r['kind']=='table'),None)
            review=not route or route['decision']!='parser_only'
            allow(record,'table_candidate_requires_review' if review else 'source_agreeing_table_candidate_unverified',review,
                  [{'code':'table_structure_requires_review'}] if review else None)
        elif record['extraction_method']=='pymupdf':
            allow(record,'native_source_candidate_unverified')
        else:
            covered=[r for r in native if r['rag_eligible'] and
                     (overlap(r['bbox'],record['bbox'])>=.5 or overlap(record['bbox'],r['bbox'])>=.5)]
            if covered:
                combined=''.join(material[r['block_id']] for r in covered)
                owner=max(covered,key=lambda r:overlap(r['bbox'],record['bbox']))
                add_alternative(owner,record)
                record['deduplicated_into']=owner['block_id']
                if same_source_piece(record['text'],combined):
                    record['rag_selection_reason']='duplicate_native_source_text'
                else:
                    record['rag_selection_reason']='native_ocr_alternative_bundled_for_review'
                    owner['review_required']=True
                    owner['review_reasons'].append({'code':'source_text_difference_or_segmentation',
                        'alternative_block_id':record['block_id'],
                        'native_context_block_ids':[r['block_id'] for r in covered],
                        'meaning':'Different extraction or block boundaries; neither is automatically corrected.'})
            else:
                allow(record,'docling_source_candidate_unverified')

    for record in records:
        if record.get('decision')=='ocr_candidate' and record['rag_eligible']:
            covered=[r for r in owners if r is not record and overlap(record['bbox'],r['bbox'])>=.5]
            if covered:
                owner=min(covered,key=lambda r:area(r['bbox']));add_alternative(owner,record)
                record.update(rag_eligible=False,rag_selection_reason='ocr_alternative_bundled_with_region',
                              deduplicated_into=owner['block_id'])

    for record in records:
        if not record['rag_eligible']:
            continue
        # Explicitly retain uncertainty for standalone OCR. A well-formed OCR
        # string can still be a wrong name/headline; regex checks cannot prove it.
        method = record['extraction_method']
        standalone = method == 'docling_native_or_easyocr'
        ocr = record.get('ocr') if record.get('decision') == 'ocr_candidate' else None
        extra = audit_source_text(record['text'], method=method, ocr=ocr, standalone=standalone)
        if extra:
            record['review_required'] = True
            record['review_reasons'].extend(extra)
        if entry.get('status') and entry['status']!='selected':
            record['review_required']=True
            record['review_reasons'].append({'code':'page_processing_incomplete',
                'page_status':entry['status'],'error':entry.get('error')})
        record['primary_text']=record['text']
        if record['review_required']:
            record['retrieval_status']='candidate_requires_review'
            record['answer_policy']='cite_with_uncertainty_do_not_resolve_conflicts'
            parts=['[검토 필요: 아래 추출값은 확정된 사실이 아닙니다.]']
            if record['primary_text']:
                parts.append('[주 추출 결과]\n'+record['primary_text'])
            for alt in record['source_alternatives']:
                parts.append('[추출 대안: '+alt['extraction_method']+'; '+alt['block_id']+']\n'+alt['text'])
            record['text']='\n\n'.join(parts)
        else:
            record['retrieval_status']='candidate_unverified'
            record['answer_policy']='use_as_unverified_source_with_citation'
    return records
