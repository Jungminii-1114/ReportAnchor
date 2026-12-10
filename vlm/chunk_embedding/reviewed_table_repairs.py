"""Apply explicit, source-hash-bound layout reviews; never rewrite original text.

The optional plan is a reviewed dataset artifact, not a page-specific heuristic.
An assistant layout review is NOT human approval. Existing review flags remain.
"""
import copy
import hashlib
import json
from pathlib import Path
from table_context_contract import SCHEMA_VERSION


def read(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def write(path,rows):
    Path(path).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')


def key(span):
    return (span['block_id'],span['start_char'],span['end_char'])


def exact(blocks,span):
    block=blocks[span['block_id']]
    if span['pdf_page']!=block['pdf_page'] or span['source_locator']!=block['source_locator']:
        raise ValueError('Reviewed repair source identity/locator mismatch')
    a,b=span['start_char'],span['end_char']
    if type(a)is not int or type(b)is not int or not 0<=a<b<=len(block['text']):
        raise ValueError('Reviewed repair source range invalid')
    return block['text'][a:b]


def validate_fact(blocks,fact):
    span=fact['source_cell']['source_span']
    if exact(blocks,span)!=fact['value']:raise ValueError('Reviewed value differs from original')
    for axis in ('row','column'):
        vals,refs=fact[axis+'_header_path'],fact[axis+'_header_sources']
        if len(vals)!=len(refs):raise ValueError('Reviewed header/source counts differ')
        for val,ref in zip(vals,refs):
            if ref['source_span']['block_id']!=span['block_id']:
                raise ValueError('Reviewed header borrowed from a different block')
            if exact(blocks,ref['source_span'])!=val:raise ValueError('Reviewed header differs from original')


def force_review(chunk,reason):
    chunk['review_required']=True
    chunk['answer_policy']='cite_with_uncertainty_do_not_resolve_conflicts'
    for review in chunk['block_reviews']:
        if review['block_id'] in chunk['source_block_ids']:
            review['review_required']=True
            if reason not in review['review_reasons']:review['review_reasons'].append(reason)
            review['answer_policy']=chunk['answer_policy']


def identify(chunk):
    payload=dict(schema=SCHEMA_VERSION,spans=chunk['source_spans'],
                 table_context=chunk.get('table_context'),search_text=chunk['search_text'])
    digest=hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:20]
    chunk['chunk_id']=chunk['doc_id']+':sourcechunk_'+digest


def apply_reviewed_repairs(folder,plan_path):
    root=Path(folder);plan=json.loads(Path(plan_path).read_text(encoding='utf-8-sig'))
    if plan.get('plan_schema')!='reviewed-source-links/1':raise ValueError('Unsupported reviewed repair plan')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8-sig'))
    if manifest['version_sha256']!=plan['source_pdf_sha256']:
        raise ValueError('Reviewed repair plan belongs to a different PDF')
    chunks=read(root/'chunks.jsonl');block_rows=read(root/'blocks.jsonl')
    blocks={b['block_id']:b for b in block_rows};originals=copy.deepcopy(blocks)
    records=read(root/'source_records.jsonl');initial_record_bytes=(root/'source_records.jsonl').read_bytes()
    pages={p for c in chunks for p in c['pdf_pages']}
    actions=[];skipped=0
    # Validate EVERY applicable action and replacement before writing anything.
    for action in plan['actions']:
        if action['kind'] not in {'restore_linkage','reclassify_header','continuation','reextract_missing_parent'}:
            raise ValueError('Unsupported reviewed repair action')
        if action['pdf_page'] not in pages:skipped+=1;continue
        sp=action['target_span'];bid=sp['block_id']
        if bid not in blocks:raise ValueError('Reviewed original block is unavailable: '+bid)
        sha=hashlib.sha256(blocks[bid]['text'].encode()).hexdigest()
        if sha!=action['original_block_text_sha256']:
            raise ValueError('Reviewed original block text changed: '+bid)
        if exact(blocks,sp)!=action['target_raw_text']:
            raise ValueError('Reviewed original cell text changed')
        if action['kind']=='restore_linkage':
            replacement=action['replacement_chunk']
            if replacement['version_sha256']!=manifest['version_sha256'] or replacement['doc_id']!=manifest['doc_id']:
                raise ValueError('Replacement document version mismatch')
            if len(replacement['source_spans'])!=1:raise ValueError('Replacement must retain one source window')
            if exact(blocks,replacement['source_spans'][0])!=replacement['text']:
                raise ValueError('Replacement N-02 text reconstruction mismatch')
            fact=replacement['table_context']['cells'][0];validate_fact(blocks,fact)
            window=replacement['source_spans'][0];value_span=fact['source_cell']['source_span']
            if (value_span['block_id']!=window['block_id'] or not
                    window['start_char']<=value_span['start_char']<value_span['end_char']<=window['end_char']):
                raise ValueError('Reviewed value is outside its source window')
            for name in ('title_source','unit_source'):
                ref=replacement['table_context'].get(name)
                if ref and exact(blocks,ref['source_span'])!=ref['text']:
                    raise ValueError('Reviewed metadata differs from original')
            if key(fact['source_cell']['source_span'])!=key(sp):
                # A split compound field may narrow, never move out of, its old cell.
                s=fact['source_cell']['source_span']
                if s['block_id']!=bid or not sp['start_char']<=s['start_char']<s['end_char']<=sp['end_char']:
                    raise ValueError('Reviewed value moved outside its original cell')
        actions.append(action)
    active={key(a['target_span']):a for a in actions}
    if len(active)!=len(actions):raise ValueError('Duplicate reviewed repair targets')
    provenance=dict(plan_id=plan['plan_id'],review_origin='assistant_original_pdf_layout_review',
                    human_approved=False,original_text_unchanged=True)
    covered=set();reclassified_present=0;continuation_present=0
    header_actions=[a for a in actions if a['kind']=='reclassify_header']
    for chunk in chunks:
        ctx=chunk.get('table_context')
        if not ctx:continue
        kept=[]
        for fact in ctx['cells']:
            action=active.get(key(fact['source_cell']['source_span']))
            if not action:kept.append(fact);continue
            covered.add(key(action['target_span']))
            if action['kind']=='restore_linkage':continue
            if action['kind']=='reclassify_header':reclassified_present+=1;continue
            if action['kind']=='continuation':
                continuation_present+=1
                fact['header_status']['row']=dict(status='unavailable',reason='row_continues_from_previous_pdf_page')
                fact['continuation_context']=dict(previous_pdf_page=action['previous_pdf_page'],
                    current_page_row_key_is_blank=True,**provenance)
                fact.pop('structure_status',None)
                fact['source_link_repair']=dict(status='continuation_reason_corrected',**provenance)
            elif action['kind']=='reextract_missing_parent':
                fact['reextraction_status']=dict(status='separate_reextraction_available',
                    replacement_block_id=plan['reextraction']['source_record']['block_id'],
                    original_alternative_still_incomplete=True,**provenance)
            kept.append(fact)
        ctx['cells']=kept
        source=ctx.get('source_record',{})
        matching=[a for a in header_actions if a['source_record']['block_id']==source.get('block_id')
                  and a['source_record'].get('alternative_index')==source.get('alternative_index')]
        if matching:
            ctx['reviewed_header_fragments']=[dict(source_span=a['target_span'],text=a['target_raw_text'],
                role='original_header_or_field_label',**provenance)for a in matching]
        if any(f.get('continuation_context')for f in kept):
            if not any(f['header_status']['row']['status']=='unresolved'for f in kept):
                ctx['structure_issues']=[i for i in ctx.get('structure_issues',[])if i['code']!='form_row_key_missing_or_ambiguous']
            if not ctx.get('structure_issues'):
                for review in chunk['block_reviews']:
                    original_reasons=blocks.get(review['block_id'],{}).get('review_reasons',[])
                    if 'table_source_layout_requires_review' not in original_reasons:
                        review['review_reasons']=[r for r in review['review_reasons']if r!='table_source_layout_requires_review']
        if matching or any(f.get('source_link_repair')or f.get('reextraction_status')for f in kept):
            force_review(chunk,'reviewed_layout_linkage_requires_user_review')
    if any(a['kind'] in {'continuation','reextract_missing_parent'} and key(a['target_span'])not in covered for a in actions):
        raise ValueError('Reviewed continuation/reextraction target was not emitted by this source dataset')
    restored=[]
    for action in actions:
        if action['kind']!='restore_linkage':continue
        chunk=copy.deepcopy(action['replacement_chunk']);ctx=chunk['table_context'];ctx['schema_version']=SCHEMA_VERSION
        chunk['document_title']=manifest.get('document_title',chunk['document_title'])
        fact=ctx['cells'][0];fact['source_link_repair']=dict(status='linkage_restored_original_grid_unchanged',**provenance)
        fact['source_cell']['original_cell_source_span']=copy.deepcopy(action['target_span'])
        fact['source_cell']['source_span_scope']='original_cell_text_substring' if key(fact['source_cell']['source_span'])!=key(action['target_span'])else 'original_cell_text'
        fact.pop('structure_status',None)
        if action.get('header_groups'):fact['header_groups']=copy.deepcopy(action['header_groups'])
        lines=[chunk['document_title']]
        if ctx.get('title'):lines.append(ctx['title'])
        if ctx.get('unit'):lines.append('(단위: '+ctx['unit']+')')
        labels=[*fact['display_column_header_path'],*fact['display_row_header_path']]
        lines.append(' / '.join(labels)+': '+fact['display_value']);chunk['search_text']='\n'.join(lines)
        force_review(chunk,'reviewed_layout_linkage_requires_user_review');identify(chunk);restored.append(chunk)
    chunks.extend(restored)
    extra_added=False
    extra=plan.get('reextraction')
    if extra and extra['source_record']['pdf_page'] in pages:
        r=copy.deepcopy(extra['source_record']);b=copy.deepcopy(extra['block'])
        if r['version_sha256']!=plan['source_pdf_sha256'] or r['doc_id']!=manifest['doc_id']:
            raise ValueError('Reextraction document identity mismatch')
        if b['block_id'] in blocks or r['block_id'] in {r['block_id']for r in records}:
            raise ValueError('Reextraction source ID already exists')
        if hashlib.sha256(b['text'].encode()).hexdigest()!=extra['block_text_sha256']or r['primary_text']!=b['text']:
            raise ValueError('Reextraction text checksum mismatch')
        blocks[b['block_id']]=b;records.append(r);extra_added=True
        for raw_chunk in extra['chunks']:
            c=copy.deepcopy(raw_chunk)
            if exact(blocks,c['source_spans'][0])!=c['text']:raise ValueError('Reextraction window mismatch')
            ctx=c['table_context'];ctx['schema_version']=SCHEMA_VERSION
            for f in ctx['cells']:validate_fact(blocks,f)
            ctx['reextraction_provenance']=dict(method=extra['method'],source_pdf_sha256=plan['source_pdf_sha256'],
                replaces_incomplete_alternative=False,**provenance)
            force_review(c,'native_reextraction_requires_user_review');identify(c);chunks.append(c)
    # Rebind units after reviewed header/subcell repairs and fresh extraction.
    from source_anchors import SourceAnchors
    from table_context_contract import bind_cell_units
    unit_anchors=SourceAnchors(records,blocks)
    for c in chunks:
        if c.get('table_context'):
            c['table_context']['schema_version']=SCHEMA_VERSION
            bind_cell_units(c['table_context'],unit_anchors)
            identify(c)
    for bid,b in originals.items():
        if blocks[bid]!=b:raise ValueError('Original source block mutated')
    # Original inventory stays byte-identical; a newly extracted ORIGINAL block
    # extends canonical blocks, just like retained original alternatives do.
    write(root/'blocks.jsonl',list(blocks.values()));write(root/'chunks.jsonl',chunks)
    if extra_added:
        addition=json.dumps(extra['source_record'],ensure_ascii=False)+'\n'
        (root/'source_records.jsonl').write_bytes(initial_record_bytes+(''if initial_record_bytes.endswith(b'\n')else '\n').encode()+addition.encode())
        page_rows=read(root/'pages.jsonl')
        for page in page_rows:
            if page['pdf_page']==extra['source_record']['pdf_page']:
                page['text']+='\n'+extra['block']['text'];page['char_count']=len(page['text'])
        write(root/'pages.jsonl',page_rows)
    report=dict(plan_id=plan['plan_id'],input_original_blocks_unchanged=True,
        original_source_record_bytes_retained_as_prefix=(root/'source_records.jsonl').read_bytes().startswith(initial_record_bytes),
        applicable_actions=len(actions),skipped_out_of_page_scope=skipped,
        continuation_cases=sum(a['kind']=='continuation'for a in actions),
        restored_linkage_cases=len(restored),header_reclassification_cases=len(header_actions),
        separate_reextraction_added=extra_added,
        source_records_change_reason=('fresh_native_reextraction_appended_original_bytes_preserved' if extra_added else 'no_source_record_change'),
        incomplete_old_alternative_kept_for_review=sum(a['kind']=='reextract_missing_parent'for a in actions),
        output_chunks=len(chunks),output_source_records=len(records),model_calls=0,human_approval_claimed=False)
    (root/'reviewed_table_repairs_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return report
