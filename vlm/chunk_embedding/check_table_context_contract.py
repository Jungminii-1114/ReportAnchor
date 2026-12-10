"""Check table-context/5 exact references and shared cases without model calls."""
import argparse
import collections
import json
from pathlib import Path
import re
import sys
from table_context_contract import SCHEMA_VERSION


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def check(folder, cases_path=None):
    folder = Path(folder)
    chunks = read(folder/'chunks.jsonl')
    blocks = {b['block_id']: b for b in read(folder/'blocks.jsonl')}
    facts, tables, refs, raw_mismatches, windows = {}, {}, 0, [], 0

    def exact(ref, value=None):
        span = ref['source_span']; b = blocks[span['block_id']]
        if ':search_' in b['block_id'] or span['pdf_page'] != b['pdf_page'] or span['source_locator'] != b['source_locator']:
            raise ValueError('Original identity/locator mismatch')
        start,end = span['start_char'],span['end_char']
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(b['text']):
            raise ValueError('Invalid original range')
        text = b['text'][start:end]
        if value is not None and text != value:
            raise ValueError('Source slice differs from exported value')
        return text

    for c in chunks:
        if len(c['source_spans']) != 1:
            raise ValueError('Expected one contiguous original window')
        s = c['source_spans'][0]
        if exact({'source_span':s}) != c['text']:
            raise ValueError('N-02 text reconstruction mismatch')
        windows += 1
        t = c.get('table_context')
        if not t:
            continue
        if t.get('schema_version') != SCHEMA_VERSION:
            raise ValueError('Unsupported table context schema')
        for fragment in t.get('reviewed_header_fragments',[]):
            exact(fragment,fragment['text']); refs += 1
            if fragment['source_span']['block_id']!=c['source_spans'][0]['block_id']:
                raise ValueError('Reclassified header borrowed from another block')
            if fragment.get('human_approved') is not False or not c['review_required']:
                raise ValueError('Layout repair must not claim human approval')
        tables[(t['table_id'], t['source_record'].get('alternative_index'))] = t
        for key in ('title_source','unit_source'):
            src = t.get(key)
            if src:
                if src['block_id'] != src['source_span']['block_id']:
                    raise ValueError('Metadata block identity differs from its span')
                exact(src,src['text']); refs += 1
                if key == 'unit_source' and blocks[src['block_id']]['text'].count(src['text']) != 1:
                    raise ValueError('Ambiguous metadata substring')
        for name in ('title','unit'):
            status = t.get(name+'_status',{})
            if status.get('status') == 'anchored':
                if not t.get(name) or not t.get(name+'_source'):
                    raise ValueError('Anchored metadata requires a value and source')
            elif status.get('status') in {'unavailable','unresolved'} and status.get('reason'):
                if name in t or name+'_source' in t:
                    raise ValueError('Unresolved metadata cannot claim a resolved value')
            else:
                raise ValueError('Missing metadata status or reason')
        if t.get('title') and t['title'] != t['title_source']['text']:
            raise ValueError('Title differs from its exact source')
        if t.get('unit') and t['unit'] not in t['unit_source']['text']:
            raise ValueError('Unit is absent in its source')
        for f in t['cells']:
            exact(f['source_cell'],f['value']); refs += 1
            unit_status=f.get('unit_status',{})
            if unit_status.get('status')=='anchored':
                src=f['unit_source'];span=src['source_span'];scope=f['unit_scope']
                if src['block_id']!=span['block_id'] or span['pdf_page']!=t['pdf_page']:
                    raise ValueError('Cell unit source identity/page mismatch')
                exact(src,src['text']);refs+=1
                if blocks[src['block_id']]['text'].count(src['text'])!=1 or f['unit']not in src['text']:
                    raise ValueError('Cell unit source is ambiguous or lacks its unit')
                if scope in {'column_header','row_header'}:
                    axis=scope.split('_')[0]
                    relevant=[r['source_span']for r in f[axis+'_header_sources']]
                    if not any(h['block_id']==span['block_id'] and
                        f['unit']in blocks[h['block_id']]['text'][h['start_char']:h['end_char']] and
                        ((span['start_char']<=h['start_char']<h['end_char']<=span['end_char'])or
                         (h['start_char']<=span['start_char']<span['end_char']<=h['end_char']))for h in relevant):
                        raise ValueError('Cell unit does not reference its own axis headers')
                elif scope=='cell_literal':
                    v=f['source_cell']['source_span']
                    if span['block_id']!=v['block_id'] or f['unit']not in f['value'] or not (
                        span['start_char']<=v['start_char']<v['end_char']<=span['end_char']):
                        raise ValueError('Cell literal unit source does not contain its value')
                elif scope!='table_note':raise ValueError('Unknown cell unit scope')
            elif unit_status.get('status') in {'unavailable','unresolved'} and unit_status.get('reason'):
                if any(k in f for k in ('unit','unit_source','unit_scope')):
                    raise ValueError('Unresolved cell unit cannot claim an anchored unit')
            else:raise ValueError('Cell unit status/reason missing')
            original=f['source_cell'].get('original_cell_source_span')
            if original:
                exact({'source_span':original});sp=f['source_cell']['source_span']
                if original['block_id']!=sp['block_id'] or not original['start_char']<=sp['start_char']<sp['end_char']<=original['end_char']:
                    raise ValueError('Reviewed substring is outside its original cell')
            for name in ('source_link_repair','continuation_context','reextraction_status'):
                if name in f and (f[name].get('human_approved') is not False or not c['review_required']):
                    raise ValueError('Layout repair must remain under review')
            if f.get('continuation_context'):
                if f['row_header_sources'] or not 1<=f['continuation_context']['previous_pdf_page']<t['pdf_page']:
                    raise ValueError('Continuation must describe absence, not fabricate a same-block header')
            for group in f.get('header_groups',[]):
                path=f[group['axis']+'_header_path']
                if not group['path_indices'] or any(type(i)is not int or not 0<=i<len(path)for i in group['path_indices']):
                    raise ValueError('Invalid original header fragment group')
            for axis in ('row','column'):
                path, sources = f[axis+'_header_path'],f[axis+'_header_sources']
                if len(path) != len(sources):
                    raise ValueError('Header path/source count differs')
                for val,ref in zip(path,sources):
                    if ref.get('source_span',{}).get('block_id') != f['source_cell']['source_span']['block_id']:
                        raise ValueError('Header must reference the same original block as its cell')
                    exact(ref,val); refs += 1
                status = f['header_status'][axis]
                if sources:
                    if status.get('status') != 'anchored':
                        raise ValueError('Referenced header must have an anchored status')
                elif status.get('status') not in {'unavailable','unresolved'} or not status.get('reason'):
                    raise ValueError('Missing header status or reason')
            src = f['source_cell']['source_span']
            key = (src['block_id'],src['start_char'],src['end_char'])
            facts.setdefault(key,(c,t,f))
    case_results=[]
    cell_unit_case_results=[]
    if cases_path:
        gold=json.loads(Path(cases_path).read_text(encoding='utf-8'))
        identities={c['version_sha256'] for c in chunks}
        if identities != {gold['pdf_sha256']}:
            raise ValueError('Regression source PDF differs')
        norm=lambda text: re.sub(r'\s+', '', text)
        for case in gold['cases']:
            matches=[]
            for c,t,f in facts.values():
                if c['search_projection']['role']!='primary' or t['pdf_page']!=case['page']:
                    continue
                rows=norm(' / '.join(f['display_row_header_path']))
                columns=norm(' / '.join(f['display_column_header_path']))
                if (f['display_value']==case['value'] and norm(case['row']) in rows
                    and case['column'] in columns and norm(case.get('panel','')) in columns
                    and t.get('unit')==case['unit'] and f['row_header_sources'] and f['column_header_sources']):
                    matches.append(c['chunk_id'])
            if not matches:
                raise ValueError('Missing anchored regression case: '+str(case))
            case_results.append(dict(**case, matched_chunks=sorted(set(matches))))
        for case in gold.get('cell_unit_cases',[]):
            matches=[]
            for c,t,f in facts.values():
                if c['search_projection']['role']!='primary' or t['pdf_page']!=case['page']:continue
                if (f['display_value']==case['value'] and norm(case['row'])in norm(' / '.join(f['display_row_header_path']))
                    and norm(case['column'])in norm(' / '.join(f['display_column_header_path']))
                    and f.get('unit')==case['unit'] and f['unit_status']['status']=='anchored'):
                    matches.append(c['chunk_id'])
            if not matches:raise ValueError('Missing exact cell-unit regression case: '+str(case))
            cell_unit_case_results.append(dict(**case,matched_chunks=sorted(set(matches))))
    return dict(status='PASS',schema_version=SCHEMA_VERSION,chunks=windows,unique_cells=len(facts),
        exact_reference_checks=refs,table_variants=len(tables),
        cells_with_both_header_axes=sum(bool(f['row_header_sources'] and f['column_header_sources']) for c,t,f in facts.values()),
        cells_with_structural_header_failure=sum(any(f['header_status'][axis]['status']=='unresolved' for axis in ('row','column')) for c,t,f in facts.values()),
        cells_with_structural_row_header_failure=sum(f['header_status']['row']['status']=='unresolved' for c,t,f in facts.values()),
        cells_with_structural_column_header_failure=sum(f['header_status']['column']['status']=='unresolved' for c,t,f in facts.values()),
        cells_with_explicit_missing_axis=sum(not(f['row_header_sources'] and f['column_header_sources']) for c,t,f in facts.values()),
        units=dict(collections.Counter(t['unit_status']['status'] for t in tables.values())),
        cell_units=dict(collections.Counter(f['unit_status']['status']for c,t,f in facts.values())),
        cell_unit_regression_cases=cell_unit_case_results,
        regression_cases=case_results,model_calls=0,
        scope='Exact serialized extraction references and regression cases; no semantic accuracy or human approval claim')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True);p.add_argument('--cases')
    args=p.parse_args()
    print(json.dumps(check(args.search,args.cases),ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
