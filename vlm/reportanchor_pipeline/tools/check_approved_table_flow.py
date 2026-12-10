"""Read-only saved-data approval simulation against the LOCAL RAG implementation.

No model calls, real approvals, source edits or retrieval quality claims. Approval
objects exist only in memory. A PASS here never approves a PDF or its extraction.
"""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
# This tool intentionally imports the user's local RAG; no bundled stand-in.
from rag.contracts import ContextExpansionConfig,DocumentRef,RetrievalCandidate,RetrievalCandidates
from rag.nodes.get_source_context import anchored_table_cells,anchored_table_unit,build_chunk_lookup,get_source_context
from rag.nodes.draft_answer import DraftAnswerNode


def read(path):
    return [json.loads(l)for l in path.read_text(encoding='utf-8-sig').splitlines()if l.strip()]


def marker(span):return span.block_id,span.start_char,span.end_char


def run(folder,pages=(),cases_path=None):
    folder=Path(folder)
    inventories={f:hashlib.sha256((folder/f).read_bytes()).hexdigest()for f in ['chunks.jsonl','blocks.jsonl','source_records.jsonl']}
    chunks=read(folder/'chunks.jsonl');blocks={b['block_id']:b for b in read(folder/'blocks.jsonl')}
    chunks=[c for c in chunks if c.get('table_context') and c['search_projection']['role']=='primary'
            and (not pages or c['table_context']['pdf_page']in pages)]
    if not chunks:raise ValueError('No primary table chunks in the requested scope')
    lookup=build_chunk_lookup(chunks)
    request=RetrievalCandidates('offline-approval-flow',[
      RetrievalCandidate(c['chunk_id'],c['doc_id'],c['version_sha256'],i+1,{})for i,c in enumerate(chunks)],{},'saved-primary-table-scope')
    scope=[DocumentRef(*x)for x in sorted({(c['doc_id'],c['version_sha256'])for c in chunks})]
    config=ContextExpansionConfig(0,0,max(1000000,sum(len(c['text'])for c in chunks)*10))
    needs_review=lambda c:c['review_required']or any(blocks[s['block_id']].get('review_required',False)for s in c['source_spans'])
    approvals={c['chunk_id']:dict(fingerprint='OFFLINE-TEST-ONLY',approved_at='OFFLINE-TEST-ONLY',table_scope=None)
               for c in chunks if needs_review(c)}
    def collect(rows,approved):
        result=get_source_context(request,build_chunk_lookup(rows),blocks,document_scope=scope,config=config,
                                  human_approvals=approvals if approved else None)
        if result.status!='success' or result.data is None or len(result.data.evidence_items)!=len(rows):
            raise ValueError('N-02 rejected saved scope: '+json.dumps(asdict(result),ensure_ascii=False))
        return result.data
    before=collect(chunks,False);after=collect(chunks,True)
    assert len(before.evidence_items)==len(after.evidence_items)==len(chunks)
    source_checks=0;rendered=[];fallback=[];native=[];unique_cells=set();rendered_units=set()
    for old,item in zip(before.evidence_items,after.evidence_items):
        c=lookup[item.chunk_id]
        # Every real source segment, including headers outside the body window,
        # must map exactly; separators have no fabricated source references.
        for span in item.context_spans:
            n=span.context_end-span.context_start
            assert blocks[span.block_id]['text'][span.source_start:span.source_start+n]==item.context_text[span.context_start:span.context_end]
            source_checks+=1
        ctx={k:v for k,v in item.table_context.items()if k!='exact_cell_positions'}
        assert ctx==c['table_context'],'Table metadata lost during simulated approval'
        if not needs_review(c):
            assert not item.review_required and not item.human_review
            assert item.context_text==old.context_text
            native.append(item.chunk_id);continue
        assert old.review_required and old.table_context.get('exact_cell_positions')==[]
        assert not item.review_required and item.human_review is not None
        facts=anchored_table_cells(c,blocks)
        if not facts:
            assert 'exact_cell_positions'not in item.table_context
            fallback.append(dict(chunk_id=item.chunk_id,page=c['table_context']['pdf_page'],reason='no_cells_with_both_exact_header_axes'))
            continue
        positions=item.table_context['exact_cell_positions'];assert len(positions)==len(facts)
        for fact,pos in zip(facts,positions):
            def text_at(pair):return item.context_text[pair[0]:pair[1]]
            assert text_at(pos['value'])==fact['value'].text
            assert [text_at(p)for p in pos['row_headers']]==[s.text for s in fact['row_headers']]
            assert [text_at(p)for p in pos['column_headers']]==[s.text for s in fact['column_headers']]
            unique_cells.add(marker(fact['value']))
            unit=anchored_table_unit(c,blocks)
            if unit:
                assert text_at(pos['unit'])==unit.text;rendered_units.add(marker(unit))
            else:assert pos.get('unit')is None
        rendered.append(dict(chunk_id=item.chunk_id,page=c['table_context']['pdf_page'],cells=len(facts),context_text=item.context_text))
    # Call the real prompt preparation method, without constructing a client or
    # requesting any LLM answer.
    node=object.__new__(DraftAnswerNode)
    prepared=node._prepare_evidence(after)
    assert len(prepared)==len(chunks)
    assert all(entry['context_text']==item.context_text for entry,item in zip(prepared,after.evidence_items))
    prompt=node._build_prompt('검증용 표 질문',prepared)
    assert json.loads(prompt.rsplit('\n[입력 자료]\n',1)[1])['evidence']==prepared
    rag_source=Path(sys.modules[get_source_context.__module__].__file__)
    # Does changing ONLY new unit metadata change the current draft input?
    probe_rows=copy.deepcopy(chunks);probed=0
    for c in probe_rows:
        for f in c['table_context']['cells']:
            if f.get('unit'):
                f['unit']='__OFFLINE_UNIT_METADATA_PROBE__';probed+=1
    probe_payload=node._prepare_evidence(collect(probe_rows,True)) if probed else prepared
    probe=dict(cells_probed=probed,draft_payload_changed=probe_payload!=prepared,
               scope='In-memory unit metadata probe; original values, source text and approvals are not written.')
    regression=[]
    if cases_path:
        from rag.nodes._numeric_criteria import _actual_values
        gold=json.loads(Path(cases_path).read_text(encoding='utf-8-sig'))
        assert {c['version_sha256']for c in chunks}=={gold['pdf_sha256']}
        norm=lambda s:re.sub(r'\s+','',s)
        all_items={i.chunk_id:i for i in after.evidence_items}
        for case in [*gold.get('cases',[]),*gold.get('cell_unit_cases',[])]:
            matches=[]
            for c in chunks:
                t=c['table_context']
                if t['pdf_page']!=case['page']:continue
                for f in t['cells']:
                    if (f['display_value']==case['value'] and norm(case['row'])in norm(' / '.join(f['display_row_header_path']))
                      and norm(case['column'])in norm(' / '.join(f['display_column_header_path']))
                      and norm(case.get('panel',''))in norm(' / '.join(f['display_column_header_path']))):
                        matches.append(c['chunk_id']);break
            if not matches:continue
            items=[all_items[cid]for cid in dict.fromkeys(matches)]
            years=re.findall(r'(?<!\d)(202[0-9]|2[45])(?!\d)',case['column'])
            # Numeric criterion reading is meaningful only for explicit year
            # questions supported by the existing RAG, not for bare percentages.
            numeric=None
            if years and case['unit']=='백만원':
                year=int(years[0]);year=year+2000 if year<100 else year
                values,_=_actual_values(year,case['row'],case['unit'],items)
                numeric=dict(year=year,actual_values=list(values.values()),
                    expected=case['value']+case['unit'],matched=case['value']+case['unit']in values.values())
            regression.append(dict(**case,matched_chunks=matches,review_gate_applied=any(cid in approvals for cid in matches),numeric_criterion=numeric))
    assert inventories=={f:hashlib.sha256((folder/f).read_bytes()).hexdigest()for f in inventories}
    numeric=[x for x in regression if x.get('numeric_criterion')]
    misses=[x for x in numeric if not x['numeric_criterion']['matched']]
    gaps=bool(fallback or misses or probed and not probe['draft_payload_changed'])
    return dict(status='PASS_WITH_COMPATIBILITY_GAPS' if gaps else 'PASS',
      structural_checks='PASS',approval_mode='SIMULATED_IN_MEMORY_NOT_HUMAN_APPROVAL',
      search=str(folder.resolve()),selected_primary_table_chunks=len(chunks),pages=sorted({c['table_context']['pdf_page']for c in chunks}),
      simulated_approval_chunks=len(approvals),approved_labelled_chunks=len(rendered),approved_exact_cells=len(unique_cells),
      preexisting_nonreview_chunks=len(native),approved_fallback_chunks=fallback,
      context_source_segment_checks=source_checks,rendered_table_unit_sources=len(rendered_units),
      source_mapping='PASS',negative_unapproved_gate='PASS',draft_context_forwarding='PASS',
      draft_prompt_payload='PASS',rag_source_file=str(rag_source.resolve()),
      rag_source_sha256=hashlib.sha256(rag_source.read_bytes()).hexdigest(),
      metadata_probe=probe,regression_cases=regression,
      numeric_criterion_counts=dict(checked=len(numeric),matched=len(numeric)-len(misses),not_found=len(misses)),
      numeric_criterion_misses=[dict(page=x['page'],row=x['row'],column=x['column'],value=x['value'],
        review_gate_applied=x['review_gate_applied'])for x in misses],
      rendered_examples=rendered[:3],inputs_unchanged=True,model_calls=0,
      limitations=['Retrieval is bypassed using saved primary table chunks.',
        'Approval is simulated only; no PDF is approved and no approval store is changed.',
        'Checks exact retained-source mapping, not semantic OCR/VLM accuracy.',
        'Does not generate or verify a final LLM answer.',
        'Numeric-criterion misses are compatibility observations, not silently treated as successes.'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True,type=Path);p.add_argument('--pages',default='')
    p.add_argument('--cases',type=Path);p.add_argument('--report',type=Path)
    a=p.parse_args()
    if a.report and a.report.exists():p.error('Report already exists; choose a new path')
    result=run(a.search,{int(x)for x in a.pages.split(',')if x.strip()},a.cases)
    data=json.dumps(result,ensure_ascii=False,indent=2)
    if a.report:a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(data+'\n',encoding='utf-8')
    if a.report:
        summary={k:v for k,v in result.items()if k not in {'regression_cases','rendered_examples','approved_fallback_chunks'}}
        summary['approved_fallback_chunks']=len(result['approved_fallback_chunks'])
        summary['report']=str(a.report.resolve())
        print(json.dumps(summary,ensure_ascii=False,indent=2))
    else:print(data)


if __name__=='__main__':main()
