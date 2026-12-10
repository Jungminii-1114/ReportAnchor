"""Check saved chunk -> original block -> N-02 references; never call a model."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'vlm/chunk_embedding'))
from rag.contracts import ContextExpansionConfig,DocumentRef,RetrievalCandidate,RetrievalCandidates
from rag.nodes.get_source_context import build_chunk_lookup,get_source_context,load_block_lookup,reconstruct_chunk_text


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def check(folder,values=()):
    folder=Path(folder)
    chunks=read(folder/'chunks.jsonl')
    if not chunks:raise ValueError('No chunks to validate')
    blocks=load_block_lookup(folder/'blocks.jsonl')
    lookup=build_chunk_lookup(chunks)
    span_count=0;cell_refs=0
    for c in chunks:
        if len(c['source_spans'])!=1:
            raise ValueError('Expected one contiguous source window per chunk')
        if reconstruct_chunk_text(c,blocks)!=c['text']:
            raise ValueError('Original text reconstruction mismatch: '+c['chunk_id'])
        for s in c['source_spans']:
            if ':search_' in s['block_id']:
                raise ValueError('Search projection used as source: '+s['block_id'])
            span_count+=1
        for fact in c.get('table_context',{}).get('cells',[]):
            for ref in [fact['source_cell'],*fact['row_header_sources'],*fact['column_header_sources']]:
                span=ref.get('source_span')
                if not span:continue  # An empty extraction string has no nonempty span.
                # Headers/ancestors may live outside the body window. Their
                # exact references are retained in metadata, not concatenated
                # into the source body required by the unchanged RAG contract.
                b=blocks[span['block_id']]
                if (span['source_locator']!=b['source_locator'] or not
                        0<=span['start_char']<span['end_char']<=len(b['text'])):
                    raise ValueError('Invalid mapped cell/header source range')
                cell_refs+=1
    request=RetrievalCandidates('original-source-check',[
        RetrievalCandidate(c['chunk_id'],c['doc_id'],c['version_sha256'],i+1,{})
        for i,c in enumerate(chunks)],{},'original-source-check')
    scope=[DocumentRef(*pair) for pair in sorted({(c['doc_id'],c['version_sha256']) for c in chunks})]
    result=get_source_context(request,lookup,blocks,document_scope=scope,
        config=ContextExpansionConfig(0,0,sum(len(c['text']) for c in chunks)+len(chunks)+1))
    if result.status!='success' or result.data is None:
        raise ValueError('N-02 failed: '+json.dumps(asdict(result),ensure_ascii=False))
    if len(result.data.evidence_items)!=len(chunks):raise ValueError('N-02 dropped a chunk')
    for item in result.data.evidence_items:
        c=lookup[item.chunk_id]
        exported = item.table_context
        if isinstance(exported, dict):
            exported = {key: value for key, value in exported.items() if key != 'exact_cell_positions'}
        if exported!=c.get('table_context') or item.review_required!=c['review_required']:
            raise ValueError('Table metadata/review status changed in N-02')
        for span in item.context_spans:
            length=span.context_end-span.context_start
            source=blocks[span.block_id]['text'][span.source_start:span.source_start+length]
            if source!=item.context_text[span.context_start:span.context_end]:
                raise ValueError('Context span does not match original source')
    cases=[]
    for c in chunks:
        if c['search_projection']['role']!='primary':continue
        for fact in c.get('table_context',{}).get('cells',[]):
            if fact['value'] not in values:continue
            cases.append(dict(value=fact['value'],title=c['table_context'].get('title'),
                unit=c['table_context'].get('unit'),row_header_path=fact['row_header_path'],
                column_header_path=fact['column_header_path'],source_span=fact['source_cell'].get('source_span'),
                bbox_pdf_pt=fact['source_cell'].get('bbox_pdf_pt')))
    return dict(status='PASS',chunks=len(chunks),original_source_spans=span_count,
        cell_and_header_span_mappings=cell_refs,n02_evidence_items=len(result.data.evidence_items),
        reconstruction='pass',table_context_and_review_status='preserved',
        source_block_ids_use_search_projection=False,model_calls=0,cases=cases,
        rag_contract='unchanged N-02; one contiguous source window per chunk',
        scope='Original references and unchanged N-02 only; final model answer and cell highlighting not tested')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--search',required=True,type=Path)
    parser.add_argument('--value',action='append',default=[])
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    if args.report and args.report.exists():parser.error('Use a new report path')
    result=check(args.search,args.value)
    output=json.dumps(result,ensure_ascii=False,indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(output+'\n',encoding='utf-8')
    print(output)


if __name__=='__main__':main()
