"""Original-block anchoring and N-02 compatibility without model calls."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'vlm/chunk_embedding'))
from source_anchors import json_ranges, resolve_pointer, SourceAnchors
import prepare_search as search
from rag.contracts import ContextExpansionConfig,DocumentRef,RetrievalCandidate,RetrievalCandidates
from rag.nodes.get_source_context import get_source_context,build_chunk_lookup,reconstruct_chunk_text


def record(key,raw,kind='text',**fields):
    result=dict(block_id=key,doc_id='sample',version_sha256='a'*64,pdf_page=3,
                kind=kind,primary_text=raw,text=raw,bbox=[0,100,200,300],
                review_required=True,review_reasons=['check'],
                answer_policy='cite_with_uncertainty_do_not_resolve_conflicts',source_alternatives=[])
    result.update(fields)
    return result


def original(r):
    return dict(block_id=r['block_id'],doc_id=r['doc_id'],version_sha256=r['version_sha256'],
                pdf_page=r['pdf_page'],text=r['text'],review_required=r['review_required'],
                verification_status='unverified',extraction_method='fixture',
                source_locator=dict(type='pdf_page_bbox',pdf_page=r['pdf_page'],bbox=r['bbox'],
                                    units='pt',coordinate_space='pymupdf_unrotated_page'))


def table():
    return dict(cells=[dict(rows=[0,1],columns=[0,1],header=True,text='항목'),
                       dict(rows=[0,1],columns=[1,2],header=True,text='2025년'),
                       dict(rows=[1,2],columns=[0,1],text='별도 항목'),
                       dict(rows=[1,2],columns=[1,2],text='123',bbox_pdf_pt=[10,110,20,120])])


class OriginalSpans(unittest.TestCase):
    def prepare(self,records):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        root=Path(temp.name)/'input';root.mkdir();out=root.parent/'search'
        search.write(root/'source_records.jsonl',records)
        search.write(root/'blocks.jsonl',[original(r) for r in records])
        (root/'manifest.json').write_text(json.dumps(dict(doc_id='sample',version_sha256='a'*64,
            page_count=3,document_title='Unrelated document')),encoding='utf-8')
        report=search.prepare(root,out,max_chars=500)
        chunks=search.read(out/'chunks.jsonl')
        blocks={b['block_id']:b for b in search.read(out/'blocks.jsonl')}
        return chunks,blocks,report,root,out

    def run_node(self,chunks,blocks,**options):
        request=RetrievalCandidates('test',[RetrievalCandidate(c['chunk_id'],c['doc_id'],
                    c['version_sha256'],n+1,{}) for n,c in enumerate(chunks)],{},'fixture')
        return get_source_context(request,build_chunk_lookup(chunks),blocks,
            document_scope=[DocumentRef('sample','a'*64)],
            config=options.pop('config',ContextExpansionConfig(0,0,12000)),**options)

    def test_json_offsets_for_nested_arrays_and_escaped_strings(self):
        raw=json.dumps({'a':[{'text':'줄1\n줄2 "인용" 한글'},123,True,None]},ensure_ascii=True)
        ranges=json_ranges(raw)
        for pointer,(start,end) in ranges.items():
            self.assertEqual(json.loads(raw[start:end]),resolve_pointer(json.loads(raw),pointer))

    def test_json_pointer_escaped_keys(self):
        raw='{"a/b":{"~key":"value"}}'
        self.assertIn('/a~1b/~0key',json_ranges(raw))

    def test_duplicate_json_keys_rejected(self):
        with self.assertRaisesRegex(ValueError,'Ambiguous'):
            json_ranges('{"text":"first","text":"second"}')

    def test_source_blocks_are_not_replaced_and_spans_reconstruct(self):
        r=record('source',json.dumps(table(),ensure_ascii=False),'table')
        chunks,blocks,report,root,out=self.prepare([r])
        self.assertTrue(report['input_original_blocks_unchanged'])
        self.assertEqual((root/'blocks.jsonl').read_bytes(),(out/'blocks.jsonl').read_bytes())
        for c in chunks:
            self.assertNotEqual(c['text'],c['search_text'])
            self.assertIn('별도 항목: 123',c['search_text'])
            self.assertEqual(c['source_block_ids'],['source'])
            self.assertEqual(reconstruct_chunk_text(c,blocks),c['text'])
            self.assertNotIn(':search_',c['source_spans'][0]['block_id'])
            ref=c['table_context']['cells'][0]['source_cell']
            span=ref['source_span']
            self.assertEqual(blocks[span['block_id']]['text'][span['start_char']:span['end_char']],'123')
            self.assertEqual(ref['bbox_pdf_pt'],[10,110,20,120])

    def test_missing_original_primary_fails_instead_of_fabricating_offsets(self):
        r=record('source','missing');r['text']='different'
        with self.assertRaisesRegex(ValueError,'absent or ambiguous'):
            SourceAnchors([r],{'source':original(r)}).field(r)

    def test_missing_alternative_inventory_retains_exact_original_alternative(self):
        r=record('source',json.dumps(table()),'table')
        alternate=table();alternate['cells'][-1]['text']='999'
        r['source_alternatives']=[dict(block_id='original_alt',text=json.dumps(alternate),bbox=[20,100,210,300])]
        chunks,blocks,report,_,_=self.prepare([r])
        self.assertEqual(report['retained_original_alternative_blocks_added'],1)
        self.assertEqual(blocks['original_alt']['text'],r['source_alternatives'][0]['text'])
        c=next(c for c in chunks if c['search_projection']['role']=='alternative')
        self.assertEqual(c['source_spans'][0]['block_id'],'original_alt')
        self.assertEqual(c['table_context']['cells'][0]['source_cell']['original_block_id'],'original_alt')
        self.assertEqual(reconstruct_chunk_text(c,blocks),c['text'])

    def test_repeated_alternative_words_never_bind_to_primary_substring(self):
        r=record('source','공통 단어와 본문',source_alternatives=[dict(block_id='alt1',text='공통'),
            dict(block_id='alt2',text='공통')])
        blocks={'source':original(r)};index=SourceAnchors([r],blocks)
        for i in (0,1):
            span=index.span(r,0,2,i)
            self.assertEqual(span['block_id'],f'alt{i+1}')
            self.assertEqual(span['start_char'],0)

    def test_unchanged_n02_accepts_contiguous_source_and_keeps_metadata(self):
        chunks,blocks,_,_,_=self.prepare([record('source',json.dumps(table()),'table')])
        result=self.run_node(chunks,blocks)
        self.assertEqual(result.status,'success')
        item=result.data.evidence_items[0]
        # 승인 단계 제거(#56, #77) 이후 표 청크도 즉시 칸 위치(exact_cell_positions)와 구조화 문맥을 만든다.
        original_meta={k:v for k,v in item.table_context.items() if k!='exact_cell_positions'}
        self.assertEqual(original_meta,chunks[0]['table_context'])
        self.assertTrue(item.table_context.get('exact_cell_positions'))
        self.assertTrue(item.review_required)
        self.assertTrue(item.context_text)
        self.assertTrue(all(s['block_id']=='source' for s in item.source_refs))

    def test_unchanged_n02_still_rejects_the_previous_v2_fragment_layout(self):
        chunks,blocks,_,_,_=self.prepare([record('source',json.dumps(table()),'table')])
        c=chunks[0]
        first=copy.deepcopy(c['source_spans'][0]);last=copy.deepcopy(first)
        first['end_char']=first['start_char']+2
        last['start_char']=last['end_char']-2
        c['source_spans']=[first,last]
        c['source_span_layout']='selected_original_fragments'
        c['text']='\n'.join(blocks[s['block_id']]['text'][s['start_char']:s['end_char']] for s in c['source_spans'])
        result=self.run_node(chunks,blocks)
        self.assertEqual(result.status,'error')
        self.assertEqual(result.diagnostics['get_source_context'].error_code,'NONCONTIGUOUS_SOURCE_SPANS')

    def test_every_chunk_has_one_window_without_a_special_rag_marker(self):
        chunks,blocks,_,_,_=self.prepare([record('source',json.dumps(table()),'table')])
        for c in chunks:
            self.assertEqual(len(c['source_spans']),1)
            self.assertNotEqual(c.get('source_span_layout'),'selected_original_fragments')
            # Removing our descriptive marker must still work in the original RAG.
            c.pop('source_span_layout',None)
        self.assertEqual(self.run_node(chunks,blocks).status,'success')

    def test_far_headers_are_mapped_without_enlarging_the_body_window(self):
        data=table()
        data['cells'][1]['padding']='x'*10000
        chunks,blocks,report,_,_=self.prepare([record('source',json.dumps(data),'table')])
        c=chunks[0];fact=c['table_context']['cells'][0]
        self.assertLess(len(c['text']),4000)
        self.assertEqual(fact['display_column_header_path'],['2025년'])
        self.assertEqual(fact['column_header_path'],['2025\\ub144'])
        header=fact['column_header_sources'][0]['source_span']
        self.assertLess(header['start_char'],c['source_spans'][0]['start_char'])
        self.assertEqual(self.run_node(chunks,blocks).status,'success')

    def test_n02_rejects_tampered_text_even_with_fragment_layout(self):
        chunks,blocks,_,_,_=self.prepare([record('source',json.dumps(table()),'table')])
        chunks[0]['text']+=' fabricated'
        result=self.run_node(chunks,blocks)
        self.assertEqual(result.status,'error')
        self.assertEqual(result.diagnostics['get_source_context'].error_code,'RECONSTRUCTION_MISMATCH')

    def test_n02_rejects_tampered_locator(self):
        chunks,blocks,_,_,_=self.prepare([record('source',json.dumps(table()),'table')])
        chunks[0]['source_spans'][0]['source_locator']['bbox']=[1,1,10,10]
        result=self.run_node(chunks,blocks)
        self.assertEqual(result.status,'error')
        self.assertEqual(result.diagnostics['get_source_context'].error_code,'SOURCE_LOCATOR_MISMATCH')

    def test_n02_default_expansion_preserves_real_offsets(self):
        chunks,blocks,_,_,_=self.prepare([record('source',json.dumps(table()),'table')])
        result=self.run_node(chunks,blocks,config=ContextExpansionConfig(12,12,12000))
        self.assertEqual(result.status,'success')
        for span in result.data.evidence_items[0].context_spans:
            b=blocks[span.block_id]
            self.assertEqual(result.data.evidence_items[0].context_text[span.context_start:span.context_end],
                             b['text'][span.source_start:span.source_start+span.context_end-span.context_start])

    def test_long_plain_text_keeps_search_budget_and_unique_ids(self):
        chunks,blocks,_,_,_=self.prepare([record('source','\n'.join('문장 '+str(i)+' '+('내용 '*25) for i in range(30)))])
        self.assertEqual(len(chunks),len({c['chunk_id'] for c in chunks}))
        for c in chunks:
            self.assertLessEqual(len(c['search_text']),500)
            self.assertEqual(reconstruct_chunk_text(c,blocks),c['text'])

    def test_repeated_alternative_windows_are_reused_without_duplicate_chunk_ids(self):
        r=record('source','본문',source_alternatives=[
            dict(block_id='long_alt',text='긴 대안 문장 '*1000),
            dict(block_id='short_alt',text='짧은 별도 대안')])
        chunks,blocks,report,_,_=self.prepare([r])
        self.assertGreater(report['identical_source_chunks_reused'],0)
        self.assertEqual(len(chunks),len({c['chunk_id'] for c in chunks}))
        self.assertEqual(self.run_node(chunks,blocks).status,'success')


if __name__=='__main__':unittest.main()
