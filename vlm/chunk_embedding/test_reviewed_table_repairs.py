"""Hash-bound reviewed metadata repairs preserve original sources and review."""
import copy
import hashlib
import json
from pathlib import Path
import unittest
import test_table_provenance as provenance
from test_search_context import record,panel_table
from prepare_search import read,write
from reviewed_table_repairs import apply_reviewed_repairs
from check_table_context_contract import check


class ReviewedRepairs(unittest.TestCase):
    prepare=provenance.TableProvenance.prepare

    def setup_case(self):
        data=panel_table();data['cells'][7]['text']='100 extra'
        r=record('table',json.dumps(data,ensure_ascii=False),[10,100,200,200],'table')
        chunks,out=self.prepare([r]);blocks={b['block_id']:b for b in read(out/'blocks.jsonl')}
        chunk,f=next((c,f)for c in chunks for f in c['table_context']['cells']if f['value']=='100 extra')
        span=copy.deepcopy(f['source_cell']['source_span'])
        action=dict(kind='restore_linkage',pdf_page=1,target_span=span,target_raw_text='100 extra',
          original_block_text_sha256=hashlib.sha256(blocks[span['block_id']]['text'].encode()).hexdigest(),
          source_record=copy.deepcopy(f['source_cell']['source_record']),replacement_chunk=copy.deepcopy(chunk))
        replacement=copy.deepcopy(f);replacement['value']=replacement['display_value']='100'
        replacement['source_cell']['source_span']['end_char']=span['start_char']+3
        action['replacement_chunk']['table_context']['cells']=[replacement]
        plan=dict(plan_schema='reviewed-source-links/1',plan_id='test',source_pdf_sha256='a'*64,actions=[action])
        return out,plan,action,blocks

    def apply(self,out,plan):
        p=out.parent/'plan.json';p.write_text(json.dumps(plan,ensure_ascii=False),encoding='utf-8')
        return apply_reviewed_repairs(out,p)

    def test_compound_cell_substring_and_original_inventory_preserved(self):
        out,plan,action,blocks=self.setup_case()
        originals=(out/'original_blocks.jsonl').read_bytes();records=(out/'source_records.jsonl').read_bytes()
        result=self.apply(out,plan)
        self.assertEqual(result['restored_linkage_cases'],1)
        self.assertEqual((out/'original_blocks.jsonl').read_bytes(),originals)
        self.assertEqual((out/'source_records.jsonl').read_bytes(),records)
        self.assertEqual({b['block_id']:b for b in read(out/'blocks.jsonl')},blocks)
        fixed=[c for c in read(out/'chunks.jsonl') if any(f.get('source_link_repair')for f in c.get('table_context',{}).get('cells',[]))]
        self.assertEqual(len(fixed),1);f=fixed[0]['table_context']['cells'][0]
        self.assertEqual(f['value'],'100');self.assertTrue(fixed[0]['review_required'])
        self.assertFalse(f['source_link_repair']['human_approved'])
        self.assertEqual(f['source_cell']['original_cell_source_span'],action['target_span'])
        self.assertEqual(check(out)['status'],'PASS')

    def test_changed_block_hash_rejected_without_output_mutation(self):
        out,plan,action,_=self.setup_case();before=(out/'chunks.jsonl').read_bytes()
        action['original_block_text_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'text changed'):self.apply(out,plan)
        self.assertEqual((out/'chunks.jsonl').read_bytes(),before)

    def test_different_pdf_rejected(self):
        out,plan,_,_=self.setup_case();plan['source_pdf_sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'different PDF'):self.apply(out,plan)

    def test_cross_block_header_is_rejected(self):
        out,plan,action,blocks=self.setup_case();clone=copy.deepcopy(next(iter(blocks.values())))
        clone['block_id']='other';write(out/'blocks.jsonl',[*blocks.values(),clone])
        action['replacement_chunk']['table_context']['cells'][0]['row_header_sources'][0]['source_span']['block_id']='other'
        with self.assertRaisesRegex(ValueError,'different block'):self.apply(out,plan)

    def test_header_reclassification_keeps_original_source(self):
        out,plan,action,blocks=self.setup_case();action['kind']='reclassify_header';action.pop('replacement_chunk')
        self.apply(out,plan)
        cs=read(out/'chunks.jsonl')
        self.assertFalse(any(f['value']=='100 extra'for c in cs for f in c['table_context']['cells']))
        fragments=[f for c in cs for f in c['table_context'].get('reviewed_header_fragments',[])]
        self.assertTrue(fragments);self.assertEqual(fragments[0]['text'],'100 extra')
        self.assertEqual({b['block_id']:b for b in read(out/'blocks.jsonl')},blocks)

    def test_continuation_does_not_fabricate_previous_page_source(self):
        r=record('table',json.dumps({'cells':[dict(rows=[0,1],columns=[0,2],text='원문 내용 '*40)]},ensure_ascii=False),[10,100,200,200],'table');r['pdf_page']=2
        cs,out=self.prepare([r]);c=next(c for c in cs if c.get('table_context'));f=c['table_context']['cells'][0]
        b=read(out/'blocks.jsonl')[0];sp=f['source_cell']['source_span']
        action=dict(kind='continuation',pdf_page=2,previous_pdf_page=1,target_span=sp,
          target_raw_text=f['value'],source_record=f['source_cell']['source_record'],
          original_block_text_sha256=hashlib.sha256(b['text'].encode()).hexdigest())
        plan=dict(plan_schema='reviewed-source-links/1',plan_id='test',source_pdf_sha256='a'*64,actions=[action])
        self.apply(out,plan)
        fixed=next(f for c in read(out/'chunks.jsonl')for f in c.get('table_context',{}).get('cells',[])if f.get('continuation_context'))
        self.assertFalse(fixed['row_header_sources']);self.assertEqual(fixed['header_status']['row']['status'],'unavailable')
        self.assertEqual(fixed['continuation_context']['previous_pdf_page'],1)
        for c in read(out/'chunks.jsonl'):
            if any(f.get('continuation_context')for f in c.get('table_context',{}).get('cells',[])):
                self.assertTrue(c['review_required'])
                self.assertFalse(any('table_source_layout_requires_review' in r['review_reasons']for r in c['block_reviews']))
        self.assertEqual(check(out)['status'],'PASS')

    def test_unicode_review_report_is_utf8(self):
        out,plan,_,_=self.setup_case()
        plan['plan_id']='검토 보고서'
        self.apply(out,plan)
        report=json.loads((out/'reviewed_table_repairs_report.json').read_text(encoding='utf-8'))
        self.assertEqual(report['plan_id'],plan['plan_id'])

    def test_plan_on_another_page_is_not_silently_applied(self):
        out,plan,action,_=self.setup_case();action['pdf_page']=9
        report=self.apply(out,plan)
        self.assertEqual(report['skipped_out_of_page_scope'],1)
        self.assertEqual(report['restored_linkage_cases'],0)


if __name__=='__main__':unittest.main()
