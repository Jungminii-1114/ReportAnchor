"""Table metadata is document/page independent and pointers resolve to raw input."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import prepare_search as search
from test_search_context import record, panel_table


def resolve(obj,pointer):
    for part in pointer.split('/')[1:]:
        part=part.replace('~1','/').replace('~0','~')
        obj=obj[int(part)] if isinstance(obj,list) else obj[part]
    return obj


class TableProvenance(unittest.TestCase):
    def prepare(self,records,page_count=12):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        root=Path(temp.name)/'input';root.mkdir();out=root.parent/'output'
        search.write(root/'source_records.jsonl',records)
        (root/'manifest.json').write_text(json.dumps(dict(doc_id='doc_test',
            version_sha256='a'*64,page_count=page_count,document_title='Other document')),encoding='utf-8')
        blocks=[]
        for r in records:
            loc=dict(type='pdf_page_bbox',pdf_page=r['pdf_page'],bbox=r['bbox'])
            b=copy.deepcopy(r);b.update(source_locator=loc,source_components=[dict(
                source_block_id=r['block_id'],role='primary',source_locator=loc)])
            if r.get('source_alternatives'):
                b['text']='[주 추출 결과]\n'+r['primary_text']+'\n\n'+'\n\n'.join(
                    '[추출 대안: '+a.get('extraction_method','')+'; '+a['block_id']+']\n'+a['text']
                    for a in r['source_alternatives'])
            blocks.append(b)
        search.write(root/'blocks.jsonl',blocks)
        report=search.prepare(root,out,max_chars=500)
        self.assertTrue(report['original_blocks_byte_identical'])
        return search.read(out/'chunks.jsonl'),out

    def test_other_pages_nested_tables_and_original_reference_resolution(self):
        rows=[]
        for page in (3,11):
            data={'items':[dict(type='table',**panel_table()),dict(type='table',**panel_table())]}
            r=record(f'table{page}',json.dumps(data,ensure_ascii=False),[10,100,200,200],'table')
            r['pdf_page']=page;rows.append(r)
            heading=record(f'heading{page}','1. 일반 예산',[15,65,120,78],review=True)
            heading['pdf_page']=page;rows.append(heading)
        chunks,out=self.prepare(rows)
        source={r['block_id']:r for r in rows}
        originals={r['block_id']:r for r in search.read(out/'original_blocks.jsonl')}
        projected={r['block_id']:r for r in search.read(out/'blocks.jsonl')}
        table_chunks=[c for c in chunks if 'table_context' in c]
        self.assertEqual(len({c['table_id'] for c in table_chunks}),4)
        for c in table_chunks:
            self.assertTrue(c['review_required'])
            self.assertEqual(c['table_context']['title'],'1. 일반 예산')
            self.assertEqual(c['text'],'\n'.join(projected[s['block_id']]['text'][s['start_char']:s['end_char']]
                                                  for s in c['source_spans']))
            for span in c['original_source_spans']:
                self.assertNotIn(':search_',span['block_id'])
                self.assertEqual(span['end_char'],len(originals[span['block_id']]['text']))
            for fact in c['table_context']['cells']:
                for ref in [fact['source_cell'],*fact['row_header_sources'],*fact['column_header_sources']]:
                    raw=json.loads(source[ref['original_block_id']]['primary_text'])
                    self.assertIsInstance(resolve(raw,ref['json_pointer']),dict)
                self.assertEqual(search.clean(resolve(raw,fact['source_cell']['json_pointer'])['text']),fact['value'])

    def test_alternative_points_to_its_own_json_not_primary(self):
        primary=panel_table();alternative=panel_table();alternative['cells'][11]['text']='999'
        r=record('table',json.dumps(primary),[10,100,200,200],'table',review=True)
        r['source_alternatives']=[dict(block_id='alternative',text=json.dumps(alternative))]
        chunks,_=self.prepare([r])
        c=next(c for c in chunks if '운영비: 999' in c['search_text'])
        ctx=c['table_context'];self.assertEqual(c['search_projection']['role'],'alternative')
        self.assertEqual(ctx['source_record']['alternative_index'],0)
        self.assertEqual(ctx['source_record']['alternative_block_id'],'alternative')
        self.assertEqual(ctx['table_id'],'table')
        ref=ctx['cells'][0]['source_cell']
        value=resolve(json.loads(r['source_alternatives'][0]['text']),ref['json_pointer'])
        self.assertEqual(value['text'],'999')
        self.assertTrue(c['review_required'])


if __name__=='__main__':unittest.main()
