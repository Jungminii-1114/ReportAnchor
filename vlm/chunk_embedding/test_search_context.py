"""Regression checks for scoped table labels, context and source preservation."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_search as search


def record(key, text, box, kind='text', review=False):
    return dict(block_id=key, doc_id='doc_test', version_sha256='a'*64,
                pdf_page=1, bbox=box, kind=kind, primary_text=text, text=text,
                review_required=review, review_reasons=['check'] if review else [],
                answer_policy='cite_with_uncertainty_do_not_resolve_conflicts' if review
                else 'use_as_unverified_source_with_citation', source_alternatives=[])


def panel_table():
    cells=[]
    for col,title in enumerate(['항 목','2024년','2025년','항 목','2024년','2025년']):
        cells.append(dict(rows=[0,1], columns=[col,col+1], header=True, text=title))
    for col,text in enumerate(['출연금','100','120','운영비','300','350']):
        cells.append(dict(rows=[1,2], columns=[col,col+1], header=False, text=text))
    return {'cells':cells}


class SearchContextTests(unittest.TestCase):
    def test_each_panel_uses_its_own_label(self):
        units=search.readable_units(panel_table())
        text='\n'.join(units)
        self.assertIn('운영비: 300',text)
        self.assertIn('출연금: 100',text)
        self.assertNotIn('출연금: 300',text)
        self.assertNotIn('출연금: 운영비',text)

    def test_vlm_explicit_sides_and_headers_are_preserved(self):
        obj={'items':[
            {'type':'table_header','side':'수입','cells':['항목','2024년','2025년']},
            {'type':'table_header','side':'지출','cells':['항목','2024년','2025년']},
            {'type':'table_row','side':'수입','cells':['운영비','100','120']},
            {'type':'table_row','side':'지출','cells':['운영비','300','350']}]}
        units=search.readable_units(obj)
        self.assertTrue(any('수입 / 2024년' in u and '운영비: 100' in u for u in units))
        self.assertTrue(any('지출 / 2024년' in u and '운영비: 300' in u for u in units))
        self.assertFalse(any('지출 / 2024년' in u and '운영비: 100' in u for u in units))

    def test_unmatched_vlm_header_does_not_bind_year(self):
        obj={'items':[
            {'type':'table_header','side':'수입','cells':['항목','2024년']},
            {'type':'table_row','side':'지출','cells':['운영비','350']}]}
        units=search.readable_units(obj)
        self.assertEqual(units[0].layout,'unbound_table_row')
        self.assertNotIn('2024년',str(units[0]))
        self.assertIn('350',str(units[0]))

    def test_row_range_cell_format_still_supported(self):
        obj={'items':[dict(row_range=c['rows'],column_range=c['columns'],
                          text=c['text'],is_header=c['header']) for c in panel_table()['cells']]}
        self.assertIn('운영비: 350','\n'.join(search.readable_units(obj)))

    def test_local_heading_and_unit_selected_without_other_column(self):
        table=record('table','{}',[10,100,200,200],'table')
        near=record('title','❍지출계획',[15,65,100,78])
        unit=record('unit','(단위 : 백만원)',[120,80,195,90])
        other=record('other','❍다른 표',[220,80,290,90])
        found=search.table_above_context(table,[table,near,unit,other])
        self.assertEqual(found['title'][0]['block_id'],'title')
        self.assertEqual(found['unit'][0]['block_id'],'unit')

    def test_context_not_borrowed_across_previous_table(self):
        table=record('table','{}',[10,100,200,200],'table')
        previous=record('previous','{}',[10,65,200,85],'table')
        unit=record('unit','(단위 : 억원)',[120,60,195,70])
        self.assertNotIn('unit',search.table_above_context(table,[table,previous,unit]))

    def test_split_repeats_context(self):
        unit=search.SearchUnit('지출 / 2025년\n(단위 : 백만원)',
                               '\n'.join(f'항목{i}: 300' for i in range(30)))
        pieces=search.paragraphs(unit,150)
        self.assertGreater(len(pieces),1)
        self.assertTrue(all('지출 / 2025년' in p and '(단위 : 백만원)' in p for p in pieces))

    def test_prepare_retains_raw_and_propagates_context_review(self):
        data=panel_table()
        data['cells'][11].update(bbox_pdf_pt=[110,120,125,134],
                                 source_ref='#/tables/0',source_cell_index=13)
        table=record('table',json.dumps(data,ensure_ascii=False),[10,100,200,200],'table')
        table['source_refs']=['#/tables/0']
        title=record('title','❍지출계획',[15,65,100,78])
        unit=record('unit','(단위 : 백만원)',[120,80,195,90],review=True)
        records=[table,title,unit]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'input';root.mkdir()
            out=Path(temp)/'output'
            raw=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records).encode()
            (root/'source_records.jsonl').write_bytes(raw)
            (root/'manifest.json').write_text(json.dumps(dict(doc_id='doc_test',
                version_sha256='a'*64,page_count=1,document_title='Test')),encoding='utf-8')
            blocks=[]
            for r in records:
                loc=dict(type='pdf_page_bbox',pdf_page=1,bbox=r['bbox'])
                b=copy.deepcopy(r);b.update(source_locator=loc,source_components=[dict(
                    source_block_id=r['block_id'],role='primary',source_locator=loc)])
                blocks.append(b)
            search.write(root/'blocks.jsonl',blocks)
            report=search.prepare(root,out)
            self.assertTrue(report['source_records_byte_identical'])
            self.assertEqual((out/'source_records.jsonl').read_bytes(),raw)
            chunks=[c for c in search.read(out/'chunks.jsonl') if 'table' in c['source_record_ids']]
            self.assertTrue(chunks)
            blocks_by_id={b['block_id']:b for b in search.read(out/'blocks.jsonl')}
            for c in chunks:
                self.assertTrue(c['review_required'])
                self.assertIn('unit',c['source_record_ids'])
                self.assertIn('title',c['source_record_ids'])
                self.assertEqual(c['search_projection']['table_context_record_ids']['unit'],'unit')
                self.assertIn('(단위 : 백만원)',c['search_text'])
                self.assertIn('❍지출계획',c['search_text'])
                ctx=c['table_context']
                self.assertEqual(c['table_id'],ctx['table_id'])
                self.assertEqual(ctx['source_record']['block_id'],'table')
                self.assertEqual(ctx['unit'],'백만원')
                self.assertEqual(ctx['title'],'❍지출계획')
                spans=c['source_spans']
                self.assertEqual(c['text'],'\n'.join(
                    blocks_by_id[s['block_id']]['text'][s['start_char']:s['end_char']] for s in spans))
            right=next(c for c in chunks if '운영비: 350' in c['search_text'])
            [cell]=right['table_context']['cells']
            self.assertEqual(cell['value'],'350')
            self.assertEqual(cell['row_header_path'],['운영비'])
            self.assertEqual(cell['column_header_path'],['2025년'])
            self.assertEqual(cell['source_cell']['json_pointer'],'/cells/11')
            self.assertEqual(cell['source_cell']['source_cell_index'],13)
            self.assertEqual(cell['source_cell']['bbox_pdf_pt'],[110,120,125,134])

    def test_table_facts_are_scoped_to_each_length_split(self):
        data={'cells':[dict(rows=[0,1],columns=[1,2],header=True,text='2025년')]}
        for row in range(1,21):
            data['cells'].extend([
                dict(rows=[row,row+1],columns=[0,1],text=f'항목 {row}'),
                dict(rows=[row,row+1],columns=[1,2],text=str(100+row)),
            ])
        [unit]=search.readable_units(data)
        table=record('table',json.dumps(data),[10,100,200,200],'table')
        pieces=search.paragraphs(unit,80)
        self.assertGreater(len(pieces),1)
        exported=[]
        for piece in pieces:
            ctx=search.projected_table_context(table,unit,piece,'primary','table',{})
            for cell in ctx['cells']:
                self.assertIn(f"{cell['row_header_path'][0]}: {cell['value']}",piece.splitlines())
                exported.append(cell['value'])
        self.assertEqual(exported,[str(n) for n in range(101,121)])


if __name__=='__main__':
    unittest.main()
