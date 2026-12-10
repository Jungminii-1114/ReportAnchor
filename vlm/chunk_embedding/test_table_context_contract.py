"""Exact cells, absent axes, nearby/header units and unchanged canonical source."""
import copy
import json
import unittest
import test_table_provenance as provenance
from test_search_context import record, panel_table
from table_context_contract import SCHEMA_VERSION
from check_table_context_contract import check


class TableContextContract(unittest.TestCase):
    prepare = provenance.TableProvenance.prepare
    def facts(self, records):
        chunks, out = self.prepare(records)
        from prepare_search import read
        blocks = {b['block_id']: b for b in read(out/'blocks.jsonl')}
        tables = [c for c in chunks if c.get('table_context')]
        for c in tables:
            ctx = c['table_context']
            self.assertEqual(ctx['schema_version'], SCHEMA_VERSION)
            self.assertEqual(c['text'], ''.join(blocks[s['block_id']]['text'][s['start_char']:s['end_char']]
                                               for s in c['source_spans']))
            for f in ctx['cells']:
                for key, vals, refs in [('value', [f['value']], [f['source_cell']]),
                                       ('row', f['row_header_path'], f['row_header_sources']),
                                       ('column', f['column_header_path'], f['column_header_sources'])]:
                    self.assertEqual(len(vals), len(refs))
                    for text, ref in zip(vals, refs):
                        sp = ref['source_span']; b = blocks[sp['block_id']]
                        self.assertEqual(text, b['text'][sp['start_char']:sp['end_char']])
                        self.assertNotIn(':search_', sp['block_id'])
            if 'unit_source' in ctx:
                src = ctx['unit_source']; b = blocks[src['block_id']]
                self.assertEqual(b['text'].count(src['text']), 1)
                self.assertIn(ctx['unit'], src['text'])
        return tables, blocks

    def table(self, data=None):
        return record('table', json.dumps(data or panel_table(), ensure_ascii=False), [10,100,200,200], 'table')

    def test_newline_quote_backslash_and_unicode_are_exact(self):
        data = panel_table(); data['cells'][11]['text'] = '첫 줄\n둘째 "문구" \\ 경로'
        cs, _ = self.facts([self.table(data)])
        f = next(f for c in cs for f in c['table_context']['cells'] if '첫 줄' in f['value'])
        self.assertIn('\\n', f['value']); self.assertIn('\\"', f['value'])
        self.assertEqual(f['display_value'], '첫 줄 둘째 "문구" \\ 경로')

    def test_multiline_headers_get_raw_paths_and_display_paths(self):
        data = panel_table(); data['cells'][5]['text'] = '2025년\n(B)'
        cs, _ = self.facts([self.table(data)])
        fs = [f for c in cs for f in c['table_context']['cells'] if f['value']=='350']
        self.assertEqual(fs[0]['column_header_path'], ['2025년\\n(B)'])
        self.assertEqual(fs[0]['display_column_header_path'], ['2025년 (B)'])

    def test_no_column_header_is_explicit_and_not_fabricated(self):
        data = {'cells':[dict(rows=[0,1], columns=[0,1], text='항목'),
                         dict(rows=[0,1], columns=[1,2], text='값')]}
        cs, _ = self.facts([self.table(data)])
        f = cs[0]['table_context']['cells'][0]
        self.assertEqual(f['column_header_sources'], [])
        self.assertEqual(f['header_status']['column']['status'], 'unavailable')
        self.assertIn('retained_layout', f['header_status']['column']['reason'])

    def test_merged_row_labels_are_both_anchored(self):
        data = {'cells':[
            dict(rows=[0,1], columns=[0,2], header=True, text='구 분'),
            dict(rows=[0,1], columns=[2,3], header=True, text='2025년'),
            dict(rows=[1,3], columns=[0,1], text='자체수입'),
            dict(rows=[1,2], columns=[1,2], text='정부수탁사업'),
            dict(rows=[2,3], columns=[1,2], text='일반수탁사업'),
            dict(rows=[1,2], columns=[2,3], text='27,329'),
            dict(rows=[2,3], columns=[2,3], text='195')]}
        cs, _ = self.facts([self.table(data)])
        fs = [f for c in cs for f in c['table_context']['cells'] if f['value']=='27,329']
        self.assertEqual(fs[0]['row_header_path'], ['자체수입','정부수탁사업'])
        self.assertEqual(len(fs[0]['row_header_sources']), 2)

    def test_header_unit_is_bound_without_an_external_note(self):
        data = panel_table(); data['cells'][4]['text'] = '2024년 (백만원)'
        cs, _ = self.facts([self.table(data)])
        self.assertTrue(all(c['table_context']['unit']=='백만원' for c in cs))

    def test_duplicate_header_unit_gets_unique_original_object(self):
        data = panel_table(); data['cells'][1]['text'] = '예산(백만원)'
        data['cells'][4]['text'] = '예산(백만원)'
        cs, _ = self.facts([self.table(data)])
        self.assertTrue(all(c['table_context']['unit_status']['status']=='anchored' for c in cs))

    def test_unit_below_table_and_review_propagation(self):
        note = record('unit',' (단위 : 백만원)\n',[20,205,180,215],review=True)
        cs, _ = self.facts([self.table(),note])
        self.assertTrue(all(c['table_context']['unit']=='백만원' for c in cs))
        self.assertTrue(all(c['review_required'] for c in cs))

    def test_neighbour_table_unit_not_inherited(self):
        note = record('unit','(단위 : 억원)',[20,60,180,68])
        previous = record('previous','', [10,70,200,90], 'table')
        # An empty separate table is retained as a geometry boundary.
        cs, _ = self.facts([self.table(),note,previous])
        self.assertTrue(all(c['table_context']['unit_status']['status']=='unavailable' for c in cs))

    def test_conflicting_units_are_not_resolved_arbitrarily(self):
        data = panel_table(); data['cells'][1]['text'] = '예산(억원)'
        note = record('unit','(단위 : 백만원)',[20,80,180,90])
        cs, _ = self.facts([self.table(data),note])
        self.assertTrue(all(c['table_context']['unit_status']['reason']=='conflicting_explicit_units' for c in cs))
        self.assertTrue(all('unit' not in c['table_context'] for c in cs))

    def test_body_amounts_do_not_establish_a_common_unit(self):
        data = panel_table(); data['cells'][11]['text'] = '350백만원'
        cs, _ = self.facts([self.table(data)])
        self.assertTrue(all('unit' not in c['table_context'] for c in cs))
        self.assertTrue(all(c['table_context']['unit_status']['reason']==
                            'only_cell_specific_inline_units_no_table_wide_unit_note' for c in cs))

    def test_body_percent_does_not_conflict_with_printed_table_unit(self):
        data = panel_table(); data['cells'][11]['text'] = '%'
        note = record('unit','(단위 : 백만원)',[20,80,180,90])
        cs, _ = self.facts([self.table(data),note])
        self.assertTrue(all(c['table_context'].get('unit')=='백만원' for c in cs))

    def test_unlabelled_body_unit_does_not_establish_a_table_unit(self):
        for text in ('%', '(백만원)', '백만원'):
            with self.subTest(text=text):
                data=panel_table(); data['cells'][11]['text']=text
                cs, _ = self.facts([self.table(data)])
                self.assertTrue(all(c['table_context']['unit_status']['status']=='unavailable' for c in cs))

    def test_explicit_unit_field_is_retained(self):
        data=panel_table(); data['unit']='백만원'
        cs, _ = self.facts([self.table(data)])
        self.assertTrue(all(c['table_context'].get('unit')=='백만원' for c in cs))

    def test_explicit_unit_context_is_retained(self):
        data={'items':[
            dict(type='context',context_type='unit',text='백만원'),
            dict(type='table_header',cells=['항목','2025년']),
            dict(type='table_row',cells=['운영비','350'])]}
        cs, _ = self.facts([self.table(data)])
        self.assertTrue(all(c['table_context'].get('unit')=='백만원' for c in cs))

    def test_column_span_keeps_original_merged_row_label_extent(self):
        data={'items':[
            dict(row=0,column=0,column_span=2,text='구분',is_header=True),
            dict(row=0,column=2,text='2024년',is_header=True),
            dict(row=0,column=3,text='2025년',is_header=True),
            dict(row=1,column=0,column_span=2,text='운영비'),
            dict(row=1,column=2,text='100'),dict(row=1,column=3,text='120')]}
        cs,_=self.facts([self.table(data)])
        fs=[f for c in cs for f in c['table_context']['cells']]
        self.assertEqual({f['display_value'] for f in fs},{'100','120'})
        self.assertTrue(all(f['row_header_path']==['운영비'] for f in fs))
        self.assertTrue(all(f['row_header_sources'][0]['column_range']==[0,2] for f in fs))

    def test_flat_index_aliases_keep_one_based_source_grid_and_unit(self):
        data={'items':[dict(type='context',role='unit',text='백만원')]+[
            dict(row_index=1,column_index=i,text=t,is_header=True)
            for i,t in enumerate(['항목','2024년','2025년'],1)]+[
            dict(row_index=2,column_index=i,text=t)
            for i,t in enumerate(['운영비','100','120'],1)]}
        cs,_=self.facts([self.table(data)])
        fs=[f for c in cs for f in c['table_context']['cells']]
        self.assertEqual({f['display_value'] for f in fs},{'100','120'})
        self.assertTrue(all(f['row_header_path']==['운영비'] for f in fs))
        self.assertTrue(all(f['source_cell']['row_range']==[2,3] for f in fs))
        self.assertTrue(all(c['table_context']['unit']=='백만원' for c in cs))

    def test_nested_index_rows_have_exact_cell_and_header_pointers(self):
        data={'items':[
            dict(row_index=1,cells=[dict(col_index=i,text=t,is_header=True)
                 for i,t in enumerate(['항목','2025년'],1)]),
            dict(row_index=2,cells=[dict(col_index=i,text=t)
                 for i,t in enumerate(['운영비','120'],1)])]}
        cs,_=self.facts([self.table(data)])
        f=cs[0]['table_context']['cells'][0]
        self.assertEqual(f['value'],'120')
        self.assertEqual(f['source_cell']['json_pointer'],'/items/1/cells/1')
        self.assertEqual(f['row_header_path'],['운영비'])
        self.assertEqual(f['column_header_path'],['2025년'])

    def test_marked_merged_row_header_is_not_discarded(self):
        data={'cells':[
            dict(rows=[0,2],columns=[0,1],header=True,text='직급별 인원'),
            dict(rows=[0,1],columns=[1,2],header=True,text='연구직'),
            dict(rows=[1,2],columns=[1,2],text='208')]}
        cs,_=self.facts([self.table(data)])
        f=cs[0]['table_context']['cells'][0]
        self.assertEqual(f['row_header_path'],['직급별 인원'])
        self.assertEqual(f['column_header_path'],['연구직'])

    def test_unmarked_complete_year_header_band_is_bound_to_originals(self):
        data={'cells':[
            dict(rows=[r,r+1],columns=[c,c+1],header=False,text=t)
            for r,row in enumerate([['구 분',"'24예산 (A)","'25예산 (B)",'증감'],
                                    ['차입금 상환','400','400','-']])
            for c,t in enumerate(row)]}
        cs,_=self.facts([self.table(data)])
        fs=[f for c in cs for f in c['table_context']['cells']]
        self.assertEqual({tuple(f['column_header_path']) for f in fs},
                         {("'24예산 (A)",),("'25예산 (B)",),('증감',)})
        self.assertTrue(all(f['row_header_path']==['차입금 상환'] for f in fs))

    def test_recovered_year_header_band_also_retains_its_unit(self):
        data={'cells':[
            dict(rows=[r,r+1],columns=[c,c+1],header=False,text=t)
            for r,row in enumerate([['구분','2024년(백만원)','2025년(백만원)'],
                                    ['운영비','100','120']]) for c,t in enumerate(row)]}
        cs,_=self.facts([self.table(data)])
        self.assertTrue(all(c['table_context'].get('unit')=='백만원' for c in cs))

    def test_numeric_cell_crossing_leaf_headers_requires_source_grid_review(self):
        data={'cells':[
            dict(rows=[0,1],columns=[0,1],header=True,text='항목'),
            dict(rows=[0,1],columns=[1,2],header=True,text='2024년'),
            dict(rows=[0,1],columns=[2,3],header=True,text='2025년'),
            dict(rows=[1,2],columns=[0,1],text='운영비'),
            dict(rows=[1,2],columns=[1,3],text='120')]}
        cs,_=self.facts([self.table(data)])
        f=cs[0]['table_context']['cells'][0]
        self.assertEqual(f['header_status']['column']['status'],'unresolved')
        self.assertTrue(cs[0]['review_required'])
        self.assertEqual(cs[0]['table_context']['structure_issues'][0]['code'],
                         'numeric_body_span_crosses_header_columns')

    def test_grid_context_is_searchable_but_not_an_unlabelled_value_cell(self):
        data={'items':[dict(type='context',row=0,column=0,column_span=6,text='표 설명')]+
              [dict(type='table_cell',**c) for c in panel_table()['cells']]}
        chunks,out=self.prepare([self.table(data)])
        self.assertTrue(any('표 설명' in c['search_text'] for c in chunks))
        self.assertFalse(any(f['display_value']=='표 설명' for c in chunks
                             for f in c.get('table_context',{}).get('cells',[])))

    def test_form_project_caption_is_not_a_vertical_column_header(self):
        data={'cells':[
            dict(rows=[0,1],columns=[0,1],header=True,text='과제명'),
            dict(rows=[0,1],columns=[1,6],header=True,text='연구 과제'),
            dict(rows=[1,2],columns=[0,1],text='구분'),
            dict(rows=[1,2],columns=[1,2],header=True,text='연구책임자'),
            dict(rows=[1,2],columns=[2,3],text='홍길동'),
            dict(rows=[1,2],columns=[3,4],header=True,text='사업기간'),
            dict(rows=[1,2],columns=[4,6],text='2025년')]}
        cs,_=self.facts([self.table(data)])
        f=next(f for c in cs for f in c['table_context']['cells'] if f['value']=='홍길동')
        self.assertIn('연구책임자',f['row_header_path'])
        self.assertEqual(f['column_header_sources'],[])
        self.assertEqual(f['header_status']['column']['reason'],'retained_key_value_form_has_no_column_header_axis')

    def test_form_metadata_values_marked_as_headers_are_not_lost(self):
        data={'items':[
            dict(row=0,column=0,column_span=2,text='사업명',header=True),
            dict(row=0,column=2,column_span=4,text='연구 과제',header=True)]+[
            dict(row=1,column=i,text=t,header=True)
            for i,t in enumerate(['구분','연구비',"'24년",'100백만원',"'25년",'120백만원'])]}
        cs,_=self.facts([self.table(data)])
        fs=[f for c in cs for f in c['table_context']['cells']]
        self.assertTrue({'100백만원','120백만원'} <= {f['value'] for f in fs})
        self.assertTrue(all(not f['column_header_sources'] for f in fs))

    def test_continuation_form_retained_key_is_still_linked(self):
        data={'cells':[
            dict(rows=[0,1],columns=[0,1],header=True,text='과제명'),
            dict(rows=[0,1],columns=[1,4],header=True,text='연구 과제'),
            dict(rows=[1,2],columns=[1,2],text='정량'),
            dict(rows=[1,2],columns=[2,4],text='연구보고서 내용 '*25)]}
        cs,_=self.facts([self.table(data)])
        f=cs[0]['table_context']['cells'][0]
        self.assertEqual(f['row_header_path'],['정량'])
        self.assertNotIn('정량',{g['display_value']for c in cs for g in c['table_context']['cells']})

    def test_form_missing_row_key_is_unresolved_and_reviewed(self):
        data={'cells':[
            dict(rows=[0,1],columns=[0,1],header=True,text='과제명'),
            dict(rows=[0,1],columns=[1,4],header=True,text='연구 과제'),
            dict(rows=[1,2],columns=[1,4],text='연구보고서 내용 '*25)]}
        cs,_=self.facts([self.table(data)])
        f=cs[0]['table_context']['cells'][0]
        self.assertEqual(f['header_status']['row']['status'],'unresolved')
        self.assertTrue(cs[0]['review_required'])

    def test_form_amount_is_never_used_as_a_key(self):
        data={'items':[
            dict(row=0,column=0,text='사업명',header=True),
            dict(row=0,column=1,column_span=5,text='연구 과제',header=True),
            dict(row=1,column=0,column_span=2,text='구분'),
            dict(row=1,column=2,text='연구비'),
            dict(row=1,column=3,text="'24년"),
            dict(row=1,column=4,text='2,579백만원'),
            dict(row=1,column=5,text="'25년 2,579백만원")]}
        cs,_=self.facts([self.table(data)])
        fs=[f for c in cs for f in c['table_context']['cells']]
        self.assertIn('2,579백만원',{f['value']for f in fs})
        self.assertFalse(any('2,579백만원' in f['row_header_path'] for f in fs))

    def test_mixed_header_units_stay_unresolved(self):
        data=panel_table()
        data['cells'][1]['text']='인원(명)'; data['cells'][2]['text']='비율(%)'
        cs, _ = self.facts([self.table(data)])
        self.assertTrue(all(c['table_context']['unit_status']['reason']=='conflicting_explicit_units' for c in cs))

    def test_explicit_array_header_unit_and_side_are_anchored(self):
        data = {'items':[
            dict(type='table_header',side='지출',cells=['항목','2025년 (백만원)']),
            dict(type='table_row',side='지출',cells=['운영비','350'])]}
        cs, _ = self.facts([self.table(data)])
        f = cs[0]['table_context']['cells'][0]
        self.assertEqual(f['column_header_path'], ['지출','2025년 (백만원)'])
        self.assertEqual(cs[0]['table_context']['unit'], '백만원')

    def test_unicode_escaped_unit_does_not_claim_legacy_rag_can_read_it(self):
        data = panel_table(); data['cells'][1]['text'] = '예산(백만원)'
        r = self.table(data); r['primary_text'] = r['text'] = json.dumps(data, ensure_ascii=True)
        cs, _ = self.facts([r])
        self.assertTrue(all(c['table_context']['unit_status']['reason']=='unit_only_json_escaped_no_literal_label' for c in cs))
        self.assertTrue(all('unit_source' not in c['table_context'] for c in cs))

    def test_split_label_header_does_not_emit_row_name_as_data(self):
        data={'cells':[
            dict(rows=[0,2],columns=[0,1],header=True,text='구'),
            dict(rows=[0,2],columns=[1,2],header=True,text='분'),
            dict(rows=[0,1],columns=[2,4],header=True,text='예산(백만원)'),
            dict(rows=[1,2],columns=[2,3],header=True,text="'24년"),
            dict(rows=[1,2],columns=[3,4],header=True,text="'25년"),
            dict(rows=[2,3],columns=[0,2],text='경상운영비'),
            dict(rows=[2,3],columns=[2,3],text='4,532'),
            dict(rows=[2,3],columns=[3,4],text='4,566')]}
        cs,_=self.facts([self.table(data)])
        facts=[f for c in cs for f in c['table_context']['cells']]
        self.assertNotIn('경상운영비',[f['display_value']for f in facts])
        self.assertTrue(all(f['row_header_path']==['경상운영비']for f in facts))

    def test_uncovered_numeric_table_columns_are_structural_not_absent_headers(self):
        data=panel_table()
        data['cells'].append(dict(rows=[1,2],columns=[6,7],text='설명 조각'))
        r=self.table(data)
        cs,_=self.facts([r])
        target=next((c,f)for c in cs for f in c['table_context']['cells']if f['display_value']=='설명 조각')
        c,f=target
        self.assertEqual(f['header_status']['column']['status'],'unresolved')
        self.assertEqual(f['structure_status']['status'],'review_required')
        self.assertEqual(c['table_context']['structure_issues'][0]['uncovered_columns'],[6])
        self.assertTrue(c['review_required'])
        self.assertTrue(any('table_source_layout_requires_review' in review['review_reasons'] for review in c['block_reviews']))
        self.assertFalse(f['column_header_sources'])

    def test_alternative_escape_ranges_do_not_point_to_primary(self):
        r = self.table(); alt = panel_table(); alt['cells'][11]['text']='대안\n350'
        r['source_alternatives']=[dict(block_id='alternative',text=json.dumps(alt,ensure_ascii=False))]
        cs, _ = self.facts([r])
        f = next(f for c in cs for f in c['table_context']['cells'] if f['display_value']=='대안 350')
        self.assertEqual(f['value'], '대안\\n350')
        self.assertEqual(f['source_cell']['source_record']['alternative_index'], 0)

    def test_checker_rejects_header_from_another_exact_original_block(self):
        from prepare_search import read, write
        chunks,out=self.prepare([self.table()])
        check(out)
        target=next(f for c in chunks if c.get('table_context') for f in c['table_context']['cells'] if f['row_header_sources'])
        ref=target['row_header_sources'][0]
        span=ref['source_span']
        blocks=read(out/'blocks.jsonl')
        clone=copy.deepcopy(next(b for b in blocks if b['block_id']==span['block_id']))
        clone['block_id']='different_original_block'
        write(out/'blocks.jsonl',blocks+[clone])
        span['block_id']=clone['block_id']
        write(out/'chunks.jsonl',chunks)
        with self.assertRaisesRegex(ValueError,'same original block'):
            check(out)

    def test_checker_rejects_missing_header_reason(self):
        from prepare_search import write
        data={'cells':[dict(rows=[0,1],columns=[0,1],text='항목'),
                       dict(rows=[0,1],columns=[1,2],text='값')]}
        chunks,out=self.prepare([self.table(data)])
        check(out)
        chunks[0]['table_context']['cells'][0]['header_status']['column'].pop('reason')
        write(out/'chunks.jsonl',chunks)
        with self.assertRaisesRegex(ValueError,'Missing header status or reason'):
            check(out)


if __name__ == '__main__':
    unittest.main()
