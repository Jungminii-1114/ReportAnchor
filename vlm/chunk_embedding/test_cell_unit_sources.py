"""Per-cell units: mixed columns, exact source applicability and safe absence."""
import json
from pathlib import Path
import unittest
import test_table_context_contract as contract_tests
from test_search_context import record
from prepare_search import read,write
from check_table_context_contract import check


def grid(headers,values,row='항목 A'):
    cells=[dict(rows=[0,1],columns=[i,i+1],header=True,text=s)for i,s in enumerate(['구분',*headers])]
    cells += [dict(rows=[1,2],columns=[i,i+1],header=False,text=s)for i,s in enumerate([row,*values])]
    return {'cells':cells}


class CellUnitSources(unittest.TestCase):
    def facts(self,data,note=None):
        helper=contract_tests.TableContextContract();self.addCleanup(helper.doCleanups)
        records=[helper.table(data)]
        if note:records.append(record('unit',note,[20,80,180,90]))
        cs,bs=helper.facts(records)
        fs={f['display_value']:f for c in cs for f in c['table_context']['cells']}
        for f in fs.values():
            self.assertIn(f['unit_status']['status'],{'anchored','unavailable','unresolved'})
            if f['unit_status']['status']=='anchored':
                src=f['unit_source'];sp=src['source_span'];text=bs[sp['block_id']]['text']
                self.assertEqual(src['text'],text[sp['start_char']:sp['end_char']])
                self.assertEqual(text.count(src['text']),1)
                self.assertIn(f['unit'],src['text'])
        return fs,cs,bs

    def test_people_and_percent_headers_override_monetary_default(self):
        fs,_,_=self.facts(grid(['인원(명)','비율(%)'],['14','25%']), '(단위 : 백만원)')
        self.assertEqual(fs['14']['unit'],'명');self.assertEqual(fs['25%']['unit'],'%')
        self.assertTrue(all(f['unit_scope']=='column_header'for f in fs.values()))

    def test_monetary_note_applies_to_amount_and_difference_not_percent(self):
        fs,_,_=self.facts(grid(['2024년 예산','2025년 예산','(B-A)','%'],['100','120','20','20.0']), '(단위 : 백만원)')
        for v in ['100','120','20']:
            self.assertEqual(fs[v]['unit'],'백만원');self.assertEqual(fs[v]['unit_scope'],'table_note')
        self.assertEqual(fs['20.0']['unit'],'%');self.assertEqual(fs['20.0']['unit_scope'],'column_header')

    def test_literal_suffix_is_cell_local(self):
        fs,cs,_=self.facts(grid(['2024년','2025년'],['100백만원','120']))
        self.assertEqual(fs['100백만원']['unit'],'백만원');self.assertEqual(fs['100백만원']['unit_scope'],'cell_literal')
        self.assertNotIn('unit',fs['120']);self.assertTrue(all('unit'not in c['table_context']for c in cs))

    def test_row_header_can_supply_unit(self):
        fs,_,_=self.facts(grid(['2025년'],['120'],row='운영비(백만원)'))
        self.assertEqual(fs['120']['unit'],'백만원');self.assertEqual(fs['120']['unit_scope'],'row_header')

    def test_header_and_literal_conflict_is_not_silently_resolved(self):
        fs,_,_=self.facts(grid(['인원(명)'],['25%']))
        self.assertNotIn('unit',fs['25%'])
        self.assertEqual(fs['25%']['unit_status'],{'status':'unresolved','reason':'cell_literal_unit_conflicts_with_header'})

    def test_merged_parent_header_unit_applies_to_both_children(self):
        data={'cells':[
          dict(rows=[0,2],columns=[0,1],header=True,text='구분'),
          dict(rows=[0,1],columns=[1,3],header=True,text='예산(백만원)'),
          dict(rows=[1,2],columns=[1,2],header=True,text='2024년'),
          dict(rows=[1,2],columns=[2,3],header=True,text='2025년'),
          dict(rows=[2,3],columns=[0,1],text='운영비'),
          dict(rows=[2,3],columns=[1,2],text='100'),dict(rows=[2,3],columns=[2,3],text='120')]}
        fs,_,_=self.facts(data)
        self.assertEqual({f['unit']for f in fs.values()},{'백만원'})
        self.assertTrue(all(f['unit_scope']=='column_header'for f in fs.values()))

    def test_compound_table_note_is_not_an_atomic_cell_unit(self):
        fs,_,_=self.facts(grid(['2024년','2025년'],['100','120']), '(단위 : 명, %)')
        self.assertTrue(all('unit'not in f for f in fs.values()))

    def test_duplicate_header_strings_have_unique_exact_sources(self):
        fs,_,_=self.facts(grid(['예산(백만원)','예산(백만원)'],['100','120']))
        self.assertTrue(all(f['unit']=='백만원'for f in fs.values()))
        self.assertNotEqual(fs['100']['unit_source']['source_span'],fs['120']['unit_source']['source_span'])

    def test_multiline_header_keeps_json_escape_exact(self):
        fs,_,_=self.facts(grid(['인원\n(명)'],['14']))
        self.assertEqual(fs['14']['unit'],'명')
        self.assertIn('\\n',fs['14']['unit_source']['text'])

    def test_textual_values_do_not_inherit_a_numeric_table_unit(self):
        fs,_,_=self.facts(grid(['설명'],['수행 예정']), '(단위 : 백만원)')
        self.assertNotIn('unit',fs['수행 예정'])

    def test_other_table_unit_is_not_borrowed(self):
        helper=contract_tests.TableContextContract();self.addCleanup(helper.doCleanups)
        data=grid(['2025년'],['120']);t=helper.table(data)
        previous=record('previous','',[10,70,200,90],'table')
        note=record('unit','(단위 : 억원)',[20,60,180,68])
        cs,_=helper.facts([t,previous,note])
        self.assertTrue(all('unit'not in f for c in cs for f in c['table_context']['cells']))

    def test_checker_rejects_cell_unit_borrowed_from_another_axis(self):
        helper=contract_tests.TableContextContract();self.addCleanup(helper.doCleanups)
        cs,out=helper.prepare([helper.table(grid(['인원(명)','비율(%)'],['14','25%']))])
        fs=[f for c in cs for f in c['table_context']['cells']]
        person=next(f for f in fs if f['display_value']=='14');percentage=next(f for f in fs if f['display_value']=='25%')
        person['unit_source']=percentage['unit_source'];person['unit']='%'
        write(out/'chunks.jsonl',cs)
        with self.assertRaisesRegex(ValueError,'own axis headers'):check(out)

    def test_enclosing_metadata_cannot_supply_another_columns_unit(self):
        helper=contract_tests.TableContextContract();self.addCleanup(helper.doCleanups)
        cs,out=helper.prepare([helper.table(grid(['인원(명)','비율(%)'],['14','25%']))])
        person=next(f for c in cs for f in c['table_context']['cells']if f['display_value']=='14')
        blocks=read(out/'blocks.jsonl');block=blocks[0]
        person['unit_source']=dict(block_id=block['block_id'],text=block['text'],
            source_span=dict(block_id=block['block_id'],pdf_page=block['pdf_page'],start_char=0,
                end_char=len(block['text']),source_locator=block['source_locator']))
        person['unit']='%'
        write(out/'chunks.jsonl',cs)
        with self.assertRaisesRegex(ValueError,'own axis headers'):check(out)


if __name__=='__main__':unittest.main()
