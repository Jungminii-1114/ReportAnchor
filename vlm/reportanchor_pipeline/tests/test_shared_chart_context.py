import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_original_source_spans import record,original,search

class SharedChartContext(unittest.TestCase):
    def records(self):
        note=record('note','총 100명 응답 / 조사기간 2020.1.1~2020.1.5','text');note['bbox']=[10,60,430,75]
        chart=record('chart',json.dumps({'items':[{'id':'value','text':'Employment 25%'}],'relationships':[]},ensure_ascii=False),'diagram');chart['bbox']=[20,240,420,330]
        return [note,chart]
    def prepare(self,rs):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);root=Path(tmp.name)/'input';root.mkdir();out=root.parent/'search'
        search.write(root/'source_records.jsonl',rs);search.write(root/'blocks.jsonl',[original(r) for r in rs])
        (root/'manifest.json').write_text(json.dumps({'doc_id':'sample','version_sha256':'a'*64,'page_count':3,'document_title':'Fixture'}))
        search.prepare(root,out,max_chars=500)
        return search.read(out/'chunks.jsonl'),{b['block_id']:b for b in search.read(out/'blocks.jsonl')}
    def test_note_is_mapped_without_changing_canonical_text(self):
        rs=self.records();cs,blocks=self.prepare(rs);cs=[c for c in cs if 'chart_context' in c]
        self.assertTrue(cs)
        for c in cs:
            self.assertIn('총 100명 응답',c['search_text']);note=c['chart_context']['shared_notes'][0]
            span=note['source_span'];self.assertEqual(blocks[span['block_id']]['text'][span['start_char']:span['end_char']],note['text'])
            self.assertEqual(len(c['source_spans']),1)
            s=c['source_spans'][0];self.assertEqual(c['text'],blocks[s['block_id']]['text'][s['start_char']:s['end_char']])
    def test_other_page_and_narrow_note_are_not_linked(self):
        for mode in ['page','width']:
            rs=self.records()
            if mode=='page':rs[0]['pdf_page']=2
            else:rs[0]['bbox'][2]=100
            self.assertFalse(search.chart_common_context(rs[1],rs))
    def test_later_survey_scope_blocks_inheritance(self):
        rs=self.records();later=record('later','별도 조사 50명 응답','text');later['bbox']=[10,180,430,195];rs.append(later)
        # With one chart the later note is the closest eligible source scope.
        self.assertEqual(search.chart_common_context(rs[1],rs)[0]['block_id'],'later')
    def test_table_does_not_gain_chart_context(self):
        rs=self.records();rs[1]['kind']='table';self.assertEqual(search.chart_common_context(rs[1],rs),[])

if __name__=='__main__':unittest.main()
