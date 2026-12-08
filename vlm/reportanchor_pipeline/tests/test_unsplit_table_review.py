import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from extraction_audit import audit_extraction

class UnsplitReview(unittest.TestCase):
    def audit(self,text,result,**kw):
        source=dict(source_ref='#/tables/0/cells/2',row_range=[1,2],column_range=[2,3],
                    bbox_pdf_pt=[0,0,50,20],text=text)
        region=dict(kind='table',source_refs=['#/tables/0']);region.update(kw)
        return audit_extraction(result,[source],region)
    def table(self,text):return dict(kind='table',items=[{'type':'table','cells':[{'text':text}]}],issues=[],relationships=[])
    def test_negation_ordinals_and_short_word_changes_require_review(self):
        for a,b in [('반영할 수 있는 평가체계','반영할 수 없는 평가체계'),
                    ('제5차 성과평가 기본계획','제2차 성과평가 기본계획'),
                    ('질적 지표 중심의 점검','정적 지표 중심의 점검'),
                    ('정책 및 투자현황','정책 및 투자환경')]:
            result=self.audit(a,self.table(b))
            self.assertTrue(any(x['code']=='table_source_cell_text_not_retained_requires_review' for x in result['flags']))
    def test_notes_ids_and_relationships_cannot_hide_missing_text(self):
        e=self.table('잘못된 본문');e['items'][0]['id']='질적 지표';e['issues']=['질적 지표']
        e['relationships']=[{'text':'질적 지표'}]
        self.assertTrue(self.audit('질적 지표',e)['flags'])
    def test_layout_bullets_whitespace_and_dot_variants_are_ignored(self):
        result=self.audit('∙ 정책･전략 연구',self.table('• 정책·전략\n연구'))
        self.assertFalse(any(x['code'].startswith('table_source_') for x in result['flags']))
    def test_wrong_source_never_overwrites_correct_model(self):
        e=self.table('반영할 수 있는');before=copy.deepcopy(e)
        self.audit('반영할 수 없는',e);self.assertEqual(e,before)
    def test_other_table_and_outside_notes_not_compared(self):
        e=self.table('값');result=self.audit('다른 표 문구',e,source_refs=['#/tables/1'])
        self.assertFalse(any(x['code'].startswith('table_source_') for x in result['flags']))
    def test_source_boundary_evidence_propagates_even_when_text_matches(self):
        a=self.audit('값',self.table('값'),table_source_boundary_review=[{'source_cell_index':2}])
        self.assertTrue(any(x['code']=='table_source_cell_boundary_requires_review' for x in a['flags']))
    def test_primitive_row_cells_are_visible_content(self):
        e=dict(items=[{'type':'table_row','cells':['질적 지표','점검']}],issues=[],relationships=[])
        self.assertFalse(any(x['code'].startswith('table_source_') for x in self.audit('질적 지표',e)['flags']))

if __name__=='__main__':unittest.main()
