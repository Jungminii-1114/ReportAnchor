import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from extraction_audit import audit_extraction

class SplitCellAudit(unittest.TestCase):
    def setup_cells(self):
        context=[dict(source_ref=f'#/tables/0/cells/{i}',text=t,row_range=[i,i+1],
                      column_range=[1,2],bbox_pdf_pt=[1,i*10,10,i*10+9])
                 for i,t in enumerate(['638','69,082','△203'])]
        items=[dict(type='table_cell',source_ref='#/tables/0',source_cell_index=i,
                    part_id='part001',rows=[i,i+1],columns=[1,2],text=t,
                    bbox_pdf_pt=[1,i*10,10,i*10+9])
               for i,t in enumerate(['638','69,082','△203'])]
        return {'kind':'table','items':items,'relationships':[],'issues':[]},context
    def flags(self,e,c):return audit_extraction(e,c,{'kind':'table'})['flags']
    def test_matching_slots_not_flagged(self):
        e,c=self.setup_cells();self.assertEqual(self.flags(e,c),[])
    def test_blank_and_shift_are_detected_even_if_value_occurs_elsewhere(self):
        e,c=self.setup_cells();e['items'][0]['text']='';e['items'][1]['text']='638'
        before=copy.deepcopy((e,c));flags=self.flags(e,c)
        self.assertEqual([x['code'] for x in flags],[
            'split_cell_nonempty_source_returned_blank_requires_review',
            'split_cell_content_disagreement_requires_review'])
        self.assertEqual(flags[1]['source_cell_index'],1)
        self.assertEqual(flags[1]['source_text_unverified'],'69,082')
        self.assertEqual((e,c),before)
    def test_signed_numeric_difference_not_ignored(self):
        e,c=self.setup_cells();e['items'][2]['text']='203'
        self.assertEqual(len(self.flags(e,c)),1)
    def test_whitespace_and_dash_glyphs_are_not_disagreements(self):
        e,c=self.setup_cells();e['items'][0]['text']='6 38';c[1]['text']='−';e['items'][1]['text']='–'
        self.assertEqual(self.flags(e,c),[])
    def test_wrong_source_or_geometry_not_matched_by_value(self):
        e,c=self.setup_cells();e['items'][0]['rows']=[9,10]
        self.assertEqual(self.flags(e,c)[0]['code'],'split_cell_source_mapping_unavailable_requires_review')
    def test_wrong_ocr_does_not_replace_model_text(self):
        e,c=self.setup_cells();c[0]['text']='63B'
        self.assertTrue(self.flags(e,c));self.assertEqual(e['items'][0]['text'],'638')
    def test_blank_source_with_new_model_value_requires_review(self):
        e,c=self.setup_cells();c[0]['text']=''
        self.assertEqual(self.flags(e,c)[0]['code'],'split_cell_content_disagreement_requires_review')
    def test_unsplit_items_and_unrelated_context_not_paired(self):
        e,c=self.setup_cells()
        for x in e['items']:x.pop('part_id')
        c[0]['text']='incorrect'
        self.assertEqual(self.flags(e,c),[])
    def test_null_output_with_nonempty_source_requires_review(self):
        e,c=self.setup_cells();e['items'][0]['text']=None
        self.assertEqual(self.flags(e,c)[0]['code'],'split_cell_nonempty_source_returned_blank_requires_review')

if __name__=='__main__':unittest.main()
