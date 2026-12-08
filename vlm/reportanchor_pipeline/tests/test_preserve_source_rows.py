import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import table_structure as structure
from selection_policy import merge_contained_mixed_visuals


def data(rows,cols):
    return {'num_rows':rows,'num_cols':cols,'table_cells':[
        {'start_row_offset_idx':r,'end_row_offset_idx':r+1,'start_col_offset_idx':c,
         'end_col_offset_idx':c+1,'column_header':r==0,'text':f'{r}:{c}'}
        for r in range(rows) for c in range(cols)]}

class SourceRows(unittest.TestCase):
    def prepare(self,original,candidate,reuse=True):
        obj={'self_ref':'#/tables/0','data':original,'prov':[{'page_no':1,'bbox':
             {'l':0,'t':0,'r':200,'b':200,'coord_origin':'TOPLEFT'}}]}
        page=SimpleNamespace(number=0,rect=SimpleNamespace(height=250),
             find_tables=lambda **kw:SimpleNamespace(tables=[SimpleNamespace(bbox=[0,0,200,200])]))
        with patch.object(structure,'_reconstruct',return_value=candidate),patch.object(structure,'audit_source_table',return_value={'reuse_candidate':reuse}):
            return structure.prepare_tables({'tables':[obj]},page)[0]
    def test_existing_rows_and_columns_are_not_coarsened(self):
        for candidate in [data(2,3),data(4,2)]:
            original=data(4,3);before=copy.deepcopy(original);check=self.prepare(original,candidate)
            self.assertEqual(check['status'],'original_preserved_unverified')
            self.assertIsNone(check['corrected_data']);self.assertEqual(original,before)
    def test_original_preservation_does_not_bypass_source_audit(self):
        check=self.prepare(data(4,3),data(2,3),False)
        region={'kind':'table','source_refs':['#/tables/0'],'evidence':{},'decision':'parser_only','reason':[]}
        structure.apply_table_routing({'regions':[region]},[check])
        self.assertEqual(region['decision'],'review_required')
    def test_finer_grid_can_still_be_an_unverified_alternative(self):
        check=self.prepare(data(2,3),data(4,3))
        self.assertEqual(check['status'],'reconstructed_unverified')
        self.assertEqual(check['corrected_data']['num_rows'],4)

class VisualDedup(unittest.TestCase):
    def regions(self):
        return [{'region_id':'full','kind':'mixed_visual_recovery','decision':'review_required',
                 'target_bbox':[10,10,400,500],'input_bbox':[5,5,405,505],'reason':[],'evidence':{}},
                {'region_id':'panel','kind':'visual_numeric_panel','decision':'vlm_candidate',
                 'target_bbox':[30,40,200,250],'input_bbox':[25,35,205,255],'reason':[],'evidence':{}}]
    def test_full_image_retires_duplicate_panel_but_keeps_trace(self):
        r=self.regions();merge_contained_mixed_visuals(r)
        self.assertEqual(r[1]['decision'],'merged_into_parent')
        self.assertEqual(r[1]['merged_into_region_id'],'full');self.assertEqual(len(r),2)
    def test_partial_overlap_masks_and_tables_are_kept(self):
        for mode in ['overlap','mask','table']:
            r=self.regions()
            if mode=='overlap':r[1]['input_bbox'][2]=450
            if mode=='mask':r[0]['context_masks']=[{'bbox':[30,40,100,120]}]
            if mode=='table':r[1]['kind']='table'
            merge_contained_mixed_visuals(r);self.assertEqual(r[1]['decision'],'vlm_candidate')

if __name__=='__main__':unittest.main()
