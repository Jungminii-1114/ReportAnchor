import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import pymupdf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from table_structure import _proves_wrapped_cells


def cell(text,box,r0,r1,c0,c1):
    return dict(text=text,bbox=dict(zip(('l','t','r','b'),box),coord_origin='TOPLEFT'),
                start_row_offset_idx=r0,end_row_offset_idx=r1,
                start_col_offset_idx=c0,end_col_offset_idx=c1,column_header=False)


class WrappedSourceCells(unittest.TestCase):
    def fixture(self):
        original={'num_rows':2,'num_cols':2,'table_cells':[
            cell('지원',[3,3,17,8],0,1,0,1),cell('대상',[3,12,17,17],1,2,0,1),
            cell('구축 목표',[23,3,47,8],0,1,1,2),cell('중간1 수준',[23,12,47,17],1,2,1,2)]}
        candidate={'num_rows':1,'num_cols':2,'table_cells':[
            cell('지원\n대상',[0,0,20,20],0,1,0,1),
            cell('구축 목표\n중간1 수준',[20,0,50,20],0,1,1,2)]}
        lines=[((0,0),(50,0)),((0,20),(50,20)),((0,0),(0,20)),
               ((20,0),(20,20)),((50,0),(50,20))]
        import copy
        for shift in (1,2):
            for src in copy.deepcopy(original['table_cells'][:4]):
                src['start_row_offset_idx']+=2*shift;src['end_row_offset_idx']+=2*shift
                src['bbox']['t']+=20*shift;src['bbox']['b']+=20*shift
                original['table_cells'].append(src)
            for dst in copy.deepcopy(candidate['table_cells'][:2]):
                dst['start_row_offset_idx']+=shift;dst['end_row_offset_idx']+=shift
                dst['bbox']['t']+=20*shift;dst['bbox']['b']+=20*shift
                candidate['table_cells'].append(dst)
            lines.extend([((0,20*(shift+1)),(50,20*(shift+1)))])
        lines=[(a,(b[0],60) if a[0]==b[0] else b) for a,b in lines]
        original['num_rows']=6;candidate['num_rows']=3
        return original,candidate,lines
    def proof(self,original,candidate,lines):
        page=SimpleNamespace(rect=SimpleNamespace(height=100),get_drawings=lambda:[
            {'items':[('l',pymupdf.Point(*a),pymupdf.Point(*b)) for a,b in lines]}])
        return _proves_wrapped_cells(original,candidate,page)
    def test_closed_physical_cell_restores_wrapped_label_and_preserves_input(self):
        a,b,lines=self.fixture();before=copy.deepcopy(a)
        self.assertTrue(self.proof(a,b,lines));self.assertEqual(a,before)
    def test_even_short_dotted_separator_prevents_merging(self):
        a,b,lines=self.fixture();lines.append(((3,10),(5,10)))
        self.assertFalse(self.proof(a,b,lines))
    def test_absent_or_broken_border_is_not_evidence(self):
        a,b,lines=self.fixture()
        self.assertFalse(self.proof(a,b,[s for s in lines if s[0][0]!=50]))
        self.assertFalse(self.proof(a,b,[]))
    def test_crossing_cell_columns_and_changed_text_are_rejected(self):
        for mode in ['box','columns','text']:
            a,b,lines=self.fixture()
            if mode=='box':a['table_cells'][0]['bbox']['r']=25
            if mode=='columns':a['table_cells'][0]['end_col_offset_idx']=2
            if mode=='text':b['table_cells'][1]['text']='구축 목표 중간2 수준'
            self.assertFalse(self.proof(a,b,lines),mode)
    def test_one_large_body_row_cannot_prove_line_wrapping(self):
        a,b,lines=self.fixture()
        a['table_cells']=a['table_cells'][:4];a['num_rows']=2
        b['table_cells']=b['table_cells'][:2];b['num_rows']=1
        self.assertFalse(self.proof(a,b,lines))
    def test_irregular_body_grid_is_kept_conservatively(self):
        a,b,lines=self.fixture();b['table_cells'][-1]['bbox']['b']=80
        self.assertFalse(self.proof(a,b,lines))
    def test_header_body_merge_is_rejected(self):
        a,b,lines=self.fixture();a['table_cells'][0]['column_header']=True
        self.assertFalse(self.proof(a,b,lines))

if __name__=='__main__':unittest.main()
