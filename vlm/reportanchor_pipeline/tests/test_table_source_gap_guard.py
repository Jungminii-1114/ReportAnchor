"""Unmapped slots must be checked against source pixels, not counted as errors."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf
from table_split import plan_table_split
from test_table_split import fixture_table

class SourceGapGuard(unittest.TestCase):
    def fixture(self):
        doc=pymupdf.open();page=doc.new_page(width=430,height=350)
        self.addCleanup(doc.close)
        data,target=fixture_table(page)
        return page,data,target

    def test_blank_unmapped_cell_keeps_splitting(self):
        page,data,target=self.fixture()
        cell=data['table_cells'].pop(9)
        b=cell['bbox'];page.add_redact_annot(pymupdf.Rect(b['l'],b['t'],b['r'],b['b']),fill=(1,1,1));page.apply_redactions()
        parts=plan_table_split(data,target,page)
        self.assertEqual(len(parts),2)
        self.assertEqual(parts[0]['source_gap_check']['unmapped_slots'],1)
        self.assertEqual(parts[0]['source_gap_check']['semantic_accuracy'],'unverified')

    def test_missing_header_with_visible_text_declines(self):
        page,data,target=self.fixture();data['table_cells'].pop(1)
        self.assertEqual(plan_table_split(data,target,page),[])

    def test_missing_body_value_with_visible_text_declines(self):
        page,data,target=self.fixture();data['table_cells'].pop(9)
        self.assertEqual(plan_table_split(data,target,page),[])

    def test_single_digit_in_unmapped_cell_is_not_lost(self):
        page,data,target=self.fixture();cell=data['table_cells'].pop(9);b=cell['bbox']
        page.add_redact_annot(pymupdf.Rect(b['l'],b['t'],b['r'],b['b']),fill=(1,1,1));page.apply_redactions()
        page.insert_text((b['l']+2,b['t']+9),'5',fontsize=8)
        self.assertEqual(plan_table_split(data,target,page),[])

    def test_ruling_lines_in_blank_cell_do_not_block(self):
        page,data,target=self.fixture();cell=data['table_cells'].pop(9);b=cell['bbox']
        page.add_redact_annot(pymupdf.Rect(b['l'],b['t'],b['r'],b['b']),fill=(1,1,1));page.apply_redactions()
        page.draw_line((b['l'],b['t']),(b['r'],b['t']),width=.5)
        page.draw_line((b['l'],b['t']),(b['l'],b['b']),width=.5)
        self.assertTrue(plan_table_split(data,target,page))

    def test_missing_geometry_anchor_declines_without_guessing(self):
        page,data,target=self.fixture()
        data['table_cells']=[c for c in data['table_cells'] if c['start_row_offset_idx']!=4]
        self.assertEqual(plan_table_split(data,target,page),[])

if __name__=='__main__':unittest.main()
