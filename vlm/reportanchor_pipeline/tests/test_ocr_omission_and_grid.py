"""Common OCR omission routing and incomplete-grid regressions."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf
from region_recovery import find_uncovered_text
from table_split import plan_table_split
from test_table_split import fixture_table

class OmissionRouting(unittest.TestCase):
    def make_page(self):
        doc=pymupdf.open(); page=doc.new_page(width=450,height=300)
        for y in [55,73,91]:page.insert_text((30,y),'Complete paragraph with several visible source words',fontsize=10)
        self.addCleanup(doc.close)
        return page

    def test_incomplete_text_inside_ocr_box_is_rechecked(self):
        page=self.make_page(); box=[25,40,340,100]
        candidates,_=find_uncovered_text(page,[box],[],text_records=[{'bbox':box,'text':'short'}])
        self.assertTrue(any(c.get('recognized_ocr_block_requires_pixel_review') for c in candidates))

    def test_complete_paragraph_is_not_rechecked(self):
        page=self.make_page();box=[25,40,340,100]
        records=[{'bbox':box,'text':'Complete paragraph with several visible source words '*3}]
        candidates,_=find_uncovered_text(page,[box],[],text_records=records)
        self.assertFalse(any(c.get('recognized_ocr_block_requires_pixel_review') for c in candidates))

    def test_two_line_footnote_is_retained(self):
        doc=pymupdf.open();page=doc.new_page(width=450,height=300);self.addCleanup(doc.close)
        for y in [55,70]:page.insert_text((30,y),'Footnote conditions apply to all project applicants',fontsize=8)
        candidates,_=find_uncovered_text(page,[],[],text_records=[])
        self.assertTrue(any(c.get('possible_ocr_omission') for c in candidates))

    def test_classified_visual_is_not_rechecked(self):
        page=self.make_page();box=[20,30,400,110]
        candidates,_=find_uncovered_text(page,[],[box],text_records=[])
        self.assertFalse(candidates)

    def test_blank_page_remains_empty(self):
        doc=pymupdf.open();page=doc.new_page();self.addCleanup(doc.close)
        self.assertEqual(find_uncovered_text(page,[],[],text_records=[])[0],[])

class CompleteGrid(unittest.TestCase):
    def test_missing_header_or_body_slot_uses_full_table(self):
        for missing in [1,8]:
            doc=pymupdf.open();page=doc.new_page(width=430,height=350)
            self.addCleanup(doc.close);data,target=fixture_table(page)
            data['table_cells'].pop(missing)
            self.assertEqual(plan_table_split(data,target,page),[])

    def test_existing_merged_cells_still_split(self):
        doc=pymupdf.open();page=doc.new_page(width=430,height=350);self.addCleanup(doc.close)
        data,target=fixture_table(page,merged=True)
        self.assertTrue(plan_table_split(data,target,page))

if __name__=='__main__':unittest.main()
