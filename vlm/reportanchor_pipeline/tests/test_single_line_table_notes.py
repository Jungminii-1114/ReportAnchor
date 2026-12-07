import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf
from region_recovery import find_uncovered_text

class SingleLineNotes(unittest.TestCase):
    def page(self):
        doc=pymupdf.open();page=doc.new_page(width=450,height=320)
        self.addCleanup(doc.close)
        return page
    def candidates(self,page,text_boxes=(),table_boxes=(),excluded=()):
        c,_=find_uncovered_text(page,list(text_boxes),list(excluded),text_records=[],table_boxes=table_boxes)
        return [a for a in c if a.get('single_line_table_note_requires_review')]
    def test_unrecognized_condition_above_table_is_reviewed(self):
        page=self.page();page.insert_text((35,80),'Applicants must satisfy every qualification condition',fontsize=10)
        self.assertTrue(self.candidates(page,table_boxes=[[25,90,410,220]]))
    def test_one_line_footnote_below_table_is_reviewed(self):
        page=self.page();page.insert_text((35,245),'See the public notice for application instructions',fontsize=8)
        self.assertTrue(self.candidates(page,table_boxes=[[25,90,410,220]]))
    def test_recognized_line_does_not_add_another_call(self):
        page=self.page();page.insert_text((35,80),'Applicants must satisfy every qualification condition',fontsize=10)
        self.assertFalse(self.candidates(page,[[30,65,400,85]],[[25,90,410,220]]))
    def test_far_line_and_short_label_are_not_escalated(self):
        page=self.page();page.insert_text((35,40),'A distant unrelated paragraph must remain separate',fontsize=9)
        page.insert_text((35,245),'ABC',fontsize=8)
        self.assertFalse(self.candidates(page,table_boxes=[[25,120,410,220]]))
    def test_classified_visual_is_excluded(self):
        page=self.page();page.insert_text((35,245),'See the public notice for application instructions',fontsize=8)
        self.assertFalse(self.candidates(page,table_boxes=[[25,90,410,220]],excluded=[[20,230,420,260]]))
    def test_no_table_has_no_single_line_escalation(self):
        page=self.page();page.insert_text((35,80),'Applicants must satisfy every qualification condition',fontsize=10)
        self.assertFalse(self.candidates(page))

if __name__=='__main__':unittest.main()
