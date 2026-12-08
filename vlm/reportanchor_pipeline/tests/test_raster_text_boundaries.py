import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf
from region_recovery import find_uncovered_text
from text_crop import repair_top_edge


class RasterTextBoundaries(unittest.TestCase):
    def page(self, dark=False):
        doc=pymupdf.open();page=doc.new_page(width=450,height=300)
        if dark:page.draw_rect(page.rect,color=(0,0,0),fill=(0,0,0))
        return doc,page

    def test_existing_ocr_rectangle_does_not_hide_a_missing_middle_line(self):
        doc,page=self.page(True)
        for y,text in zip([55,75,95],['Recognized first paragraph line',
                                   'A missing middle paragraph line',
                                   'Recognized final paragraph line']):
            page.insert_text((30,y),text,fontsize=10,color=(1,1,1))
        candidates,_=find_uncovered_text(page,[[20,35,400,105]],[])
        reviewed=[c for c in candidates if c.get('recognized_ocr_block_requires_pixel_review')]
        self.assertEqual(len(reviewed),1)
        self.assertEqual(reviewed[0]['uncovered_line_count'],3)
        self.assertLess(reviewed[0]['bbox'][1],55)
        self.assertGreater(reviewed[0]['bbox'][3],90)
        doc.close()

    def test_blank_or_large_display_heading_is_not_a_small_body_review(self):
        doc,page=self.page(True)
        page.insert_text((30,70),'LARGE DISPLAY HEADING',fontsize=25,color=(1,1,1))
        candidates,_=find_uncovered_text(page,[[20,30,440,90]],[])
        self.assertFalse([c for c in candidates if c.get('recognized_ocr_block_requires_pixel_review')])
        doc.close()

    def test_top_line_is_recovered_without_an_ocr_box(self):
        doc,page=self.page()
        for y in [58,76,94]:page.insert_text((30,y),'Complete source paragraph line',fontsize=9)
        region={'input_bbox':[20,64,220,110],'target_bbox':[24,68,216,106],
                'evidence':{},'reason':[]}
        repair_top_edge(page,region,[],[])
        self.assertLess(region['input_bbox'][1],52)
        self.assertEqual(region['input_bbox'][0],20)
        self.assertEqual(region['input_bbox'][3],110)
        self.assertIn('top_edge_pixel_check',region['evidence'])
        doc.close()

    def test_classified_visual_and_page_margin_are_not_pulled_into_text(self):
        for use_margin in [False,True]:
            doc,page=self.page()
            for y in [58,76,94]:page.insert_text((30,y),'Complete source paragraph line',fontsize=9)
            region={'input_bbox':[20,64,220,110],'target_bbox':[24,68,216,106],
                    'evidence':{},'reason':[]}
            blocker=[20,40,220,64]
            repair_top_edge(page,region,[] if use_margin else [{'region_id':'visual','input_bbox':blocker}],
                            [blocker] if use_margin else [])
            self.assertEqual(region['input_bbox'],[20,64,220,110])
            doc.close()

    def test_distant_heading_and_neighbor_column_are_not_added(self):
        doc,page=self.page()
        page.insert_text((260,58),'Other column text',fontsize=9)
        for y in [76,94]:page.insert_text((30,y),'Complete source paragraph line',fontsize=9)
        region={'input_bbox':[20,64,220,110],'target_bbox':[24,68,216,106],
                'evidence':{},'reason':[]}
        old=copy.deepcopy(region)
        repair_top_edge(page,region,[],[])
        self.assertEqual(region,old)
        doc.close()


if __name__=='__main__':unittest.main()
