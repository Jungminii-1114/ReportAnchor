"""Experimental transcription controls must preserve schemas and coordinates."""
import argparse
import copy
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import pymupdf as fitz
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_pipeline as pipeline
from table_split import part_prompt,render_part


class VerbatimOptions(unittest.TestCase):
    def region(self,kind='raster_text_recovery'):
        return {'kind':kind,'decision':'review_required','input_bbox':[10,10,110,90],
                'target_bbox':[20,20,100,80],'evidence':{'text_crop_repair':{'method':'test'}}}

    def test_instruction_reaches_focused_body_and_table_paths(self):
        for kind in ['raster_text_recovery','table','diagram_text_review','mixed_visual_recovery']:
            with self.subTest(kind=kind):
                r=self.region(kind)
                base=pipeline.prompt_for(r,[],[])
                trial=pipeline.prompt_for(r,[],[],verbatim_extraction=True)
                self.assertIn('요약·의역',trial)
                self.assertIn('원문의 오탈자도 임의로 교정하지',trial)
                self.assertTrue(trial.endswith(base))
                self.assertNotIn('원문 충실 전사 모드',base)

    def test_render_scale_changes_pixels_without_mutating_source_boxes(self):
        r=self.region();original=copy.deepcopy(r)
        with fitz.open() as doc:
            page=doc.new_page(width=120,height=100)
            page.insert_text((25,40),'Source 73.300',fontsize=10)
            normal=pipeline.render_region(page,fitz.Rect(r['input_bbox']),r)
            larger=pipeline.render_region(page,fitz.Rect(r['input_bbox']),r,scale_override=3)
            with Image.open(io.BytesIO(normal)) as im:self.assertEqual(im.size,(200,160))
            with Image.open(io.BytesIO(larger)) as im:self.assertEqual(im.size,(300,240))
        self.assertEqual(r,original)

    def test_masks_follow_scaled_source_coordinates(self):
        r=self.region();r['context_masks']=[{'bbox':[30,30,50,50]}]
        with fitz.open() as doc:
            page=doc.new_page(width=120,height=100)
            page.draw_rect(page.rect,fill=(0,0,0))
            body=pipeline.render_region(page,fitz.Rect(r['input_bbox']),r,scale_override=3)
            with Image.open(io.BytesIO(body)) as im:
                self.assertEqual(im.getpixel((75,75)),(255,255,255))
                self.assertEqual(im.getpixel((20,20)),(0,0,0))

    def part(self):
        return {'header_bbox_pdf_pt':[10,10,110,30],'body_bbox_pdf_pt':[10,40,110,80],
                'header_slots':[],'body_slots':[]}

    def test_split_images_and_prompt_support_the_same_options(self):
        part=self.part()
        # The real planner supplies slots. Empty slots suffice for render geometry.
        with fitz.open() as doc:
            page=doc.new_page(width=120,height=100)
            page.insert_text((15,23),'Header',fontsize=8)
            page.insert_text((15,55),'Body',fontsize=8)
            default=render_part(page,part);trial=render_part(page,part,scale=3)
            with Image.open(io.BytesIO(default)) as im:self.assertEqual(im.size,(200,128))
            with Image.open(io.BytesIO(trial)) as im:self.assertEqual(im.size,(300,192))
        part.update(part_id='p1',header_cells=[],body_cells=[],body_rows=[],row_range=[0,1],column_range=[0,1])
        self.assertIn('원문 충실 전사 모드',part_prompt(part,[],verbatim_extraction=True))

    def test_invalid_scale_rejected_before_opening_pdf(self):
        for value in ['0','5','nan','inf']:
            args=['pipeline','--pdf','not-needed.pdf','--vlm-render-scale',value]
            with self.subTest(value=value),patch.object(sys,'argv',args),patch('sys.stderr',new=io.StringIO()),self.assertRaises(SystemExit) as error:
                pipeline.main()
            self.assertEqual(error.exception.code,2)


if __name__=='__main__':unittest.main()
