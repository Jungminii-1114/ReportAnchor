"""Generic synthetic-grid tests: recover only missing separators, preserve evidence."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import fitz
import numpy as np
import prepare_search as search
from pdf_header_geometry import eligible_extensions, grid_evidence, validate_pdf
from test_search_context import record
from check_table_context_contract import check


class PdfHeaderGeometry(unittest.TestCase):
    def image(self, header_separator=False):
        a=np.full((302,602),255,dtype=np.uint8)
        for y in (2,62,122,182,242,300):a[y:y+2,:]=0
        a[:,0:2]=0;a[:,600:602]=0
        for x in (200,400):a[2 if header_separator or x==400 else 62:302,x:x+2]=0
        return a

    def test_missing_separator_detected_at_both_thresholds(self):
        p=grid_evidence(self.image(),3)
        self.assertEqual(p[0]['header_separator_states'],['absent','present'])

    def test_present_separator_is_not_a_merge(self):
        self.assertEqual(grid_evidence(self.image(True),3)[0]['header_separator_states'],['present','present'])

    def test_grid_column_count_mismatch_skipped(self):
        self.assertIsNone(grid_evidence(self.image(),4))

    def test_faint_ambiguous_separator_skipped(self):
        a=self.image();a[3:62,200:202]=180
        self.assertIsNone(grid_evidence(a,3))

    def test_no_grid_skipped(self):
        self.assertIsNone(grid_evidence(np.full((300,600),255),3))

    def cells(self):
        return [dict(rows=[0,1],columns=[i,i+1],text=t,header=True)
                for i,t in enumerate(['group','','value'])]

    def test_nonblank_header_not_inherited(self):
        c=self.cells();c[1]['text']='independent'
        self.assertEqual(eligible_extensions(c),[])

    def test_multilevel_header_skipped(self):
        c=self.cells();c[0]['rows']=[0,2]
        self.assertEqual(eligible_extensions(c),[])

    def test_overlapping_header_skipped(self):
        c=self.cells();c[0]['columns']=[0,2]
        self.assertEqual(eligible_extensions(c),[])

    def test_pdf_hash_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'a.pdf';p.write_bytes(b'not the original')
            with self.assertRaisesRegex(ValueError,'hash differs'):validate_pdf(p,'0'*64)

    def test_generic_other_document_roundtrip_preserves_original_and_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);pdfpath=root/'source.pdf'
            with fitz.open() as doc:
                page=doc.new_page(width=300,height=250)
                for y in (20,60,100,140,180):page.draw_line((20,y),(260,y),width=.7)
                for x in (20,180,260):page.draw_line((x,20),(x,180),width=.7)
                page.draw_line((100,60),(100,180),width=.7)
                doc.save(pdfpath)
            sha=hashlib.sha256(pdfpath.read_bytes()).hexdigest()
            cells=self.cells()
            for row in range(1,4):
                for col,text in enumerate(['parent','child'+str(row),str(row*10)]):
                    cells.append(dict(rows=[row,row+1],columns=[col,col+1],text=text,header=False))
            r=record('other-grid',json.dumps({'cells':cells}),[19,19,261,181],'table')
            r['version_sha256']=sha
            loc=dict(type='pdf_page_bbox',pdf_page=1,bbox=r['bbox'],coordinate_space='pymupdf_unrotated_page',units='pt')
            b=copy.deepcopy(r);b.update(source_locator=loc,source_components=[dict(source_block_id=r['block_id'],role='primary',source_locator=loc)])
            inp=root/'input';inp.mkdir()
            search.write(inp/'source_records.jsonl',[r]);search.write(inp/'blocks.jsonl',[b])
            (inp/'manifest.json').write_text(json.dumps(dict(doc_id='doc_test',version_sha256=sha,page_count=1,document_title='generic')))
            before=root/'before';after=root/'after'
            search.prepare(inp,before)
            report=search.prepare(inp,after,source_pdf=pdfpath)
            self.assertEqual(report['pdf_header_geometry']['restored_unique_cells'],3)
            for filename in ('source_records.jsonl','blocks.jsonl','original_blocks.jsonl','pages.jsonl'):
                self.assertEqual((before/filename).read_bytes(),(after/filename).read_bytes())
            check(after)
            changed=[c for c in search.read(after/'chunks.jsonl') if any(f.get('source_link_repair') for f in c.get('table_context',{}).get('cells',[]))]
            self.assertTrue(changed)
            for c in changed:
                self.assertTrue(c['review_required'])
                self.assertNotIn('human_review',c)
                self.assertEqual(c['text'],b['text'][c['source_spans'][0]['start_char']:c['source_spans'][0]['end_char']])
                for f in c['table_context']['cells']:
                    if f.get('source_link_repair'):
                        self.assertEqual(f['column_header_path'],['group'])
                        self.assertEqual(f['column_header_sources'][0]['column_range'],[0,1])
                        self.assertFalse(f['source_link_repair']['human_approved'])

if __name__=='__main__':unittest.main()
