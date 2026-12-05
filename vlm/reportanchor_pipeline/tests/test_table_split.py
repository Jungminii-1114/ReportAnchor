"""Optional splitting regressions: actual PDF geometry, mocked model transport."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pymupdf
import run_pipeline as pipeline
import table_split as split


def fixture_table(page, panels=1, body_count=6, merged=False):
    columns = panels * 4
    cells = []
    def add(r0, r1, c0, c1, text, header=False):
        box = dict(l=20+c0*45+2, t=30+r0*18+2,
                   r=20+c1*45-2, b=30+r1*18-2, coord_origin='TOPLEFT')
        cells.append(dict(start_row_offset_idx=r0, end_row_offset_idx=r1,
                          start_col_offset_idx=c0, end_col_offset_idx=c1,
                          row_span=r1-r0, col_span=c1-c0,
                          text=text, column_header=header, bbox=box))
        page.insert_text((box['l']+1, box['t']+8), text, fontsize=6)
    for panel in range(panels):
        left = panel*4
        add(0, 1, left, left+4, 'Income' if panels == 2 and panel == 0 else 'Expense', True)
        for offset, text in enumerate(['Item', '2024', '2025', 'Change']):
            add(1, 2, left+offset, left+offset+1, text, True)
        for r in range(2, body_count+2):
            for offset in range(4):
                if merged and offset == 0 and 2 < r < 6:
                    continue
                r1 = 6 if merged and offset == 0 and r == 2 else r+1
                text = 'Cost'+str(r) if offset == 0 else str(panel*1000+r*100+offset)
                add(r, r1, left+offset, left+offset+1, text)
    return dict(num_rows=body_count+2, num_cols=columns, table_cells=cells), [20,30,20+45*columns,30+18*(body_count+2)]


def compact_answer(part, data):
    by_slot = {(c['start_row_offset_idx'], c['end_row_offset_idx'],
                c['start_col_offset_idx'], c['end_col_offset_idx']):c['text'] for c in data['table_cells']}
    value = lambda slot: by_slot[tuple(slot['rows']+slot['columns'])]
    return dict(kind='table', items=[dict(header_texts=[value(c) for c in part['header_cells']],
        body_texts=[[value(c) for c in row] for row in part['body_rows']])], relationships=[], issues=[])


class Geometry(unittest.TestCase):
    def setUp(self):
        self.doc = pymupdf.open()
        self.page = self.doc.new_page(width=430, height=350)
        self.addCleanup(self.doc.close)

    def test_rows_cover_each_body_cell_once(self):
        data, target = fixture_table(self.page)
        parts = split.plan_table_split(data, target, self.page, 3)
        self.assertEqual([p['row_range'] for p in parts], [[2,5],[5,8]])
        indices = [s['source_cell_index'] for p in parts for row in p['body_rows'] for s in row]
        expected = [i for i,c in enumerate(data['table_cells']) if not c['column_header']]
        self.assertEqual(sorted(indices), sorted(expected))
        self.assertEqual(len(set(indices)), len(indices))

    def test_panel_headers_and_body_are_kept_separate(self):
        data, target = fixture_table(self.page, panels=2)
        parts = split.plan_table_split(data, target, self.page, 3)
        self.assertEqual(len(parts), 4)
        self.assertEqual({tuple(p['column_range']) for p in parts}, {(0,4),(4,8)})
        for p in parts:
            self.assertTrue(all(p['column_range'][0] <= s['columns'][0]
                                and s['columns'][1] <= p['column_range'][1] for s in p['header_cells']))

    def test_merged_body_cell_not_cut(self):
        data, target = fixture_table(self.page, merged=True)
        parts = split.plan_table_split(data, target, self.page, 3)
        self.assertTrue(parts)
        self.assertEqual(parts[0]['row_range'], [2,6])
        self.assertEqual(sum(s['rows'] == [2,6] for p in parts for row in p['body_rows'] for s in row), 1)

    def test_unsafe_or_rotated_geometry_falls_back(self):
        data, target = fixture_table(self.page)
        bad = copy.deepcopy(data)
        bad['table_cells'].append(copy.deepcopy(bad['table_cells'][-1]))
        self.assertEqual(split.plan_table_split(bad, target, self.page), [])
        self.page.set_rotation(90)
        self.assertEqual(split.plan_table_split(data, target, self.page), [])

    def test_missing_header_or_small_table_falls_back(self):
        data, target = fixture_table(self.page, body_count=3)
        self.assertEqual(split.plan_table_split(data, target, self.page), [])
        for c in data['table_cells']:
            c['column_header'] = False
        self.assertEqual(split.plan_table_split(data, target, self.page, 1), [])

    def test_source_header_image_repeated_and_source_boxes_retained(self):
        data, target = fixture_table(self.page)
        parts = split.plan_table_split(data, target, self.page)
        self.assertEqual(parts[0]['header_bbox_pdf_pt'], parts[1]['header_bbox_pdf_pt'])
        from PIL import Image
        images = [Image.open(io.BytesIO(split.render_part(self.page, p))) for p in parts]
        try:
            header_height = int((parts[0]['header_bbox_pdf_pt'][3]-target[1])*2)
            self.assertEqual(images[0].crop((0,0,images[0].width,header_height)).tobytes(),
                             images[1].crop((0,0,images[1].width,header_height)).tobytes())
        finally:
            for image in images:image.close()

    def test_compact_to_existing_cell_contract_and_no_header_duplicates(self):
        data, target = fixture_table(self.page)
        parts = split.plan_table_split(data, target, self.page)
        states = [dict(status='schema_valid_content_unverified', extraction=split.canonical_part(p,compact_answer(p,data))) for p in parts]
        result = split.merge_parts(parts, states)
        self.assertEqual(len(result['items']), len(data['table_cells']))
        for cell in result['items']:
            self.assertEqual(cell['type'],'table_cell')
            self.assertIsInstance(cell['text'],str)
            self.assertEqual(len(cell['bbox_pdf_pt']),4)
        header = next(c for c in result['items'] if c['is_header'])
        self.assertEqual(len(header['source_part_ids']),len(parts))

    def test_compact_output_does_not_accept_missing_cells_or_numbers(self):
        data, target = fixture_table(self.page)
        part = split.plan_table_split(data,target,self.page)[0]
        answer = compact_answer(part,data)
        answer['items'][0]['body_texts'][0].pop()
        with self.assertRaises(ValueError):split.canonical_part(part,answer)
        answer = compact_answer(part,data)
        answer['items'][0]['body_texts'][0][1] = 201
        with self.assertRaises(ValueError):split.canonical_part(part,answer)

    def test_null_is_preserved_as_unreadable_and_conflicting_headers_fail(self):
        data, target = fixture_table(self.page)
        parts = split.plan_table_split(data,target,self.page)
        answer = compact_answer(parts[0],data)
        answer['items'][0]['body_texts'][0][1] = None
        parsed = split.canonical_part(parts[0],answer)
        self.assertTrue(parsed['issues'])
        self.assertEqual(parsed['items'][len(parts[0]['header_cells'])+1]['text'],'')
        states = [dict(status='schema_valid_content_unverified', extraction=split.canonical_part(p,compact_answer(p,data))) for p in parts]
        states[1]['extraction']['items'][0]['text'] = 'DIFFERENT'
        with self.assertRaisesRegex(ValueError,'header disagrees'):split.merge_parts(parts,states)

    def test_ocr_context_is_local_and_bounded(self):
        data,target=fixture_table(self.page)
        part=split.plan_table_split(data,target,self.page)[0]
        context=[dict(text='inside',bbox_pdf_pt=[25,70,50,80],source_ref='yes'),
                 dict(text='outside',bbox_pdf_pt=[300,300,350,320],source_ref='no'),
                 dict(text='X'*3000,bbox_pdf_pt=[25,70,50,80],source_ref='long')]
        prompt=split.part_prompt(part,context)
        payload=json.loads(prompt.rsplit('\n',1)[1])
        self.assertEqual([c['source_ref'] for c in payload['docling_context_unverified']],['yes'])
        self.assertNotIn('row_label',prompt)


class PipelineSplitting(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.pdf=self.root/'table.pdf'
        with pymupdf.open() as doc:
            page=doc.new_page(width=430,height=350)
            self.data,self.target=fixture_table(page,panels=2)
            doc.save(self.pdf)
        self.cache=self.root/'cache';(self.cache/'docling').mkdir(parents=True)
        sha=pipeline.digest(self.pdf.read_bytes())
        pipeline.save(self.cache/'parser_python.json',dict(sha256=sha,pages=[{'blocks':[]}]))
        pipeline.save(self.cache/'docling/settings.json',dict(sha256=sha))
        bbox=dict(l=self.target[0],t=self.target[1],r=self.target[2],b=self.target[3],coord_origin='TOPLEFT')
        raw=dict(pages={'1':{}},texts=[],tables=[dict(self_ref='#/tables/0',data=self.data,
                                                     prov=[dict(page_no=1,bbox=bbox)])])
        pipeline.save(self.cache/'docling/p001.json',raw)
        self.region=dict(region_id='p0001_policy_001',kind='table',decision='vlm_candidate',
            target_bbox=self.target,input_bbox=self.target,source_refs=['#/tables/0'],reason=[],evidence={})

    def run_cli(self,name,*extra,answer=None,split_enabled=True):
        out=self.root/name
        args=['pipeline','--pdf',str(self.pdf),'--cache-root',str(self.cache),'--output',str(out),
              '--skip-docling','--run-vlm','--vlm-base-url','http://localhost:11434','--model','test-model']
        if split_enabled:args+=['--split-large-tables']
        args+=list(extra)
        def respond(image,prompt,key,model,timeout,rawfile,*a,**kw):
            if answer is not None:return answer(image,prompt,key,model,timeout,rawfile,*a,**kw)
            if 'header_layout' in prompt:
                payload=json.loads(prompt.rsplit('\n',1)[1])
                parts=split.plan_table_split(self.data,self.target,current_page,3)
                part=next(p for p in parts if p['row_range']==payload['original_row_range']
                          and p['column_range']==payload['original_column_range'])
                parsed=compact_answer(part,self.data)
            else:
                parsed=dict(kind='table',items=[dict(text='unchanged normal path')],relationships=[],issues=[])
            rawfile.write_text(json.dumps(dict(message=dict(content=json.dumps(parsed)),done_reason='stop')))
            return parsed
        with pymupdf.open(self.pdf) as doc:
            current_page=doc[0]
            with patch.object(sys,'argv',args),patch.object(pipeline,'select_source_policy',
                side_effect=lambda *a:dict(regions=[copy.deepcopy(self.region)])),\
                patch.object(pipeline,'prepare_tables',return_value=[]),\
                patch.object(pipeline,'apply_table_routing'),\
                patch.object(pipeline,'call_cloud',side_effect=respond) as cloud,contextlib.redirect_stdout(io.StringIO()):
                pipeline.main()
                count=cloud.call_count
        return pipeline.read(out/'document_result.json'),count,out

    def test_default_off_uses_original_single_call_and_no_split_manifest(self):
        result,count,out=self.run_cli('off',split_enabled=False)
        self.assertEqual(count,1)
        self.assertNotIn('table_split',pipeline.read(out/'manifest.json'))
        region=result['pages'][0]['selection']['regions'][0]
        self.assertNotIn('parts',region['vlm'])
        self.assertEqual(region['vlm']['extraction']['items'],[dict(text='unchanged normal path')])

    def test_call_cap_resume_and_completed_parts_not_called_again(self):
        result,count,out=self.run_cli('resume','--max-vlm-calls','1')
        self.assertEqual(count,1)
        self.assertEqual(result['progress']['pending_vlm_parts'],3)
        prior=copy.deepcopy(result['pages'][0]['selection']['regions'][0]['vlm']['parts'][0])
        for remaining in [2,1,0]:
            result,count,out=self.run_cli('resume','--max-vlm-calls','1')
            self.assertEqual(count,1)
            self.assertEqual(result['progress']['pending_vlm_parts'],remaining)
            self.assertEqual(result['pages'][0]['selection']['regions'][0]['vlm']['parts'][0],prior)
        result,count,out=self.run_cli('resume','--max-vlm-calls','1')
        self.assertEqual(count,0)
        vlm=result['pages'][0]['selection']['regions'][0]['vlm']
        self.assertEqual(vlm['status'],'schema_valid_content_unverified')
        self.assertEqual(len(vlm['extraction']['items']),len(self.data['table_cells']))
        self.assertEqual(result['progress']['completed_vlm_parts'],4)

    def test_plan_with_no_run_keeps_parts_pending(self):
        result,count,_=self.run_cli('plan','--max-vlm-calls','0')
        self.assertEqual(count,0)
        vlm=result['pages'][0]['selection']['regions'][0]['vlm']
        self.assertEqual(vlm['status'],'not_run')
        self.assertNotIn('extraction',vlm)
        self.assertEqual(result['progress']['pending_vlm_parts'],4)

    def test_failed_part_raw_retained_and_only_explicit_retry_recalls_it(self):
        attempts=[0]
        def fail_first(image,prompt,key,model,timeout,rawfile,*a,**kw):
            attempts[0]+=1
            payload=json.loads(prompt.rsplit('\n',1)[1])
            if attempts[0]==1:
                rawfile.write_text('{"done_reason":"length"}')
                raise ValueError('Output truncated (done_reason=length)')
            with pymupdf.open(self.pdf) as doc:
                part=next(p for p in split.plan_table_split(self.data,self.target,doc[0])
                          if p['row_range']==payload['original_row_range'] and p['column_range']==payload['original_column_range'])
            parsed=compact_answer(part,self.data);rawfile.write_text(json.dumps(parsed));return parsed
        result,count,out=self.run_cli('retry','--max-vlm-calls','20',answer=fail_first)
        self.assertEqual(count,4)
        vlm=result['pages'][0]['selection']['regions'][0]['vlm']
        self.assertEqual(vlm['status'],'failed')
        self.assertNotIn('extraction',vlm)
        self.assertTrue((out/vlm['parts'][0]['raw_response_path']).is_file())
        _,count,_=self.run_cli('retry','--max-vlm-calls','20')
        self.assertEqual(count,0)
        result,count,_=self.run_cli('retry','--max-vlm-calls','20','--retry-failed')
        self.assertEqual(count,1)
        self.assertEqual(result['pages'][0]['selection']['regions'][0]['vlm']['status'],'schema_valid_content_unverified')

    def test_changed_generation_budget_invalidates_part_reuse(self):
        self.run_cli('changed','--max-vlm-calls','20')
        _,count,_=self.run_cli('changed','--max-vlm-calls','20','--num-predict','20000')
        self.assertEqual(count,4)

    def test_source_grid_failure_uses_unsplit_fallback(self):
        cached=pipeline.read(self.cache/'docling/p001.json')
        cached['tables'][0]['data']['table_cells'][0]['bbox']=None
        pipeline.save(self.cache/'docling/p001.json',cached)
        # Avoid the unrelated context reader consuming this intentionally broken cell.
        with patch.object(pipeline,'region_context',return_value=[]):
            result,count,_=self.run_cli('fallback')
        self.assertEqual(count,1)
        region=result['pages'][0]['selection']['regions'][0]
        self.assertEqual(region['table_split']['status'],'fallback_unsplit')
        self.assertNotIn('parts',region['vlm'])

    def test_canonical_results_reach_existing_rag_and_chunk_contract(self):
        result,_,out=self.run_cli('bridge','--max-vlm-calls','20')
        sys.path.insert(0,str(HERE.parent/'chunk_embedding'))
        import rebuild_rag
        import connect
        import prepare_search
        selected=self.root/'selected';bridged=self.root/'bridged';search=self.root/'search'
        rebuild_rag.rebuild(out/'document_result.json',selected)
        connect.connect(selected,bridged)
        report=prepare_search.prepare(bridged,search)
        self.assertTrue(report['source_records_byte_identical'])
        self.assertEqual(report['model_calls'],0)
        chunks=prepare_search.read(search/'chunks.jsonl')
        primary=[c for c in chunks if c['search_projection']['role']=='primary'
                 and any('policy' in key for key in c['source_record_ids'])]
        self.assertTrue(primary)
        for c in primary:
            self.assertEqual(c['schema_version'],'rag-chunk/1')
            self.assertEqual(c['verification_status'],'unverified')
            self.assertTrue(c['source_locators'])
        # Geometry/model results remain unverified; no approval was introduced.
        self.assertTrue(all(not c.get('human_review') for c in primary))
        self.assertTrue(any('Cost2: 201' in c['search_text'] for c in primary))
        self.assertTrue(any('Cost2: 1201' in c['search_text'] for c in primary))


if __name__=='__main__':
    unittest.main()
