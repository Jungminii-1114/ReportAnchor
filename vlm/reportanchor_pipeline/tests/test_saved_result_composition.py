"""Offline composition must preserve provenance and never imply model accuracy."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1]/'tools/compose_saved_results.py'
spec = importlib.util.spec_from_file_location('saved_composition', MODULE)
composition = importlib.util.module_from_spec(spec)
spec.loader.exec_module(composition)


class SavedComposition(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def source(self, name, pages, **settings):
        root = self.root/name
        root.mkdir()
        doc = dict(doc_id='sample', sha256='a'*64, page_count=3)
        candidates = []
        entries = []
        for number in pages:
            entries.append(dict(pdf_page=number, status='selected', source_name=name,
                selection=dict(regions=[dict(region_id=f'r{number}', decision='review_required',
                    verification_status='unverified', vlm=dict(status='schema_valid_content_unverified'))])))
            candidates.append(dict(block_id=f'sample:p{number}', doc_id='sample', version_sha256='a'*64,
                pdf_page=number, text=name+str(number), primary_text=name+str(number),
                rag_eligible=True, review_required=True, verification_status='unverified'))
        composition.write(root/'document_result.json', dict(document=doc, pages=entries,
            progress=dict(vlm_attempts_this_run=100), quality_status='unverified_requires_source_review'))
        composition.write(root/'manifest.json', dict(sha256='a'*64, compact_table_context=True, **settings))
        composition.write_rows(root/'rag_candidates.jsonl', candidates)
        composition.write_rows(root/'rag_selected.jsonl', candidates)
        return root

    def test_overlay_replaces_only_its_pages_and_keeps_source_records(self):
        base = self.source('base', [1,2,3]); overlay = self.source('fixed', [2]); out = self.root/'output'
        before = {p: p.read_bytes() for root in (base, overlay) for p in root.iterdir()}
        report = composition.compose(base, [overlay], out)
        result = composition.read(out/'document_result.json')
        self.assertEqual([p['source_name'] for p in result['pages']], ['base','fixed','base'])
        selected = composition.rows(out/'rag_selected.jsonl')
        self.assertEqual([r['text'] for r in selected], ['base1','fixed2','base3'])
        self.assertTrue(all(r['review_required'] and r['verification_status']=='unverified' for r in selected))
        self.assertEqual(report['inference_calls_this_run'], dict(parser=0,docling=0,ocr=0,vlm=0))
        self.assertEqual(result['progress']['vlm_attempts_this_run'],0)
        self.assertTrue(all(p.read_bytes()==content for p,content in before.items()))

    def test_different_document_is_rejected(self):
        base=self.source('base',[1,2,3]); overlay=self.source('other',[2])
        d=composition.read(overlay/'document_result.json');d['document']['sha256']='b'*64
        composition.write(overlay/'document_result.json',d)
        m=composition.read(overlay/'manifest.json');m['sha256']='b'*64;composition.write(overlay/'manifest.json',m)
        for filename in ('rag_candidates.jsonl','rag_selected.jsonl'):
            rs=composition.rows(overlay/filename)
            for r in rs:r['version_sha256']='b'*64
            composition.write_rows(overlay/filename,rs)
        with self.assertRaisesRegex(ValueError,'different source PDF'):
            composition.compose(base,[overlay],self.root/'out')

    def test_experimental_prompt_or_scale_is_not_silently_mixed(self):
        base=self.source('base',[1,2,3]); overlay=self.source('experimental',[2],verbatim_extraction=True,vlm_render_scale=3)
        with self.assertRaisesRegex(ValueError,'Different prompt/render'):
            composition.compose(base,[overlay],self.root/'out')

    def test_existing_output_is_preserved(self):
        base=self.source('base',[1,2,3]); out=self.root/'out';out.mkdir();(out/'keep').write_text('keep')
        with self.assertRaisesRegex(ValueError,'new empty'):
            composition.compose(base,[],out)
        self.assertEqual((out/'keep').read_text(),'keep')

    def test_unresolved_regions_are_not_promoted_to_complete(self):
        base=self.source('base',[1,2,3]);d=composition.read(base/'document_result.json')
        d['pages'][0]['selection']['regions'][0]['decision']='review_unresolved'
        composition.write(base/'document_result.json',d)
        report=composition.compose(base,[],self.root/'out')
        result=composition.read(self.root/'out/document_result.json')
        self.assertEqual(report['unresolved_regions'],1)
        self.assertFalse(result['progress']['supplements_complete'])
        self.assertEqual(result['quality_status'],'unverified_requires_source_review')

    def test_selected_record_must_match_the_original_saved_candidate(self):
        base=self.source('base',[1,2,3]);rs=composition.rows(base/'rag_selected.jsonl');rs[0]['text']='modified'
        composition.write_rows(base/'rag_selected.jsonl',rs)
        with self.assertRaisesRegex(ValueError,'differs'):
            composition.compose(base,[],self.root/'out')


if __name__=='__main__':unittest.main()
