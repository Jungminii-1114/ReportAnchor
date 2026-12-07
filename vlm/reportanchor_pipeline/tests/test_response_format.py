"""Content-preserving response syntax recovery and conservative rejection."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_pipeline as pipeline
from response_parsing import decode_response_content, validate_extraction
from recover_response_format import recover

GOOD={'kind':'raster_text_recovery','items':[{'text':'금액 73.300, OCES+3.2Tera, 멋지게'}],
      'relationships':[],'issues':[]}


def encoded(value=GOOD):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'))


class ResponseFormat(unittest.TestCase):
    def test_valid_response_is_unchanged(self):
        self.assertEqual(decode_response_content(encoded()),GOOD)
        self.assertFalse(hasattr(decode_response_content(encoded()),'format_recovery'))

    def test_whole_markdown_fence_remains_supported(self):
        self.assertEqual(decode_response_content('```json\n'+encoded()+'\n```'),GOOD)

    def test_single_schema_key_quote_is_repaired_without_text_changes(self):
        bad=encoded().replace('"items":','"items:',1)
        obj=decode_response_content(bad)
        self.assertEqual(dict(obj),GOOD)
        self.assertEqual(obj.format_recovery['edits'][0]['key'],'items')
        self.assertEqual(obj.format_recovery['original_content_sha256'],hashlib.sha256(bad.encode()).hexdigest())
        with self.assertRaises(ValueError):validate_extraction(bad)

    def test_single_bare_json_wrapper_is_traceable(self):
        obj=decode_response_content('json\n'+encoded()+'\n```')
        self.assertEqual(dict(obj),GOOD)
        self.assertTrue(obj.format_recovery['edits'])

    def test_schema_like_text_is_not_rewritten(self):
        obj={**GOOD,'items':[{'text':'literal "items:[ must remain as source text'}]}
        self.assertEqual(decode_response_content(encoded(obj)),obj)

    def test_multiple_objects_or_prose_are_rejected(self):
        for bad in [encoded()+'\n'+encoded(), 'Explanation\n'+encoded(),
                    'json\n'+encoded()+'\n```\nExplanation\n```json\n'+encoded()+'\n```']:
            with self.subTest(bad=bad[:20]),self.assertRaises(ValueError):decode_response_content(bad)

    def test_truncation_is_never_completed(self):
        with self.assertRaises(ValueError):decode_response_content(encoded()[:-1])
        with self.assertRaisesRegex(ValueError,'truncated'):
            pipeline.parse_envelope({'done_reason':'length','message':{'content':encoded()}})

    def test_duplicate_keys_and_nonfinite_numbers_are_rejected(self):
        for bad in [encoded().replace('"kind":','"kind":"other","kind":',1),
                    encoded().replace('"items":[','"items":[{"value":NaN},',1)]:
            with self.assertRaises(ValueError):decode_response_content(bad)

    def test_multiple_or_unknown_key_typos_are_rejected(self):
        for bad in [encoded().replace('"items":','"items:').replace('"issues":','"issues:'),
                    encoded().replace('"kind":','"kind:')]:
            with self.assertRaises(ValueError):decode_response_content(bad)

    def test_repaired_response_remains_review_required_in_rag(self):
        extraction=decode_response_content(encoded().replace('"items":','"items:',1))
        region={'kind':'raster_text_recovery','region_id':'p0001_policy_001',
                'target_bbox':[10,10,90,90],'input_bbox':[10,10,90,90],
                'decision':'review_required','reason':[],'source_refs':[],
                'vlm':pipeline.vlm_result_fields({'kind':'raster_text_recovery'},extraction)}
        pipeline.attach_quality_audit(region,[])
        self.assertEqual(region['vlm']['quality_audit']['status'],'review_required')
        records=pipeline.page_records({'pdf_page':1,'page_size':[100,100],
                'native':{},'selection':{'regions':[region]}},'test','sha')
        selected=[x for x in records if x['rag_eligible']]
        self.assertEqual(len(selected),1)
        self.assertEqual(selected[0]['retrieval_status'],'candidate_requires_review')
        self.assertEqual(selected[0]['verification_status'],'unverified')

    def test_offline_recovery_preserves_original_raw_bytes_and_never_calls_model(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source';source.mkdir();out=Path(temp)/'output'
            raw=encoded().replace('"items":','"items:',1)
            response={'message':{'content':raw},'done_reason':'stop'}
            (source/'raw.json').write_text(json.dumps(response),encoding='utf-8')
            region={'kind':'raster_text_recovery','region_id':'p0001_policy_001',
                    'target_bbox':[10,10,90,90],'input_bbox':[10,10,90,90],
                    'decision':'review_required','reason':[],'source_refs':[],
                    'vlm':{'status':'failed','raw_response_path':'raw.json','error':'old'}}
            result={'document':{'doc_id':'test','sha256':'sha'},'rule_version':'old-rule',
                    'progress':{'failed_vlm_regions':1,'supplements_complete':False},
                    'pages':[{'pdf_page':1,'page_size':[100,100],'native':{},
                              'selection':{'regions':[region]}}]}
            (source/'document_result.json').write_text(json.dumps(result),encoding='utf-8')
            before={p.name:p.read_bytes() for p in source.iterdir()}
            with patch.object(pipeline,'call_cloud',side_effect=AssertionError('must not call')):
                report=recover(source,out)
            self.assertEqual(report['model_calls'],0)
            self.assertEqual(len(report['recovered_regions']),1)
            self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})
            self.assertEqual((out/'raw.json').read_bytes(),before['raw.json'])
            with self.assertRaises(ValueError):recover(source,out)
            with self.assertRaises(ValueError):recover(source,source/'nested')


if __name__=='__main__':unittest.main()
