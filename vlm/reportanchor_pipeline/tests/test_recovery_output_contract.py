import copy
import hashlib
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_pipeline import _base_prompt_for
from extraction_audit import audit_extraction

class RecoveryContract(unittest.TestCase):
    def test_non_recovery_prompts_match_previous_version(self):
        expected={'table':'066d7b1ec43a581cd26e58ee4a51885ea8a6fa3a1ff0e377cf7b3496df85b661',
                  'diagram':'b0734ef81404fe0d81732d5fea2b8cb5a9a741c3103f721a964343c9f3d52f9b',
                  'timeline_band':'9110a40d21bee01d02870cc2fa6c2de10053078fd4b9213309a67910aea23873'}
        for kind,digest in expected.items():
            r={'kind':kind,'input_bbox':[10,10,200,200],'target_bbox':[14,14,196,196]}
            prompt=_base_prompt_for(r,[],[],compact_table_context=True)
            self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(),digest)
    def test_repaired_body_allows_only_visible_diagram_connections(self):
        r={'kind':'raster_text_recovery','input_bbox':[0,0,100,100],
           'target_bbox':[0,0,100,100],'evidence':{'text_crop_repair':{'method':'test'}}}
        p=_base_prompt_for(r,[],[])
        self.assertIn('한 번만',p);self.assertIn('basis:visible_line',p)
        self.assertIn('directed:false',p);self.assertIn('추정하지',p)
        self.assertNotIn('내용을 요약하거나 관계를 만들지',p)
    def test_duplicate_context_is_flagged_without_editing(self):
        e={'items':[{'type':'text','text':'The application deadline is September 30.'},
                    {'type':'context','text':'The application deadline is September 30.'}],
           'relationships':[],'issues':[]}
        original=copy.deepcopy(e);a=audit_extraction(e,[],{'kind':'raster_text_recovery'})
        self.assertIn('duplicate_context_text_requires_review',[f['code'] for f in a['flags']])
        self.assertEqual(e,original)
    def test_repeated_table_value_is_not_a_duplicate_context_error(self):
        e={'items':[{'type':'table_cell','text':'100'},{'type':'table_cell','text':'100'}],
           'relationships':[],'issues':[]}
        a=audit_extraction(e,[],{'kind':'table'})
        self.assertNotIn('duplicate_context_text_requires_review',[f['code'] for f in a['flags']])
    def test_unreferenced_or_inferred_relationship_is_flagged(self):
        e={'items':[{'id':'a','text':'First panel'},{'id':'b','text':'Second panel'}],
           'relationships':[{'from':'a','to':'missing','type':'reports_to'}],'issues':[]}
        a=audit_extraction(e,[],{'kind':'raster_text_recovery'})
        self.assertIn('recovery_relationship_contract_requires_review',[f['code'] for f in a['flags']])
    def test_visual_relationship_still_needs_source_review(self):
        e={'items':[{'id':'a','text':'First panel'},{'id':'b','text':'Second panel'}],
           'relationships':[{'from':'a','to':'b','type':'visual_edge','basis':'visible_line','directed':False}],
           'issues':[]}
        a=audit_extraction(e,[],{'kind':'raster_text_recovery'})
        self.assertIn('model_visual_relationship_requires_source_review',[f['code'] for f in a['flags']])

if __name__=='__main__':unittest.main()
