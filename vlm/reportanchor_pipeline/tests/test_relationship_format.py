import copy
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from relationship_format import normalize_relationship_types
from run_pipeline import vlm_result_fields,attach_quality_audit
from response_parsing import ParsedExtraction

class RelationshipTypeFormat(unittest.TestCase):
    def fixture(self):
        return {'kind':'raster_text_recovery','items':[{'id':'a','text':'First'},{'id':'b','text':'Second'}],
                'relationships':[{'from':'a','to':'b','directed':True,'basis':'visible_line'}],'issues':[]}
    def test_complete_format_without_mutating_input(self):
        e=self.fixture();old=copy.deepcopy(e);out,audit=normalize_relationship_types(e,e['kind'])
        self.assertEqual(e,old);self.assertEqual(out['relationships'][0],dict(e['relationships'][0],type='visual_edge'))
        self.assertEqual(out['items'],old['items']);self.assertEqual(len(audit['changes']),1)
    def test_no_arrow_remains_undirected(self):
        e=self.fixture();e['relationships'][0]['directed']=False
        out,_=normalize_relationship_types(e,e['kind']);self.assertIs(out['relationships'][0]['directed'],False)
    def test_incomplete_ambiguous_or_conflicting_fields_are_not_filled(self):
        edits=[{'directed':'true'},{'basis':'inferred'},{'from':'unknown'},{'from':['a']},{'to':'a'},
               {'type':None},{'type':''},{'type':'reports_to'},{'relation_type':'causal'}]
        for edit in edits:
            e=self.fixture();e['relationships'][0].update(edit);out,audit=normalize_relationship_types(e,e['kind'])
            self.assertEqual(out,e);self.assertIsNone(audit)
        e=self.fixture();del e['relationships'][0]['directed']
        self.assertIsNone(normalize_relationship_types(e,e['kind'])[1])
    def test_duplicate_item_ids_are_not_guessed(self):
        e=self.fixture();e['items'].append({'id':'a','text':'Another'})
        self.assertIsNone(normalize_relationship_types(e,e['kind'])[1])
    def test_table_and_other_paths_are_unchanged(self):
        for kind in ['table','timeline_band','diagram_text_review']:
            e=self.fixture();out,audit=normalize_relationship_types(e,kind)
            self.assertIs(out,e);self.assertIsNone(audit)
    def test_no_relationship_or_existing_type_is_unchanged_and_idempotent(self):
        e=self.fixture();out,audit=normalize_relationship_types(e,e['kind'])
        self.assertIsNone(normalize_relationship_types(out,e['kind'])[1])
        e['relationships']=[];self.assertIsNone(normalize_relationship_types(e,e['kind'])[1])
    def test_pipeline_preserves_syntax_recovery_and_keeps_source_review(self):
        e=ParsedExtraction(self.fixture(),{'operation':'test'});r={'kind':'raster_text_recovery'}
        r['vlm']=vlm_result_fields(r,e);attach_quality_audit(r,[])
        self.assertIn('relationship_format_normalization',r['vlm'])
        self.assertEqual(r['vlm']['response_format_recovery'],e.format_recovery)
        self.assertEqual(r['vlm']['quality_audit']['status'],'review_required')
        self.assertNotIn('type',e['relationships'][0])

if __name__=='__main__':unittest.main()
