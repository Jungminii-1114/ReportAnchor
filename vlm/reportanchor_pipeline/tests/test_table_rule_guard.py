import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf
from table_split import source_cell_rule_conflicts,plan_table_split
from test_table_split import fixture_table

class RuleGuard(unittest.TestCase):
    def setUp(self):
        self.doc=pymupdf.open();self.page=self.doc.new_page(width=430,height=350)
        self.addCleanup(self.doc.close)
        self.data,self.target=fixture_table(self.page)
    def test_vertical_rule_crossing_body_text_declines_split(self):
        c=self.data['table_cells'][5];b=c['bbox'];x=(b['l']+b['r'])/2
        self.page.draw_line((x,b['t']-3),(x,b['b']+3))
        old=copy.deepcopy(self.data);flags=source_cell_rule_conflicts(self.data,self.page)
        self.assertEqual(flags[0]['source_cell_index'],5)
        self.assertEqual(plan_table_split(self.data,self.target,self.page),[])
        self.assertEqual(self.data,old)
    def test_horizontal_rule_crossing_body_text_declines_split(self):
        c=self.data['table_cells'][5];b=c['bbox'];y=(b['t']+b['b'])/2
        self.page.draw_line((b['l']-3,y),(b['r']+3,y))
        self.assertTrue(source_cell_rule_conflicts(self.data,self.page))
    def test_line_on_cell_edge_and_short_marks_are_not_crossings(self):
        b=self.data['table_cells'][5]['bbox'];x=b['l']
        self.page.draw_line((x,b['t']-3),(x,b['b']+3))
        self.page.draw_line((x+5,b['t']+2),(x+5,b['t']+3))
        self.assertFalse(source_cell_rule_conflicts(self.data,self.page))
        self.assertEqual(len(plan_table_split(self.data,self.target,self.page)),2)
    def test_header_only_crossing_does_not_disable_valid_body_split(self):
        b=self.data['table_cells'][0]['bbox'];x=(b['l']+b['r'])/2
        self.page.draw_line((x,b['t']-3),(x,b['b']+3))
        self.assertFalse(source_cell_rule_conflicts(self.data,self.page))
    def test_no_vector_rules_retains_existing_unverified_path(self):
        self.assertFalse(source_cell_rule_conflicts(self.data,self.page))
        self.assertEqual(len(plan_table_split(self.data,self.target,self.page)),2)

if __name__=='__main__':unittest.main()
