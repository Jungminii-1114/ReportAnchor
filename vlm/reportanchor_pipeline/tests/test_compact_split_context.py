from pathlib import Path
import sys
import json
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from table_split import part_prompt


class CompactSplit(unittest.TestCase):
    def test_only_copied_body_hints_are_removed_and_slot_contract_is_identical(self):
        slot=dict(rows=[2,3],columns=[0,1])
        part=dict(header_bbox_pdf_pt=[0,0,100,20],body_bbox_pdf_pt=[0,40,100,80],
                  header_cells=[dict(rows=[0,1],columns=[0,1])],body_rows=[[slot]],
                  row_range=[2,3],column_range=[0,1])
        hints=[dict(text='header',source_ref='h',bbox_pdf_pt=[1,1,90,19],row_range=[0,1],column_header=True),
               dict(text='body secret hint',source_ref='b',bbox_pdf_pt=[1,41,90,79],row_range=[2,3],column_header=False),
               dict(text='nearby text',source_ref='t',bbox_pdf_pt=[1,41,90,79])]
        off=json.loads(part_prompt(part,hints).split('\n')[-1])
        on=json.loads(part_prompt(part,hints,compact_table_context=True).split('\n')[-1])
        self.assertEqual([x['text'] for x in on['docling_context_unverified']],['header','nearby text'])
        self.assertEqual(len(off['docling_context_unverified']),3)
        for key in ('header_layout','body_layout','original_row_range','original_column_range'):
            self.assertEqual(off[key],on[key])
        self.assertEqual(part_prompt(part,hints),part_prompt(part,hints,compact_table_context=False))


if __name__=='__main__':
    unittest.main()
