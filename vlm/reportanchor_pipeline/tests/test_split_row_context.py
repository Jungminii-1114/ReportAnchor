import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split_row_context import add_split_row_context, marker


def fixture(labels, axis=0):
    cells=[dict(type='table_cell',is_header=True,text='항 목',rows=[1,2],
                columns=[axis,axis+1],source_cell_index=axis*100,
                bbox_pdf_pt=[axis*10,10,axis*10+9,20])]
    for i,label in enumerate(labels,2):
        cells.append(dict(type='table_cell',is_header=False,text=label,rows=[i,i+1],
                          columns=[axis,axis+1],source_cell_index=axis*100+i,
                          bbox_pdf_pt=[axis*10,20*i,axis*10+9,20*i+10]))
        cells.append(dict(type='table_cell',is_header=False,text=str(i),rows=[i,i+1],
                          columns=[axis+1,axis+2],source_cell_index=axis*100+50+i,
                          bbox_pdf_pt=[axis*10+10,20*i,axis*10+19,20*i+10]))
    return cells


class RowContext(unittest.TestCase):
    def test_ancestry_reset_scopes_and_exact_value_preservation(self):
        labels=['Ⅰ. 정부출연금','1. 기관운영비','(1) 인건비','(2) 경상운영비',
                '2. 주요사업비','(1) 연구사업','Ⅱ. 자체수입','1. 연구사업비','합 계']
        x=dict(kind='table',items=fixture(labels)+fixture(['Ⅰ. 인건비','1. 정규직'],4),relationships=[],issues=[])
        original=copy.deepcopy(x)
        y=add_split_row_context(x)
        self.assertEqual(x,original)
        labels_out=[c for c in y['items'] if c.get('split_row_context')]
        lookup={c['text']:c['split_row_context'] for c in labels_out}
        self.assertEqual(lookup['(2) 경상운영비']['path_texts'],labels[:2]+[labels[3]])
        self.assertEqual(lookup['(1) 연구사업']['path_texts'],[labels[0],labels[4],labels[5]])
        self.assertEqual(lookup['1. 정규직']['path_texts'],['Ⅰ. 인건비','1. 정규직'])
        self.assertIsNone(lookup['합 계']['parent_source_cell_index'])
        self.assertEqual(add_split_row_context(y),y)

    def test_missing_parents_gaps_and_unnumbered_rows_are_not_guessed(self):
        x=dict(items=fixture(['(1) orphan','Ⅰ. root','2. gap','(1) child of gap','note','1. orphan']),relationships=[])
        y=add_split_row_context(x)
        for c in y['items']:
            if c.get('split_row_context'):
                self.assertIsNone(c['split_row_context']['parent_source_cell_index'])
        self.assertEqual(y['relationships'],[])

    def test_wrapped_label_keeps_original_text(self):
        text='2. 시설보수 및\n장비교체사업'
        x=dict(items=fixture(['Ⅰ. root','1. first',text]),relationships=[])
        y=add_split_row_context(x)
        node=next(c for c in y['items'] if c['text']==text)
        self.assertEqual(node['split_row_context']['path_texts'],['Ⅰ. root',text])
        self.assertEqual(marker('Ⅳ. next'),(1,4))


if __name__=='__main__':
    unittest.main()
