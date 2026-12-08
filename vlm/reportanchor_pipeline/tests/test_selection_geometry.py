"""Selection regressions use source geometry, with no model or external PDF."""
import sys
from pathlib import Path
import unittest
import pymupdf as fitz
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selection_policy import select_source_policy
from region_recovery import find_uncovered_text


def text(ref, value, box, label='text'):
    return {'self_ref': ref, 'text': value, 'label': label,
            'prov': [{'page_no': 1, 'bbox': dict(zip(('l','t','r','b'), box), coord_origin='TOPLEFT')}]}


def native():
    return {'doc_id': 'test', 'version_sha256': 'sha'}


class SelectionGeometry(unittest.TestCase):
    def test_two_light_lines_on_dark_background_are_review_candidates(self):
        with fitz.open() as doc:
            page=doc.new_page(width=1000,height=600)
            page.draw_rect(page.rect,color=None,fill=(.08,.12,.16))
            for y, line in [(170,'People and future connected through our technology'),
                            (194,'Creating a new future through research and innovation')]:
                page.insert_text((40,y),line,fontsize=14,color=(1,1,1))
            candidates,_=find_uncovered_text(page,[],[])
            self.assertTrue(any(c.get('short_light_text_block') and c['bbox'][1]<180
                                and c['bbox'][3]>190 for c in candidates))

    def test_covered_light_text_is_not_requested_again(self):
        with fitz.open() as doc:
            page=doc.new_page(width=1000,height=600)
            page.draw_rect(page.rect,color=None,fill=(.08,.12,.16))
            for y in [170,194]:page.insert_text((40,y),'A complete line of text for source review',fontsize=14,color=(1,1,1))
            candidates,_=find_uncovered_text(page,[[30,145,600,205]],[])
            self.assertFalse(any(c['bbox'][1]<205 for c in candidates))

    def test_blank_dark_background_adds_no_text(self):
        with fitz.open() as doc:
            page=doc.new_page(width=1000,height=600)
            page.draw_rect(page.rect,color=None,fill=(.08,.12,.16))
            candidates,_=find_uncovered_text(page,[],[])
            self.assertEqual(candidates,[])

    def test_metric_description_stays_inside_neighbor_value_panel(self):
        with fitz.open() as doc:
            page=doc.new_page(width=600,height=400)
            items=[text('#/texts/0','27',[140,80,190,120]),
                   text('#/texts/1','Public companies',[130,132,210,145]),
                   text('#/texts/2','Exchange 2',[132,148,170,160]),
                   text('#/texts/3','59',[400,80,450,120]),
                   text('#/texts/4','Other companies',[385,130,470,150])]
            regions=select_source_policy({'texts':items},native(),page)['regions']
            metrics=[r for r in regions if r['kind']=='metric']
            first=next(r for r in metrics if '#/texts/0' in r['source_refs'])
            self.assertIn('#/texts/2',first['source_refs'])
            self.assertNotIn('#/texts/4',first['source_refs'])
            self.assertLess(first['input_bbox'][2],400)
            self.assertGreater(first['input_bbox'][3],160)

    def test_metric_guard_stops_before_classified_figure(self):
        with fitz.open() as doc:
            page=doc.new_page(width=600,height=400)
            items=[text('#/texts/0','27',[140,80,190,120]),
                   text('#/texts/1','Public companies',[130,132,210,145])]
            picture={'self_ref':'#/pictures/0','prov':[{'page_no':1,'bbox':
                {'l':100,'t':170,'r':250,'b':300,'coord_origin':'TOPLEFT'}}],
                'meta':{'classification':{'predictions':[{'class_name':'photograph','confidence':.99}]}}}
            regions=select_source_policy({'texts':items,'pictures':[picture]},native(),page)['regions']
            metric=next(r for r in regions if r['kind']=='metric')
            self.assertLess(metric['input_bbox'][3],170)

    def timeline(self, extra=False):
        doc=fitz.open();page=doc.new_page(width=600,height=400)
        items=[]
        def add(value,bbox,label='text'):
            items.append(text(f'#/texts/{len(items)}',value,bbox,label))
        add('Research history',[20,20,200,35],'section_header')
        for j,year in enumerate([1980,1981,1982]):
            x=30+j*160;add(str(year),[x,80,x+30,90]);add('Development milestone',[x,100,x+100,120])
        for j,year in enumerate([1990,1991,1992]):
            x=30+j*160;add(str(year),[x,220,x+30,230]);add('Another milestone',[x,240,x+100,260])
        add("1980's",[30,50,95,65]);add("1990's",[30,190,95,205])
        if extra:add('Separate unassigned explanation',[50,40,300,49])
        picture={'self_ref':'#/pictures/0','prov':[{'page_no':1,'bbox':{'l':20,'t':38,'r':550,'b':300,'coord_origin':'TOPLEFT'}}],
                 'meta':{'classification':{'predictions':[{'class_name':'flow_chart','confidence':.95}]}}}
        return doc,page,{'texts':items,'pictures':[picture]}

    def test_timeline_rows_replace_duplicate_whole_picture(self):
        doc,page,raw=self.timeline()
        with doc:
            regions=select_source_policy(raw,native(),page)['regions']
            rows=[r for r in regions if r['kind']=='timeline_band']
            self.assertEqual(len(rows),2)
            self.assertFalse(any(r['kind']=='diagram' for r in regions))
            self.assertTrue(all('#/pictures/0' in r['evidence']['covered_picture_refs'] for r in rows))
            first=min(rows,key=lambda r:r['target_bbox'][1])
            self.assertTrue(any(c['text']=='Research history' for c in first['context_candidates']))

    def test_unrouted_timeline_text_keeps_whole_picture_fallback(self):
        doc,page,raw=self.timeline(extra=True)
        with doc:
            regions=select_source_policy(raw,native(),page)['regions']
            self.assertTrue(any(r['kind']=='diagram' for r in regions))


if __name__=='__main__':unittest.main()
