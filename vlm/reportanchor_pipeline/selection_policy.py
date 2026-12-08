"""Source evidence selection with raster-text recovery and complete timeline rows."""

import collections, math, re, statistics
from region_recovery import find_uncovered_text
from text_crop import repair_bottom_edge, repair_text_crop, repair_top_edge
from mixed_page_recovery import embedded_visual_candidates

POLICY_VERSION = "source-evidence-policy-revision-16"

ACTIVE = {"vlm_candidate", "review_required"}

VISUAL = {"flow_chart","bar_chart","line_chart","pie_chart","scatter_plot","box_plot","other_chart","table"}

DECOR = {"logo","icon","signature","stamp","qr_code","bar_code"}

def area(b): return max(0,b[2]-b[0])*max(0,b[3]-b[1])

def inter(a,b): return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def coverage(a,b): return inter(a,b)/max(area(a),1e-9)

def union(boxes): return [min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]

def pad(b,n,w,h): return [max(0,b[0]-n),max(0,b[1]-n),min(w,b[2]+n),min(h,b[3]+n)]

def center(b): return ((b[0]+b[2])/2,(b[1]+b[3])/2)

def norm(s): return re.sub(r'\s+','',str(s))

def contains(outer, inner):
 return outer[0]<=inner[0] and outer[1]<=inner[1] and outer[2]>=inner[2] and outer[3]>=inner[3]

def merge_contained_recovery(regions):
 """Route fully covered body crops to one parent without dropping evidence.

 Focused diagram transcription, tables, charts, partial overlaps and masked
 inputs are excluded. Same-kind recovery crops share the same rendering scale.
 """
 retained=[]
 for child in sorted([r for r in regions if r['kind']=='raster_text_recovery'
                      and r['decision'] in ACTIVE],key=lambda r:(-area(r['target_bbox']),r['region_id'])):
  parents=[p for p in retained if contains(p['target_bbox'],child['target_bbox'])
           and contains(p['input_bbox'],child['input_bbox'])
           and not any(inter(child['input_bbox'],m['bbox'])>0 for m in
                       p.get('context_masks',[])+p.get('separate_text_regions',[]))]
  if not parents:
   retained.append(child)
   continue
  parent=min(parents,key=lambda r:area(r['target_bbox']))
  child['decision']='merged_into_parent'
  child['merged_into_region_id']=parent['region_id']
  child['reason'].append('same_recovery_text_fully_covered_by_parent_target_and_input')
  child['evidence']['merged_into_region_id']=parent['region_id']
  parent['source_refs']=list(dict.fromkeys(parent['source_refs']+child['source_refs']))
  parent['evidence'].setdefault('merged_recovery_candidates',[]).append({
      'region_id':child['region_id'],'target_bbox':child['target_bbox'],
      'input_bbox':child['input_bbox'],'source_refs':child['source_refs'],
      'uncovered_line_boxes':child['evidence'].get('uncovered_line_boxes',[]),
      'bottom_edge_pixel_check':child['evidence'].get('bottom_edge_pixel_check'),
      'reason':'full_geometric_coverage_not_a_semantic_correctness_claim'})
 # A second pass after crop repair can merge an earlier parent. Point every
 # retained child directly to the final supplement, preserving its audit record.
 byid={r['region_id']:r for r in regions}
 for child in regions:
  if child.get('merged_into_region_id'):
   root=byid[child['merged_into_region_id']]
   while root.get('merged_into_region_id'):
    root=byid[root['merged_into_region_id']]
   child['merged_into_region_id']=root['region_id']
   child['evidence']['merged_into_region_id']=root['region_id']

def merge_contained_mixed_visuals(regions):
 """One full embedded-image route supersedes a fully contained panel route.

 Tables, partial overlaps, masked content and independent transcriptions stay
 separate. Regions and prior results remain in the saved document for tracing.
 """
 parents=[r for r in regions if r['kind']=='mixed_visual_recovery' and r['decision'] in ACTIVE]
 for parent in parents:
  for child in regions:
   if child is parent or child['decision'] not in ACTIVE or child['kind'] not in {
       'visual_numeric_panel','quantitative_picture','metric'}:continue
   if not contains(parent['target_bbox'],child['target_bbox']) or not contains(parent['input_bbox'],child['input_bbox']):continue
   masks=parent.get('context_masks',[])+parent.get('separate_text_regions',[])
   if any(inter(child['input_bbox'],m['bbox'])>0 for m in masks):continue
   child['decision']='merged_into_parent';child['merged_into_region_id']=parent['region_id']
   child['reason'].append('whole_embedded_image_contains_target_and_full_input')
   child['evidence']['merged_into_region_id']=parent['region_id']
   parent['evidence'].setdefault('merged_visual_candidates',[]).append({
      'region_id':child['region_id'],'target_bbox':child['target_bbox'],
      'input_bbox':child['input_bbox'],'reason':'full_geometric_coverage_not_semantic_approval'})


def to_box(p,h):
 b=p['bbox'];return [b['l'],h-b['t'],b['r'],h-b['b']] if b.get('coord_origin')=='BOTTOMLEFT' else [b['l'],b['t'],b['r'],b['b']]

def number_token(s):
 s=norm(s)
 if re.fullmatch(r'(?:19|20)\d{2}(?:[.년/-]\d{1,2})*(?:[.월/-]\d{1,2})?[.일]?',s): return False
 return bool(re.fullmatch(r'(?:세계|국내|글로벌)?(?:개|명|건|조원|억원|백만원|천원|원)?[+-]?\d[\d,.]*(?:%|위|개|명|건|조원|억원|백만원|천원|원)?',s))

def numeric_tokens(s): return collections.Counter(norm(t) for t in re.findall(r'[+-]?\d+(?:[,.]\d+)*\s*%?',str(s)))

def same_x(a,b): return min(a[2],b[2])-max(a[0],b[0])>0

def source_canonical(text):
 import unicodedata
 return re.sub(r'\s+','',unicodedata.normalize('NFKC',str(text)).translate(str.maketrans({'’':"'",'‘':"'",'“':'"','”':'"','‐':'-','‑':'-','–':'-','—':'-','･':'·','・':'·'})))

def audit_source_table(obj,page):
 words=page.get_text('words');h=page.rect.height;data=obj['data'];cells=data.get('table_cells',[]);checked=[];covered=set();occupied=set();struct=[]
 rows,cols=data.get('num_rows',0),data.get('num_cols',0)
 grid=data.get('grid',[])
 if len(grid)!=rows or any(len(r)!=cols for r in grid):struct.append('grid_shape_mismatch')
 for cell in cells:
  r0,r1=cell['start_row_offset_idx'],cell['end_row_offset_idx'];c0,c1=cell['start_col_offset_idx'],cell['end_col_offset_idx']
  if not (0<=r0<r1<=rows and 0<=c0<c1<=cols):struct.append('cell_index_out_of_bounds')
  slots={(r,c) for r in range(r0,r1) for c in range(c0,c1)}
  if occupied&slots:struct.append('overlapping_cell_slots')
  occupied|=slots
  if not str(cell.get('text','')).strip():continue
  if not cell.get('bbox'):checked.append({'match':False,'reason':'cell_bbox_missing','docling':cell['text']});continue
  b=to_box({'bbox':cell['bbox']},h);b=[b[0]-.6,b[1]-.6,b[2]+.6,b[3]+.6]
  ids=[i for i,w in enumerate(words) if b[0]<=(w[0]+w[2])/2<=b[2] and b[1]<=(w[1]+w[3])/2<=b[3]]
  text=' '.join(words[i][4] for i in ids);covered.update(ids)
  checked.append({'match':source_canonical(text)==source_canonical(cell['text']),'bbox':b,'native':text,'docling':cell['text']})
 prov=next(p for p in obj['prov'] if int(p['page_no'])==page.number+1);b=to_box(prov,h)
 inside={i for i,w in enumerate(words) if b[0]<=(w[0]+w[2])/2<=b[2] and b[1]<=(w[1]+w[3])/2<=b[3]}
 misses=[{'text':words[i][4],'bbox':list(words[i][:4])} for i in sorted(inside-covered)]
 mismatches=[c for c in checked if not c['match']]
 headers=[c for c in cells if c.get('column_header') and str(c.get('text','')).strip()]
 if headers:
  header_cols={col for c in headers for col in range(c['start_col_offset_idx'],c['end_col_offset_idx'])}
  body_cols={col for c in cells if not c.get('column_header') and str(c.get('text','')).strip() for col in range(c['start_col_offset_idx'],c['end_col_offset_idx'])}
  if body_cols-header_cols:struct.append('body_columns_without_header_coverage')
 keep=bool(inside and checked and not mismatches and not misses and not struct)
 return {'reuse_candidate':keep,'checked_nonempty_cells':len(checked),'native_words_in_table':len(inside),'cell_mismatches':mismatches,'native_words_not_assigned_to_any_cell':misses,'structure_flags':sorted(set(struct)),'native_text_unavailable':not inside,'method':'native_words_at_docling_cell_coordinates_and_grid_consistency','verification_status':'source_text_agreement_not_gold_semantics'}

def select_source_policy(raw,native,page):
 """Complete-page policy trial. Uses source evidence; no OCR or VLM inference."""
 w,h=page.rect.width,page.rect.height;pn=page.number+1
 items=[]
 for kind in ['texts','tables','pictures']:
  for obj in raw.get(kind,[]):
   for p in obj.get('prov',[]):
    if int(p['page_no'])==pn:items.append({'kind':kind,'ref':obj['self_ref'],'obj':obj,'bbox':to_box(p,h),'text':obj.get('text',''),'label':obj.get('label')})
 texts=[t for t in items if t['kind']=='texts' and t['text'].strip() and t['label'] not in {'page_header','page_footer'}]
 line=statistics.median([t['bbox'][3]-t['bbox'][1] for t in texts]) if texts else 12
 regions=[];table_audits=[];native_available=bool(page.get_text().strip())
 def add(b,kind,decision,reason,refs,evidence=None):
  target=pad(b,0,w,h);r={'region_id':f'p{pn:04d}_policy_{len(regions)+1:03d}','kind':kind,'target_bbox':target,'input_bbox':pad(target,4,w,h),'decision':decision,'reason':[reason],'source_refs':list(dict.fromkeys(refs)),'evidence':evidence or {},'verification_status':'unverified','context_candidates':[],'input_padding_pt':4};regions.append(r);return r
 for x in items:
  if x['kind']!='tables':continue
  evidence=audit_source_table(x['obj'],page);table_audits.append({'source_ref':x['ref'],'bbox':x['bbox'],**evidence})
  add(x['bbox'],'table','parser_only' if evidence['reuse_candidate'] else 'review_required','cell_source_and_grid_agree' if evidence['reuse_candidate'] else 'table_source_or_structure_not_sufficient', [x['ref']],evidence)
 # Text on a raster page is retained even when it is not selected for supplementation.
 text_policy={'native_text':'retain_original_native_text' if native_available else 'unavailable','docling_text':'retain_with_source_and_unverified_state','all_ocr_text_auto_selected':False}
 outside=[t for t in texts if not any(coverage(t['bbox'],r['target_bbox'])>.8 for r in regions if r['kind']=='table')]
 years=[t for t in outside if re.fullmatch(r'(?:18|19|20)\d{2}',t['text'].strip())]
 decades=[t for t in outside if re.fullmatch(r"(?:18|19|20)\d0['’]?s",norm(t['text']),re.I)]
 dated=[t for t in outside if re.match(r'^\s*(?:18|19|20)\d{2}(?:\s*[./년-]\s*|\s+)\w',t['text']) and t not in decades]
 date_figures=[]
 if len(dated)>=3 and len(decades)>=2 and len({re.search(r'(?:18|19|20)\d{2}',t['text']).group() for t in dated})>=3:
  for x in items:
   if x['kind']!='pictures' or area(x['bbox'])<.1*w*h:continue
   anchors_in=[t for t in dated if coverage(t['bbox'],x['bbox'])>=.8]
   decades_in=[t for t in decades if coverage(t['bbox'],x['bbox'])>=.8]
   if len(anchors_in)>=3 and len(decades_in)>=2:date_figures.append((x,anchors_in,decades_in))
 if date_figures:
  x,anchors_in,decades_in=min(date_figures,key=lambda row:area(row[0]['bbox']))
  add(x['bbox'],'dated_timeline_figure','vlm_candidate','dated_event_layout_relationships_unresolved',[x['ref']]+[t['ref'] for t in anchors_in+decades_in],{'date_prefix_blocks':len(anchors_in),'decade_markers':len(decades_in),'dates_not_corrected_or_filled':True})
 timeline=bool(len(years)>=6 and len(decades)>=2) and not date_figures
 if timeline:
  bands=[]
  for t in sorted(years,key=lambda t:center(t['bbox'])[1]):
   cy=center(t['bbox'])[1]
   band=next((g for g in bands if abs(g['cy']-cy)<=10),None)
   if band:band['years'].append(t);band['cy']=statistics.median(center(y['bbox'])[1] for y in band['years'])
   else:bands.append({'cy':cy,'years':[t]})
  if len(bands)<2:timeline=False
  else:
   # Full-width row bands preserve text that extends beyond a year label's column.
   # OCR may miss a year: never use the count of recognized years to clip the row.
   content=[t for t in outside if t not in decades and t['label'] not in {'page_header','page_footer'}]
   xmin=min(t['bbox'][0] for t in content);xmax=max(t['bbox'][2] for t in content)
   row_starts=[min(t['bbox'][1] for t in band['years']) for band in bands]
   # Link decade labels geometrically to a row, never by filling in a year.
   decade_rows={}
   for decade in decades:
    eligible=[(j,y) for j,band in enumerate(bands) for y in band['years']
              if -12<=y['bbox'][1]-decade['bbox'][3]<=max(80,4*line)]
    if eligible:
     j,y=min(eligible,key=lambda jy:abs(jy[1]['bbox'][0]-decade['bbox'][0])
                  +abs(jy[1]['bbox'][1]-decade['bbox'][3]))
     decade_rows[decade['ref']]=(j,y['ref'])
   for j,band in enumerate(bands):
    top=max(0,row_starts[j]-6)
    stop=row_starts[j+1]-6 if j+1<len(bands) else h-.06*h
    members=[t for t in content if row_starts[j]-2<=center(t['bbox'])[1]<stop]
    # Keep complete recognized text boxes even when their edges cross a row boundary.
    # The unrecognized pixels between them stay in the same full-width image.
    bottom=max([t['bbox'][3]+3 for t in members]+[stop])
    own=[d for d in decades if decade_rows.get(d['ref'],(-1,None))[0]==j]
    top=min([top]+[d['bbox'][1]-3 for d in own])
    notes=[t for t in items if t['kind']=='texts' and t['label']=='page_footer'
           and re.search(r'[^\W\d_]',t['text'],re.UNICODE)
           and t['bbox'][1]>row_starts[-1] and t['bbox'][3]<.96*h] if j==len(bands)-1 else []
    bottom=max([bottom]+[t['bbox'][3]+3 for t in notes])
    row_box=pad([xmin-3,top,xmax+3,bottom],0,w,h)
    r=add(row_box,'timeline_band','vlm_candidate','whole_timeline_row_preserves_event_text',
          [t['ref'] for t in members+own+notes],{'year_anchors':len(band['years']),
          'full_row_width':True,'horizontal_splits':False,
          'recognized_text_boxes_preserved':len(members),
          'missing_year_labels_can_exist':'unknown_not_filled_from_a_year_sequence',
          'cross_row_event_relationships':'unverified'})
    r['input_bbox']=pad(row_box,4,w,h)
    r['timeline_anchors']=[{'source_ref':t['ref'],'year_ocr':t['text'],'bbox':t['bbox']}
                            for t in band['years']]
    r['decade_labels']=[{'source_ref':d['ref'],'text_ocr':d['text'],'bbox':d['bbox'],
                         'nearest_year_ref':decade_rows[d['ref']][1],
                         'association':'spatial_candidate_not_semantic_verification'} for d in own]
    # Neighbor-row labels remain in the source PDF but are hidden in this crop.
    r['context_masks']=[{'bbox':pad(d['bbox'],1,w,h),'source_ref':d['ref'],
                        'reason':'decade_label_belongs_to_other_or_unknown_row'}
                       for d in decades if d not in own and inter(d['bbox'],r['input_bbox'])>0]
    # Including a row's decade label can overlap the bottom of the previous
    # row. Hide those recognized foreign-row text boxes as well.
    r['context_masks'] += [{'bbox':pad(t['bbox'],.5,w,h),'source_ref':t['ref'],
                           'reason':'recognized_text_belongs_to_another_row'}
                          for t in content if t not in members
                          and inter(t['bbox'],r['input_bbox'])>0
                          and not any(inter(t['bbox'],v['bbox'])>0 for v in members+own)]
    r['required_source_notes']=[{'source_ref':t['ref'],'text_ocr':t['text'],'bbox':t['bbox']}
                               for t in notes]
 # Vertically aligned small graphics plus numeric neighbor rows form a table-like visual panel.
 small=[x for x in items if x['kind']=='pictures' and area(x['bbox'])<.005*w*h and x['bbox'][2]-x['bbox'][0]<.1*w]
 columns=[]
 for x in sorted(small,key=lambda t:center(t['bbox'])[0]):
  cx=center(x['bbox'])[0];col=next((g for g in columns if abs(g['cx']-cx)<=max(4,(x['bbox'][2]-x['bbox'][0])*.4)),None)
  if col:col['items'].append(x)
  else:columns.append({'cx':cx,'items':[x]})
 for col in columns:
  icons=sorted(col['items'],key=lambda x:x['bbox'][1]);groups=[]
  for x in icons:
   if groups and x['bbox'][1]-groups[-1][-1]['bbox'][3]<=max(30,4*(x['bbox'][3]-x['bbox'][1])):groups[-1].append(x)
   else:groups.append([x])
  for icons in groups:
   if len(icons)<3:continue
   neighbors=[]
   for x in icons:
    b=x['bbox'];near=[t for t in outside if t['bbox'][0]>=b[2]-4 and t['bbox'][0]-b[2]<=max(25,3*(b[2]-b[0])) and abs(center(t['bbox'])[1]-center(b)[1])<=max(b[3]-b[1],t['bbox'][3]-t['bbox'][1])*.7]
    neighbors.extend(near)
   if sum(bool(numeric_tokens(t['text'])) for t in neighbors)<2:continue
   b=union([x['bbox'] for x in icons]+[t['bbox'] for t in neighbors])
   above=[t for t in outside if same_x(t['bbox'],b) and 0<=b[1]-t['bbox'][3]<=max(80,8*line) and (number_token(t['text']) or t['label']=='section_header' or t['bbox'][3]-t['bbox'][1]>line*1.2)]
   b=union([b]+[t['bbox'] for t in above])
   notes=[t for t in outside if same_x(t['bbox'],b) and 0<=t['bbox'][1]-b[3]<=2*line and re.search('기준|출처|단위|^주[:：]',t['text'])]
   add(union([b]+[t['bbox'] for t in notes]),'visual_numeric_panel','vlm_candidate','aligned_icons_with_numeric_rows_ocr_completeness_unresolved',[x['ref'] for x in icons]+[t['ref'] for t in neighbors+above+notes],{'icon_rows':len(icons),'numeric_rows_detected':sum(bool(numeric_tokens(t['text'])) for t in neighbors)})
 for x in items:
  if x['kind']!='pictures':continue
  obj=x['obj'];pred=obj.get('meta',{}).get('classification',{}).get('predictions',[])
  if not pred:pred=[p for a in obj.get('annotations',[]) if a.get('kind')=='classification' for p in a.get('predicted_classes',a.get('predictions',[]))]
  top=max(pred,key=lambda p:p.get('confidence',0),default={});label=top.get('class_name',top.get('predicted_class'));conf=top.get('confidence',0)
  if any(coverage(x['bbox'],r['target_bbox'])>.9 for r in regions):continue
  if timeline:
   row_regions=[r for r in regions if r['kind']=='timeline_band']
   inside_timeline=[t for t in texts if coverage(t['bbox'],x['bbox'])>.8
                    and t['label'] not in {'section_header','caption'}]
   routed={ref for r in row_regions for ref in r['source_refs']}
   if row_regions and len(inside_timeline)>=6 and all(t['ref'] in routed for t in inside_timeline):
    first=min(row_regions,key=lambda r:r['target_bbox'][1])
    headings=[t for t in texts if t['label'] in {'section_header','caption'}
              and same_x(t['bbox'],first['target_bbox'])
              and 0<=first['target_bbox'][1]-t['bbox'][3]<=max(80,4*line)]
    first.setdefault('timeline_context_candidates',[]).extend(
        {'source_ref':t['ref'],'text':t['text'],'bbox':t['bbox'],
         'semantic_link':'timeline_heading_candidate_unverified'} for t in headings)
    for row in row_regions:
     if inter(row['target_bbox'],x['bbox'])<=0:continue
     row['evidence'].setdefault('covered_picture_refs',[]).append(x['ref'])
     row['evidence']['timeline_picture_route']='recognized_content_routed_to_rows_unverified'
    continue
  inside=[t for t in texts if coverage(t['bbox'],x['bbox'])>.8]
  visual_mass=sum(v.get('confidence',0) for v in pred if v.get('class_name',v.get('predicted_class')) in VISUAL)
  distinct_labels={source_canonical(t['text']) for t in inside if len(source_canonical(t['text']))>=2 and re.search(r'[A-Za-z가-힣]',t['text'])}
  weak_structure=(label in VISUAL and visual_mass>=.5 and len(distinct_labels)>=6 and area(x['bbox'])>=.02*w*h)
  photo_family=label in {'photograph','full_page_image','screenshot_from_computer','screenshot_from_manual'}
  large_photo=photo_family and area(x['bbox'])>=.12*w*h and x['bbox'][3]-x['bbox'][1]>=.3*h
  prominent_inside=[t for t in inside if number_token(t['text']) and t['bbox'][3]-t['bbox'][1]>=18]
  ambiguous_quant_panel=(label in {'full_page_image','screenshot_from_computer','screenshot_from_manual'} and len(prominent_inside)>=1 and sum(number_token(t['text']) for t in inside)>=2)
  if ambiguous_quant_panel:
   add(x['bbox'],'quantitative_picture','review_required','numeric_layout_in_ambiguous_raster_picture',[x['ref']],{'class':label,'prominent_values':len(prominent_inside),'retained_numeric_anchors':sum(number_token(t['text']) for t in inside)})
  elif large_photo:
   b=x['bbox'];ph=b[3]-b[1];margin=min(40,max(12,.06*ph));header=[b[0],max(0,b[1]-margin),b[2],min(h,b[1]+.28*ph)]
   nearby=[t for t in texts if coverage(t['bbox'],header)>=.75 and t['bbox'][3]-t['bbox'][1]<=max(65,.18*ph)]
   if nearby:
    header=pad(union([header]+[t['bbox'] for t in nearby]),0,w,h)
    native_header=source_canonical(page.get_text('text',clip=tuple(header)))
    native_supported=bool(native_header and all(source_canonical(t['text']) in native_header for t in nearby))
    if not native_supported:
     add(header,'photo_text_band','ocr_candidate','photo_text_source_quality_requires_ocr_review',[x['ref']]+[t['ref'] for t in nearby],{'photo_bbox':b,'recognized_text_blocks_near_header':len(nearby),'native_support_for_header':False,'header_band_is_a_detection_guard_not_exact_glyph_bounds':True,'ocr_text_is_not_assumed_wrong':True})
   add(x['bbox'],'picture','exclude_vlm','photo_body_preserved_ocr_text_route_is_separate',[x['ref']],{'class':label,'confidence':conf})
  elif label in VISUAL and conf>=.6 or weak_structure:
   add(x['bbox'],'diagram','vlm_candidate','diagram_relationships_not_available_as_structured_evidence',[x['ref']],{'class':label,'confidence':conf,'retained_text_items':len(inside),'visual_class_score_sum':visual_mass,'distinct_label_blocks':len(distinct_labels),'single_classifier_cutoff_bypassed':weak_structure and conf<.6})
  elif label=='photograph' and conf>=.9 or label in DECOR and conf>=.9 and area(x['bbox'])<.01*w*h:
   add(x['bbox'],'picture','exclude_vlm','photo_or_decoration_preserved',[x['ref']],{'class':label,'confidence':conf})
  elif not native_available and sum(number_token(t['text']) for t in inside)>=2:
   add(x['bbox'],'quantitative_picture','review_required','picture_with_multiple_numeric_anchors_needs_review',[x['ref']],{'retained_numeric_anchors':sum(number_token(t['text']) for t in inside)})
  else:add(x['bbox'],'picture','review_unresolved','visual_type_or_text_completeness_unknown',[x['ref']],{'class':label,'confidence':conf})
 if not timeline:
  anchors=[t for t in outside if number_token(t['text']) and t['bbox'][3]-t['bbox'][1]>=max(18,line*1.5) and not any(coverage(t['bbox'],r['target_bbox'])>.8 for r in regions if r['decision'] in ACTIVE or r['decision']=='parser_only')]
  for t in anchors:
   b=t['bbox'];neighbors=[u for u in outside if u is not t and not number_token(u['text']) and same_x(u['bbox'],b) and max(0,u['bbox'][1]-b[3],b[1]-u['bbox'][3])<=max(24,(b[3]-b[1])*.7)]
   label=min(neighbors,key=lambda u:max(0,u['bbox'][1]-b[3],b[1]-u['bbox'][3]),default=None)
   # Keep the neighboring description, not only the closest label. Scope the
   # expansion between same-row value anchors so unrelated metrics stay apart.
   peers=[a for a in anchors if a is not t and abs(center(a['bbox'])[1]-center(b)[1]) <= max(b[3]-b[1],a['bbox'][3]-a['bbox'][1])]
   left=max([0]+[(a['bbox'][2]+b[0])/2 for a in peers if a['bbox'][2]<b[0]])
   right=min([w]+[(b[2]+a['bbox'][0])/2 for a in peers if a['bbox'][0]>b[2]])
   bottom=min(h,b[3]+max(60,1.7*(b[3]-b[1])))
   below=[r['input_bbox'][1]-4 for r in regions
          if r['kind']!='metric' and r['input_bbox'][1]>=b[3]
          and min(right,r['input_bbox'][2])>max(left,r['input_bbox'][0])]
   bottom=min([bottom]+below)
   descriptions=[u for u in outside if u is not t and not number_token(u['text'])
                 and left<=u['bbox'][0] and u['bbox'][2]<=right
                 and b[3]<=u['bbox'][1]<=bottom and u['bbox'][3]<=bottom
                 and max(0,min(u['bbox'][2],b[2])-max(u['bbox'][0],b[0]))>0]
   has_followup_description=(label is not None and label['bbox'][1]>=b[3]
                             and any(u['ref']!=label['ref'] for u in descriptions))
   if not has_followup_description:descriptions=[]
   linked=list({u['ref']:u for u in ([label] if label else [])+descriptions}.values())
   metric=add(union([b]+[u['bbox'] for u in linked]),'metric','review_required',
              'prominent_value_label_link_not_verified',[t['ref']]+[u['ref'] for u in linked],
              {'metric_panel_scope':[left,b[1],right,bottom],
               'description_source_refs':[u['ref'] for u in descriptions]})
   if has_followup_description:
    # Reserve a bounded description strip even where OCR missed the rest of a
    # line. Neighbor values define barriers; no wording/page IDs are assumed.
    reach=max(70,2*(b[2]-b[0]))
    metric['target_bbox']=[max(left,center(b)[0]-reach),metric['target_bbox'][1],
                           min(right,center(b)[0]+reach),max(metric['target_bbox'][3],bottom)]
    metric['input_bbox']=pad(metric['target_bbox'],4,w,h)
    metric['evidence']['description_guard_is_not_text_completeness_proof']=True
    # A raster line can continue beyond the OCR box. Inspect the actual edge,
    # bounded by other classified regions and page margins.
    repair_bottom_edge(page,metric,[r for r in regions if r is not metric],
                       [u['bbox'] for u in items if u['kind']=='texts' and u['label'] in {'page_header','page_footer'}])
 # Recover context from aligned source raster strips for diagrams, not full-page scans.
 raster_groups=[]
 raster_boxes=sorted([list(i['bbox']) for i in page.get_image_info() if i['bbox'][2]-i['bbox'][0]>=.15*w],key=lambda b:(round(b[0]),b[1]))
 for b in raster_boxes:
  group=next((g for g in reversed(raster_groups) if abs(g[0]-b[0])<=2 and abs(g[2]-b[2])<=2 and -.5<=b[1]-g[3]<=2),None)
  if group:group[1]=min(group[1],b[1]);group[3]=max(group[3],b[3])
  else:raster_groups.append(list(b))
 for r in regions:
  if r['kind']!='diagram' or r['decision'] not in ACTIVE:continue
  candidates=[g for g in raster_groups if area(g)<.85*w*h and coverage(r['target_bbox'],g)>=.85 and area(g)<=3*area(r['target_bbox'])]
  if candidates:
   g=min(candidates,key=area);r['input_bbox']=pad(union([r['target_bbox'],g]),4,w,h);r['evidence']['input_source_raster_group']=g
 # On scanned pages, independently inspect pixels outside extracted text and
 # existing selected/excluded figures. This flags possible omissions; it cannot
 # certify OCR accuracy, detect all unreadable text, or infer missing words.
 if native_available:
  recovered,mixed_audit=embedded_visual_candidates(page,texts,regions)
  text_policy['mixed_page_image_audit']=mixed_audit
  for candidate in recovered:
   add(candidate['bbox'],'mixed_visual_recovery','review_required',
       'embedded_image_has_ocr_text_but_no_sufficient_native_text_or_existing_visual_route',
       candidate['source_refs'],candidate)
 if not native_available:
  try:
   recovery,audit=find_uncovered_text(page,[t['bbox'] for t in texts],
                                     [r['input_bbox'] for r in regions], text_records=texts,
                                     table_boxes=[r['input_bbox'] for r in regions if r['kind']=='table'])
   text_policy['raster_coverage_audit']=audit
   for candidate in recovery:
    b=candidate['bbox']; bw=b[2]-b[0]
    if candidate.get('text_geometry_signal',{}).get('status')=='weak_text_evidence':
     add(pad(b,4,w,h),'raster_text_recovery','review_unresolved',
         'sparse_large_components_may_be_background_texture',[],
         {**candidate,'method':audit['method'],'route':'manual_review_no_automatic_vlm',
          'not_proof_of_no_text':True})
     continue
    column=[t for t in texts if t['bbox'][2]-t['bbox'][0]<=1.4*bw
            and min(b[2],t['bbox'][2])-max(b[0],t['bbox'][0])>=.55*min(bw,t['bbox'][2]-t['bbox'][0])]
    if (candidate.get('recognized_ocr_block_requires_pixel_review')
        or candidate.get('single_line_table_note_requires_review')):
     # Recheck the recognized paragraph itself, without pulling unrelated OCR
     # noise or another distant paragraph from the same x coordinate.
     column=[t for t in column if inter(t['bbox'],b)>0]
    target=pad(union([b]+[t['bbox'] for t in column]),5,w,h)
    # Avoid pulling an already classified photo/diagram into a text recovery crop.
    if any(coverage(target,r['input_bbox'])>.15 for r in regions):
     target=pad(b,4,w,h)
    r=add(target,'raster_text_recovery','review_required',
          'uncovered_text_like_lines_in_source_image',[t['ref'] for t in column],
          {**candidate,'method':audit['method'],'possible_ocr_omission':True,
           'pixel_signal_is_not_a_correctness_test':True,
           'route':'vlm_review_of_text_column_after_docling_ocr'})
  except Exception as exc:
   text_policy['raster_coverage_audit']={'status':'failed','error':type(exc).__name__,
                                      'completeness':'unknown_requires_review'}
 # Already contained child inputs need no independent repair or model call.
 merge_contained_recovery(regions)
 # Repair body inputs before final deduplication. Other recovery candidates are not
 # barriers; classified visual regions remain protected.
 blockers=[r for r in regions if r['kind']!='raster_text_recovery']
 margins=[t['bbox'] for t in items if t['kind']=='texts' and t['label'] in {'page_header','page_footer'}]
 pixel_blocks=[{'ref':r['region_id'],'bbox':r['evidence']['bbox']} for r in regions
               if r['kind']=='raster_text_recovery' and r['decision'] in ACTIVE
               and 'bbox' in r['evidence']]
 for r in regions:
  if r['kind']=='raster_text_recovery' and r['decision'] in ACTIVE:
   repair_text_crop(r,texts,blockers,w,h,pixel_blocks=pixel_blocks)
   repair_top_edge(page,r,blockers,margins)
   repair_bottom_edge(page,r,blockers,margins)
 # Repaired inputs may differ by a few points of safety padding. Preserve the
 # smaller input's entire pixels before the strict containment merge below.
 recoveries=[r for r in regions if r['kind']=='raster_text_recovery' and r['decision'] in ACTIVE]
 for parent in sorted(recoveries,key=lambda r:-area(r['input_bbox'])):
  repair=parent['evidence'].get('text_crop_repair')
  if not repair:continue
  for child in recoveries:
   if parent is child or area(child['input_bbox'])>=area(parent['input_bbox']):continue
   a,b=parent['input_bbox'],child['input_bbox'];combined=union([a,b])
   # Two independently repaired edges can differ by their combined padding.
   # Similarity only proposes an expansion. The merge below still checks both
   # complete boxes and records the child's location and sources.
   child_repair=child['evidence'].get('text_crop_repair',{})
   overhang=repair.get('margin_pt',10)+child_repair.get('margin_pt',10)
   if coverage(b,a)<.95 or max(abs(x-y) for x,y in zip(combined,a))>overhang:continue
   if any(inter(combined,box)>inter(a,box)+.01 for box in
          [r['input_bbox'] for r in blockers]+margins):continue
   if any(inter(b,m['bbox'])>0 for m in
          parent.get('context_masks',[])+parent.get('separate_text_regions',[])):continue
   parent['input_bbox']=combined;parent['target_bbox']=list(combined)
   repair['repaired_input_bbox']=list(combined)
   repair.setdefault('padding_aligned_with_regions',[]).append(child['region_id'])
 merge_contained_recovery(regions)
 # Several nearby line-sized OCR boxes containing only punctuation can be
 # unreadable text inside a diagram. Retain their source positions for review.
 if not native_available:
  for diagram in [r for r in regions if r['kind']=='diagram' and r['decision'] in ACTIVE]:
   groups=[]
   for t in sorted(texts,key=lambda t:t['bbox'][1]):
    b=t['bbox']
    if coverage(b,diagram['target_bbox'])<.95 or b[2]-b[0]<line or any(c.isalnum() for c in t['text']):
     continue
    group=next((g for g in reversed(groups) if same_x(g[-1]['bbox'],b)
                and -line/2<=b[1]-g[-1]['bbox'][3]<=2*line),None)
    if group is None: groups.append([t])
    else: group.append(t)
   for group in groups:
    if len(group)<3:
     continue
    focus=add(union([t['bbox'] for t in group]),'diagram_text_review','review_required',
              'neighboring_diagram_text_boxes_contain_only_punctuation',
              [t['ref'] for t in group],{'parent_region_id':diagram['region_id']})
    diagram.setdefault('separate_text_regions',[]).append(
        {'region_id':focus['region_id'],'bbox':focus['input_bbox']})
   # Several aligned white-text lines on a tinted diagram panel can be poorly
   # recognized even when the OCR contains plausible letters. Isolate that
   # panel for contrast-enhanced transcription, independently of its wording.
   import numpy as np
   import pymupdf
   colored=[]
   for t in texts:
    b=t['bbox']
    if coverage(b,diagram['target_bbox'])<.95 or b[2]-b[0]<line:
     continue
    if any(coverage(b,m['bbox'])>.5 for m in diagram.get('separate_text_regions',[])):
     continue
    pix=page.get_pixmap(matrix=pymupdf.Matrix(2,2),clip=pymupdf.Rect(b),colorspace=pymupdf.csRGB,alpha=False)
    if not pix.width or not pix.height:continue
    rgb=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3).astype(float)
    brightness=rgb.mean(axis=2); saturation=rgb.max(axis=2)-rgb.min(axis=2)
    if 60<np.median(brightness)<235 and np.median(saturation)>20 and (rgb.min(axis=2)>240).mean()>.025:
     colored.append(t)
   groups=[]
   for t in sorted(colored,key=lambda t:t['bbox'][1]):
    b=t['bbox'];g=next((g for g in reversed(groups)
        if min(g[-1]['bbox'][2],b[2])-max(g[-1]['bbox'][0],b[0])>.55*min(g[-1]['bbox'][2]-g[-1]['bbox'][0],b[2]-b[0])
        and -line/2<=b[1]-g[-1]['bbox'][3]<=max(40,3*line)),None)
    if g is None:groups.append([t])
    else:g.append(t)
   for group in groups:
    if len(group)<3:continue
    focus=add(union([t['bbox'] for t in group]),'diagram_text_review','review_required',
              'aligned_light_text_on_tinted_diagram_panel',[t['ref'] for t in group],
              {'parent_region_id':diagram['region_id'],'signal':'image_color_and_line_geometry_not_text_semantics'})
    diagram.setdefault('separate_text_regions',[]).append({'region_id':focus['region_id'],'bbox':focus['input_bbox']})
 # Explicit captions/footnotes and one nearby section heading are context candidates.
 byref={x['ref']:x for x in items}
 for r in regions:
  linked=[byref[ref]['obj'] for ref in r['source_refs'] if ref in byref];explicit={c['$ref'] for o in linked for key in ['captions','footnotes'] for c in o.get(key,[]) if '$ref' in c}
  ctx=[{'source_ref':t['ref'],'text':t['text'],'bbox':t['bbox'],'semantic_link':'explicit_reference_unverified'} for t in texts if t['ref'] in explicit]
  ctx += r.get('timeline_context_candidates',[])
  if r['kind'] in {'diagram','dated_timeline_figure','visual_numeric_panel','quantitative_picture'} and r['decision'] in ACTIVE:
   base=r['input_bbox'];headings=[t for t in texts if t['label'] in {'section_header','caption'} and same_x(t['bbox'],base) and base[0]<=center(t['bbox'])[0]<=base[2] and -max(35,2*line)<=base[1]-t['bbox'][3]<=max(16,min(40,2*line)) and t['bbox'][1]<=base[1]+4 and coverage(t['bbox'],base)<.95]
   if headings:
    t=min(headings,key=lambda t:abs(base[1]-t['bbox'][3]));ctx.append({'source_ref':t['ref'],'text':t['text'],'bbox':t['bbox'],'semantic_link':'nearby_heading_candidate_unverified'})
  # Dates at the panel header apply to the panel; do not assign them to a
  # particular chart merely because the model listed that chart first.
  if r['kind'] in {'diagram','visual_numeric_panel','quantitative_picture'}:
   ctx += [{'source_ref':t['ref'],'text':t['text'],'bbox':t['bbox'],
            'semantic_link':'panel_header_scope_candidate_unverified'} for t in texts
           if '기준' in t['text'] and re.search(r'\d',t['text'])
           and coverage(t['bbox'],r['input_bbox'])>.8
           and t['bbox'][1]<r['target_bbox'][1]+.12*(r['target_bbox'][3]-r['target_bbox'][1])]
  ctx=list({c['source_ref']:c for c in ctx}.values())
  r['context_candidates']=ctx
  if ctx:
   r['input_bbox']=pad(union([r['target_bbox']]+[c['bbox'] for c in ctx]),4,w,h) if r['kind']=='table' else pad(union([r['input_bbox']]+[c['bbox'] for c in ctx]),2,w,h)
  r.update(doc_id=native['doc_id'],version_sha256=native['version_sha256'],pdf_page=pn,rule_version=POLICY_VERSION,source_locator={'type':'pdf_page_bbox','pdf_page':pn,'bbox':r['target_bbox'],'units':'pt','coordinate_space':'pymupdf_unrotated_page'},next_action='targeted_ocr_then_reassess' if r['decision']=='ocr_candidate' else 'use_existing_source_candidate' if r['decision']=='parser_only' else 'preserve_source_no_vlm' if r['decision']=='exclude_vlm' else 'supplement_candidate' if r['decision'] in ACTIVE else 'review_unknown_do_not_mark_success')
 merge_contained_mixed_visuals(regions)
 for r in regions:
  if r['decision']=='merged_into_parent':r['next_action']='reuse_parent_supplement_without_another_model_call'
 return {'pdf_page':pn,'page_size':[w,h],'regions':regions,'table_audits':table_audits,'text_policy':text_policy,'page_completeness':'unverified','unknown_source_content':'cannot_be_proved_absent_by_ocr_alone'}
