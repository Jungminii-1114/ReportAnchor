"""Rebuild readable retrieval chunks from saved v13 source records; no inference."""
import argparse
import collections
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import unicodedata
from source_anchors import SourceAnchors
from table_context_contract import augment_metadata

VERSION='readable-search/17-pdf-header-geometry'
def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def write(path,rows):
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
def clean(value):
    return re.sub(r'\s+',' ',str(value)).strip() if value is not None else ''
def unique(lines):
    return list(dict.fromkeys(x for x in lines if x))
def parse(text):
    try:
        result=json.loads(text)
        return result if isinstance(result,(dict,list)) else None
    except (ValueError,TypeError):return None

class SearchUnit(str):
    """Readable table content with context that must survive length splitting."""
    def __new__(cls, context, body, layout='form_row', cell_lines=()):
        context=clean_context(context)
        value=(context+'\n'+body).strip() if context else body.strip()
        obj=super().__new__(cls,value)
        obj.context=context
        obj.body=body
        obj.layout=layout
        obj.cell_lines=list(cell_lines)
        return obj

def clean_context(text):
    return '\n'.join(unique(clean(line) for line in text.splitlines()))

def normalized_cells(obj):
    """Accept stored canonical cells, Docling cells, and VLM table-cell items."""
    raw=obj.get('cells')
    field='cells'
    if raw is None:
        raw=obj.get('table_cells')
        field='table_cells'
    if raw is None and isinstance(obj.get('items'),list):
        raw=[]
        for index,item in enumerate(obj['items']):
            if not isinstance(item,dict) or item.get('type') in {'table','context'}:continue
            if isinstance(item.get('cells'),list) and ('row_index' in item or 'row' in item):
                for ci,cell in enumerate(item['cells']):
                    if not isinstance(cell,dict):continue
                    cell=dict(cell,_pointer=f'/items/{index}/cells/{ci}')
                    cell.setdefault('row',item.get('row',item.get('row_index')))
                    if not any(k in cell for k in ('col','column','column_index','col_index')):
                        cell['col']=ci
                    raw.append(cell)
            elif ((isinstance(item.get('rows'),list) and isinstance(item.get('columns'),list)) or
                  (isinstance(item.get('row_range'),list) and isinstance(item.get('column_range'),list)) or
                  (any(k in item for k in ('row','row_index')) and
                   any(k in item for k in ('col','column','column_index','col_index')))):
                raw.append(dict(item,_pointer=f'/items/{index}'))
    if not raw and isinstance(obj.get('rows'),list):
        raw=[]
        for ri,row in enumerate(obj['rows']):
            if isinstance(row,dict) and isinstance(row.get('cells'),list):
                for ci,cell in enumerate(row['cells']):
                    copy_cell=dict(cell);copy_cell.setdefault('row',row.get('row_index',ri))
                    copy_cell.setdefault('col',cell.get('column_index',ci))
                    copy_cell['_pointer']=f'/rows/{ri}/cells/{ci}'
                    raw.append(copy_cell)
        if not raw and all(isinstance(row,list) for row in obj['rows']):
            header_rows=obj.get('header_rows',[])
            matrix=[*header_rows,*obj['rows']]
            raw=[{'row':ri,'col':ci,'text':str(value),'header':ri<len(header_rows),
                  '_pointer': f'/header_rows/{ri}/{ci}' if ri<len(header_rows)
                  else f'/rows/{ri-len(header_rows)}/{ci}'}
                 for ri,row in enumerate(matrix) for ci,value in enumerate(row)]
    if not raw and isinstance(obj.get('data'),list) and all(isinstance(row,list) for row in obj['data']):
        raw=[{'row':ri,'col':ci,'text':str(value),'header':False,'_pointer':f'/data/{ri}/{ci}'}
             for ri,row in enumerate(obj['data']) for ci,value in enumerate(row)]
    if not raw:return []
    cells=[]
    for index,c in enumerate(raw):
        text=str(c.get('text',''))
        if 'rows' in c and 'columns' in c:
            rows,cols=c['rows'],c['columns']
        elif 'row_range' in c and 'column_range' in c:
            rows,cols=c['row_range'],c['column_range']
        elif 'start_row_offset_idx' in c:
            rows=[c['start_row_offset_idx'],c['end_row_offset_idx']]
            cols=[c['start_col_offset_idx'],c['end_col_offset_idx']]
        elif any(k in c for k in ('row','row_index')) and any(k in c for k in ('col','column','column_index','col_index')):
            row=c.get('row',c.get('row_index'))
            col=next(c[k] for k in ('col','column','column_index','col_index') if k in c)
            rows=[row,row+c.get('rowspan',c.get('row_span',1))]
            cols=[col,col+c.get('colspan',c.get('col_span',c.get('column_span',1)))]
        else:
            raise ValueError('표 셀의 행·열 범위를 확인할 수 없습니다.')
        if (len(rows)!=2 or len(cols)!=2 or any(type(v) is not int for v in [*rows,*cols])
                or min(*rows,*cols)<0 or rows[1]<=rows[0] or cols[1]<=cols[0]):
            raise ValueError('표 셀의 행·열 범위가 잘못됐습니다.')
        cells.append({'rows':list(rows),'columns':list(cols),'text':text,
            'pointer':c.get('_pointer',f'/{field}/{index}'),
            'bbox_pdf_pt':c.get('bbox_pdf_pt'), 'bbox_origin':c.get('bbox_origin'),
            'source_ref':c.get('source_ref'), 'source_cell_index':c.get('source_cell_index'),
            'split_row_context':copy.deepcopy(c.get('split_row_context')),
            'row_header':bool(c.get('is_row_header',c.get('row_header',c.get('role')=='row_header'))),
            'header':bool(c.get('header',c.get('is_header',c.get('column_header',c.get('role')=='column_header'))))})
    # A complete first-row year band has explicit textual axes even when a
    # retained parser omitted all header flags. Keep original coordinates/text.
    if cells and not any(c['header'] for c in cells):
        top=min(c['rows'][0] for c in cells)
        first=sorted((c for c in cells if c['rows'][0]==top),key=lambda c:c['columns'][0])
        years=[c for c in first if re.search(r"(?:19|20)\d{2}|[’'‘]\d{2}",c['text'])]
        if (len(first)>=3 and len(years)>=2 and
                re.sub(r'\s+','',first[0]['text']) in {'구분','항목'} and
                all(c['rows']==[top,top+1] for c in first) and
                all(a['columns'][1]==b['columns'][0] for a,b in zip(first,first[1:])) and
                any(c['rows'][0]>top and re.search(r'\d',c['text']) for c in cells)):
            for c in first:c['header']=True
    return cells

def cells_in_row(cells,row):
    return sorted((c for c in cells if c['rows'][0]<=row<c['rows'][1]),key=lambda c:c['columns'][0])


def cell_reference(cell):
    ref={'json_pointer':cell['pointer'], 'row_range':cell['rows'], 'column_range':cell['columns']}
    for key in ('source_ref','source_cell_index'):
        if cell.get(key) is not None:
            ref[key]=cell[key]
    box=cell.get('bbox_pdf_pt')
    if (isinstance(box,(list,tuple)) and len(box)==4
            and all(type(v) in (int,float) and math.isfinite(v) for v in box)
            and box[0]<box[2] and box[1]<box[3]):
        ref['bbox_pdf_pt']=list(box)
        if cell.get('bbox_origin'):
            ref['bbox_origin']=cell['bbox_origin']
    return ref


def cell_context(cell, cells, labels=()):
    # Use containment, never a header from an adjacent panel or an arbitrary year
    # for a cell that spans multiple leaf columns.
    col0,col1=cell['columns']
    headers=sorted((h for h in cells if h['header'] and h['rows'][1]<=cell['rows'][0]
                    and h['columns'][0]<=col0 and col1<=h['columns'][1] and clean(h['text'])),
                   key=lambda h:(h['rows'][0],h['columns'][0],-h['columns'][1]))
    row_context=next((label['split_row_context'] for label in labels if label.get('split_row_context')),None)
    row_sources=[label for label in labels if label is not cell and clean(label['text'])]
    if row_context:
        by_index={c['source_cell_index']:c for c in cells if c.get('source_cell_index') is not None}
        path=row_context.get('path_source_cell_indices',[])
        if path and all(index in by_index for index in path):
            row_sources=[by_index[index] for index in path]
    return {
        'value':clean(cell['text']),
        'row_header_path':unique(row_context.get('path_texts',[]) if row_context else
                                 (clean(label['text']) for label in labels if label is not cell)),
        'column_header_path':unique(clean(h['text']) for h in headers),
        'source_cell':cell_reference(cell),
        'row_header_sources':[cell_reference(label) for label in row_sources],
        'column_header_sources':[cell_reference(h) for h in headers],
        **({'split_row_context':row_context} if row_context else {}),
    }

def form_shape(cells):
    """Distinguish form rows from true column-header matrices using span layout."""
    ncols=max(c['columns'][1] for c in cells);nrows=max(c['rows'][1] for c in cells)
    start_row=min(c['rows'][0] for c in cells)
    left=min(c['columns'][0] for c in cells)
    first=cells_in_row(cells,start_row);caption=None
    if (len(first)==2 and
            first[0]['columns'][0]==left and 0<len(clean(first[0]['text']))<=40 and
            0<len(clean(first[1]['text']))<=180 and
            first[1]['columns'][1]-first[1]['columns'][0]>=2 and
            first[1]['columns'][1]-first[1]['columns'][0]>=ncols/2):
        caption=': '.join(clean(c['text']) for c in first)
    rows=[cells_in_row(cells,row) for row in range(start_row+1 if caption else start_row,nrows)]
    # A band of three or more short column headers indicates a matrix.
    column_bands=any(len(row)>=3 and all(c['header'] and len(clean(c['text']))<=60 for c in row)
                     for row in rows)
    repeated_pairs=any(len(row)>=5 for row in rows)
    # Project forms often mark the whole metadata row as headers, including
    # people and amounts. A named project caption plus repeated field pairs
    # identifies horizontal keys, not a year-by-column matrix.
    named_form_caption=bool(caption and clean(first[0]['text']) in {'사업명','과제명','중과제명'})
    explicit_key_value=(ncols-left<=3 and rows and
        all(row and row[0]['row_header'] and len(row)>=2 for row in rows))
    long_form=(ncols<=4 and sum(bool(row) and len(clean(row[-1]['text']))>100
                                and len(row)<=3 for row in rows)>=max(1,len(rows)//2))
    is_form=((not column_bands or named_form_caption) and
             ((caption is not None and repeated_pairs) or long_form or explicit_key_value))
    return is_form,caption

def form_key(cell):
    text=clean(cell['text'])
    if not 0<len(text)<=60:return False
    # An amount or a date is a value, even if it is short or was incorrectly
    # marked as a header in the retained extraction.
    if re.fullmatch(r'[△Δ▲+\-]?[\d,. ]+(?:백만원|억원|원|명|개|건|회|%)?',text):return False
    if re.match(r'[△Δ▲+\-]?[\d,. ]+(?:백만원|억원|원|명|개|건|회|%)',text):return False
    if re.match(r"[’'‘]?\d{2,4}[./]\d{1,2}[./]\d{1,2}",text):return False
    return True


def form_units(cells,caption):
    units=[];nrows=max(c['rows'][1] for c in cells)
    start_row=min(c['rows'][0] for c in cells)
    left=min(c['columns'][0] for c in cells)
    for rownum in range(start_row+1 if caption else start_row,nrows):
        row=cells_in_row(cells,rownum)
        if not row or not any(c['rows'][0]==rownum for c in row):continue
        first=row[0]
        if first['columns'][0]!=left or len(clean(first['text']))>120:
            # Continuation forms may omit the outer grouping cell while still
            # retaining complete adjacent field/value pairs on this row.
            if (len(row)%2==0 and
                    all(form_key(k) and k['columns'][1]==v['columns'][0]
                        for k,v in zip(row[::2],row[1::2])) and
                    (caption or any(k['header'] or k['row_header'] or len(clean(v['text']))>100
                                    for k,v in zip(row[::2],row[1::2])))):
                pairs=[(clean(k['text'])+': '+clean(v['text']),form_cell_context(v,cells,[k]))
                       for k,v in zip(row[::2],row[1::2])]
                units.append(SearchUnit(caption or '', '\n'.join(line for line,_ in pairs),
                                        cell_lines=pairs))
                continue
            units.append(SearchUnit(caption or '', '\n'.join(c['text'] for c in row),
                                    cell_lines=[(c['text'],form_cell_context(c,cells)) for c in row]))
            continue
        labels=[clean(first['text'])];payload=row[1:]
        label_cells=[first]
        # An odd payload begins with a shared row field before repeated key/value pairs.
        if len(payload)>=3 and len(payload)%2==1 and form_key(payload[0]):
            label_cells.append(payload.pop(0))
            labels.append(clean(label_cells[-1]['text']))
        context='\n'.join(x for x in [caption,' / '.join(unique(labels))] if x)
        if not payload:
            units.append(SearchUnit(caption or '',first['text'],
                                    cell_lines=[(first['text'],form_cell_context(first,cells))]))
            continue
        if len(payload)%2==0 and all(form_key(payload[i]) for i in range(0,len(payload),2)):
            pairs=[(clean(k['text']),v['text'],form_cell_context(v,cells,[*label_cells,k]))
                   for k,v in zip(payload[::2],payload[1::2])]
            if len(pairs)==1:
                key,value,refs=pairs[0]
                units.append(SearchUnit(context+' / '+key,value,cell_lines=[(value,refs)]))
            else:
                lines=[(k+': '+clean(v),refs) for k,v,refs in pairs]
                units.append(SearchUnit(context,'\n'.join(line for line,_ in lines),cell_lines=lines))
        else:
            units.append(SearchUnit(context,'\n'.join(c['text'] for c in payload),
                         cell_lines=[(c['text'],form_cell_context(c,cells,label_cells)) for c in payload]))
    return units


def form_cell_context(cell,cells,labels=()):
    """Form fields use horizontal keys, not a project title as a column axis."""
    result=cell_context(cell,cells,labels)
    result['column_header_path']=[]
    result['column_header_sources']=[]
    result['_header_absence_reasons']={'column':'retained_key_value_form_has_no_column_header_axis'}
    if not result['row_header_sources']:
        result['_header_absence_reasons']['row']='retained_form_row_key_missing_or_ambiguous'
    return result

def grouped_row_units(cells):
    """Add horizontal facts for matrices with explicit vertically shared groups.

    Keep the existing column projection. Only bind fields through actual cell
    spans and a complete single-row header; never infer membership from wording.
    """
    first=cells_in_row(cells,0)
    ncols=max(c['columns'][1] for c in cells)
    if (len(first)<3 or any(not c['header'] or c['rows']!=[0,1] or
                           c['columns'][1]-c['columns'][0]!=1 for c in first) or
            [c['columns'][0] for c in first]!=list(range(ncols))):return []
    if not any(not c['header'] and c['columns']==[0,1] and
               c['rows'][1]-c['rows'][0]>1 for c in cells):return []
    units=[]
    for rownum in range(1,max(c['rows'][1] for c in cells)):
        row=cells_in_row(cells,rownum)
        if len(row)!=ncols or any(c['header'] or c['columns']!=[i,i+1]
                                 for i,c in enumerate(row)):continue
        pairs=[(clean(first[i]['text']),clean(c['text'])) for i,c in enumerate(row)]
        # Repeat all short single-row identifiers when a long field is split.
        identifiers=[k+': '+v for i,(k,v) in enumerate(pairs)
                     if i>0 and v and len(v)<=80 and
                     row[i]['rows']==[rownum,rownum+1]]
        if not identifiers:continue
        body=[(k+': '+v,cell_context(c,cells,row[:1])) for (k,v),c in zip(pairs,row)
              if v and k+': '+v not in identifiers]
        identity_cells=[(k+': '+v,cell_context(c,cells,row[:1])) for (k,v),c in zip(pairs,row)
                        if k+': '+v in identifiers]
        units.append(SearchUnit('\n'.join(identifiers),'\n'.join(line for line,_ in body),
                                layout='grouped_row',cell_lines=identity_cells+body))
    return units

def _table_units(obj):
    """Use form-row facts for key/value tables; retain column facts for matrices."""
    cells=normalized_cells(obj)
    if not cells:return []
    context_units=split_context_units(cells)
    if context_units is not None:return context_units
    is_form,caption=form_shape(cells)
    if is_form:return form_units(cells,caption)
    ncols=max(c['columns'][1] for c in cells)
    # A side-by-side table has its own row-label axis in each panel.
    # Only explicit label headers establish a new axis; do not infer it from values.
    label_cols={min(c['columns'][0] for c in cells)}
    label_ranges={}
    for c in cells:
        if c['header'] and re.sub(r'\s+','',c['text']) in {'항목','구분'}:
            label_cols.add(c['columns'][0])
            label_ranges[c['columns'][0]]=c['columns']
    # Join only adjacent, explicitly marked header fragments at the same
    # vertical level. Source cells are never merged or rewritten.
    marked=sorted((c for c in cells if c['header']),key=lambda c:(c['rows'],c['columns']))
    for a,b in zip(marked,marked[1:]):
        if (a['rows']==b['rows'] and a['columns'][1]==b['columns'][0]
                and len(clean(a['text']))==len(clean(b['text']))==1
                and clean(a['text'])+clean(b['text']) in {'구분','항목'}):
            label_cols.add(a['columns'][0])
            label_ranges[a['columns'][0]]=[a['columns'][0],b['columns'][1]]
    units=grouped_row_units(cells)
    for col in range(min(label_cols)+1,ncols):
        if col in label_cols:continue
        if any(left <= col < right for left,right in label_ranges.values()):continue
        label_col=max(axis for axis in label_cols if axis<col)
        headers=unique(clean(c['text']) for c in cells if c.get('header') and
                       c['columns'][0]<=col<c['columns'][1])
        lines=[]
        for c in sorted(cells,key=lambda c:(c['rows'][0],c['columns'][0])):
            if c.get('header') or not c['columns'][0]<=col<c['columns'][1]:continue
            label_end=label_ranges.get(label_col,[label_col,label_col+1])[1]
            label_cells=[label for label in cells_in_row(cells,c['rows'][0])
                         if label['columns'][0] < label_end and label['columns'][1] > label_col
                         and label['columns'][1] <= c['columns'][0]]
            labels=unique(clean(label['text']) for label in label_cells)
            value=clean(c.get('text'))
            if value:
                line=(' / '.join(labels)+': ' if labels else '')+value
                body_labels=[label for label in label_cells if clean(label['text'])]
                lines.append((line,cell_context(c,cells,body_labels)))
        if lines:
            units.append(SearchUnit(' / '.join(headers) or '열','\n'.join(unique(line for line,_ in lines)),
                                    layout='column_matrix',cell_lines=lines))
    if units:
        return units
    lines=[(clean(c['text']),cell_context(c,cells)) for c in cells if clean(c['text'])]
    return [SearchUnit('','\n'.join(unique(line for line,_ in lines)),layout='cell_text',cell_lines=lines)]


def table_units(obj):
    units=_table_units(obj)
    cells=normalized_cells(obj)
    headers=[c for c in cells if c['header'] and clean(c['text'])]
    # Numeric year headers establish a real column axis. An unlabelled form or
    # continuation table is not automatically a malformed numeric matrix.
    years=[h for h in headers if re.search(r"(?:19|20)\d{2}|[’'‘]\d{2}",h['text'])]
    issues=[]
    if len(years)>=2:
        covered={col for h in headers for col in range(*h['columns'])}
        uncovered=sorted({col for c in cells if not c['header'] and clean(c['text'])
                          for col in range(*c['columns']) if col not in covered})
        if uncovered:
            issues=[dict(code='body_columns_outside_header_coverage',
                         uncovered_columns=uncovered,
                         meaning='Retained body columns exceed explicit header coverage; '
                                 'possible fragmented cells. No inferred column assignment.')]
    crossed=[]
    for cell in cells:
        if cell['header'] or cell['columns'][1]-cell['columns'][0]<2:continue
        if not re.fullmatch(r'[△Δ▲+\-]?\s*[\d,]+(?:\.\d+)?(?:백만원|억원|원|명|개|건|%)?',clean(cell['text'])):continue
        above=[h for h in headers if h['rows'][1]<=cell['rows'][0]
               and min(h['columns'][1],cell['columns'][1])>max(h['columns'][0],cell['columns'][0])]
        if above and not any(h['columns'][0]<=cell['columns'][0] and cell['columns'][1]<=h['columns'][1] for h in above):
            crossed.append(cell['pointer'])
    if crossed:
        issues.append(dict(code='numeric_body_span_crosses_header_columns',
                           cell_json_pointers=crossed,
                           meaning='Numeric retained cells cross separate header columns without a containing header. Source-grid review required.'))
    for unit in units:
        if isinstance(unit,SearchUnit):
            unit.structure_issues=copy.deepcopy(issues)
    return units


def split_context_units(cells):
    """Repeat saved source-row ancestry with each row, including after length cuts.

    Runs only for the split-table annotations; never guesses ancestry here.
    If any nonblank body cell cannot be assigned once, retain the old projection.
    """
    labels=[c for c in cells if not c['header'] and c.get('split_row_context')]
    if not labels:return None
    units=[];covered=[]
    for label in labels:
        ctx=label['split_row_context']
        if ctx.get('version')!='split-numbered-context-1':return None
        left,right=ctx['panel_columns'];row=label['rows'][0]
        payload=[c for c in cells if not c['header'] and c['rows']==[row,row+1]
                 and left<=c['columns'][0] and c['columns'][1]<=right]
        if any(c['rows'][0] <= row < c['rows'][1] and c['rows'] != [row,row+1]
               for c in cells if not c['header'] and left<=c['columns'][0]<right):return None
        supers=unique(clean(c['text']) for c in cells if c['header']
                      and c['columns']==[left,right])
        path=[clean(v) for v in ctx.get('path_texts',[]) if clean(v)]
        if not path:return None
        context='\n'.join(x for x in [' / '.join(supers),'항목 경로: '+' > '.join(path)] if x)
        lines=[]
        for c in sorted(payload,key=lambda c:c['columns'][0]):
            covered.append(id(c))
            if c is label:continue
            headers=unique(clean(h['text']) for h in cells if h['header']
                           and h['columns'][0]<=c['columns'][0]<h['columns'][1]
                           and h['columns']!=[left,right])
            if clean(c['text']):
                line=(' / '.join(headers) or '열')+': '+clean(c['text'])
                lines.append((line,cell_context(c,cells,[label])))
        unit=SearchUnit(context,'\n'.join(line for line,_ in lines) if lines else clean(label['text']),
                        layout='split_row_context',cell_lines=lines)
        unit.row_context=copy.deepcopy(ctx)
        units.append(unit)
    expected=[id(c) for c in cells if not c['header'] and clean(c['text'])]
    if any(covered.count(i)!=1 for i in expected):return None
    return units

CONTENT_KEYS=('text','label','title','name','description','value','unit','percentage','date','year','display')

def explicit_table_rows(obj):
    """Read VLM row arrays only with a matching, explicitly scoped header."""
    items=obj.get('items',[])
    if not any(isinstance(x,dict) and x.get('type')=='table_row' for x in items):return None
    headers={};units=[];columns={};generation=0
    for item_index,item in enumerate(items):
        if not isinstance(item,dict):continue
        side=clean(item.get('side',''))
        cells=item.get('cells')
        if item.get('type')=='table_header' and isinstance(cells,list):
            generation+=1
            headers[side]=(generation,[clean(x) for x in cells],item_index)
        elif item.get('type')=='table_row' and isinstance(cells,list) and cells:
            values=[clean(x) for x in cells];entry=headers.get(side)
            header=entry[1] if entry else None
            if header and len(values)==len(header) and len(values)>=2:
                label=values[0]
                for ci,(title,value) in enumerate(zip(header[1:],values[1:]),1):
                    if value:
                        context=' / '.join(x for x in [side,title] if x)
                        refs={
                            'value':value, 'row_header_path':unique([label]),
                            'column_header_path':unique([side,title]),
                            'source_cell':{'json_pointer':f'/items/{item_index}/cells/{ci}'},
                            'row_header_sources':[{'json_pointer':f'/items/{item_index}/cells/0'}],
                            'column_header_sources':([{'json_pointer':f'/items/{entry[2]}/side'}] if side else [])
                                + [{'json_pointer':f'/items/{entry[2]}/cells/{ci}'}],
                        }
                        columns.setdefault((entry[0],ci,context),[]).append((label+': '+value,refs))
            else:
                # Preserve unbound rows without inventing a year/column relationship.
                units.append(SearchUnit(side,' / '.join(values),layout='unbound_table_row'))
        elif item.get('type') not in {'table_header','table_superheader','table_row'}:
            lines=item_lines(item)
            if lines:units.append('\n'.join(lines))
    units.extend(SearchUnit(context,'\n'.join(line for line,_ in lines),
                            layout='explicit_table_row',cell_lines=lines)
                 for (_,_,context),lines in columns.items())
    return units

def item_lines(item):
    if not isinstance(item,dict):return [clean(item)] if not isinstance(item,list) else sum((item_lines(x) for x in item),[])
    display=item.get('display')
    if display:
        return [clean(display)]
    parts=[]
    for key in ('date','year','label','title','name','text'):
        value=item.get(key)
        if isinstance(value,(str,int,float)) and clean(value) not in parts:parts.append(clean(value))
    value=item.get('value')
    if isinstance(value,(str,int,float)):
        number=clean(value)
        if not any(number in s for s in parts):parts.append(number)
    unit=clean(item.get('unit'))
    if unit and not any(s.endswith(unit) for s in parts):parts.append(unit)
    percent=clean(item.get('percentage'))
    if percent and not any(percent in s for s in parts):parts.append(percent)
    if not parts and isinstance(item.get('description'),str):parts.append(clean(item['description']))
    result=[': '.join(parts)] if parts else []
    for key in ('data','items','children','entries','events'):
        if isinstance(item.get(key),list):
            for child in item[key]:result.extend(item_lines(child))
    return result

def readable_units(obj):
    if isinstance(obj,list):return ['\n'.join(unique(sum((item_lines(x) for x in obj),[])))]
    if not isinstance(obj,dict):return []
    if normalized_cells(obj):
        # Context records with grid-like coordinates are not value cells, but
        # their original text must remain searchable as its own source window.
        notes=['\n'.join(item_lines(x)) for x in obj.get('items',[])
               if isinstance(x,dict) and x.get('type')=='context']
        return [x for x in notes if x]+table_units(obj)
    row_units=explicit_table_rows(obj)
    if row_units is not None:return row_units
    if not isinstance(obj.get('items'),list):return ['\n'.join(item_lines(obj))]
    items=obj['items']
    if any(isinstance(x,dict) and x.get('type')=='table' for x in items):
        units=[]
        for index,item in enumerate(items):
            if isinstance(item,dict) and item.get('type')=='table':
                for unit in readable_units(item):
                    if isinstance(unit,SearchUnit):
                        unit.table_pointer=f'/items/{index}'+getattr(unit,'table_pointer','')
                    units.append(unit)
            else:
                lines=item_lines(item)
                if lines:units.append('\n'.join(lines))
        return units
    lines=sum((item_lines(x) for x in items),[])
    names={x['id']:' / '.join(item_lines(x)) for x in items if isinstance(x,dict) and x.get('id')}
    for rel in obj.get('relationships',[]):
        a,b=names.get(rel.get('from')),names.get(rel.get('to'))
        if a and b:
            direction=' → ' if rel.get('directed') is True else ' — '
            suffix='（방향 미지정）' if rel.get('directed') is not True else ''
            lines.append('연결: '+a+direction+b+suffix)
    return ['\n'.join(unique(lines))] if lines else []

def paragraphs(text,max_chars):
    """Split at lines and repeat table context; never discard the source body."""
    context=getattr(text,'context','')
    body=getattr(text,'body',str(text))
    reserved=len(context)+1 if context else 0
    budget=max_chars-reserved
    if budget<40:
        raise ValueError('표 문맥이 청크 길이 제한에 비해 깁니다. --max-chars를 늘려주세요.')
    result=[];current=''
    for line in body.splitlines():
        if not line.strip():continue
        if len(line)>budget:
            if current:result.append(current);current=''
            # Prefer sentence boundaries, then whitespace. Every character is retained.
            start=0
            while start<len(line):
                end=min(len(line),start+budget)
                if end<len(line):
                    lower=start+budget//2
                    stops=[i+1 for i in range(lower,end) if line[i].isspace()]
                    if stops:end=stops[-1]
                result.append(line[start:end]);start=end
        elif current and len(current)+len(line)+1>budget:
            result.append(current);current=line
        else:current=(current+'\n'+line).strip()
    if current:result.append(current)
    return [(context+'\n'+piece).strip() if context else piece for piece in result]

def nearby_headings(record,records):
    y=record['bbox'][1];page=record['pdf_page'];found=[]
    for r in records:
        if r['pdf_page']!=page or r['bbox'][3]>y+2:continue
        text=clean(r.get('primary_text',''))
        if len(text)>150 or parse(text) is not None:continue
        if re.match(r'^(?:\d+[).]|[가-힣][.)])\s*',text):found.append((r['bbox'][3],text,r['block_id']))
    return sorted(found,reverse=True)[:2]

def table_above_context(record, records):
    """Find a nearby title and unit within the table column on the same page."""
    left, top, right, _ = record['bbox']
    candidates = []
    boundary = top - 40
    for other in records:
        if other['pdf_page'] != record['pdf_page'] or other['block_id'] == record['block_id']:
            continue
        x0, _, x1, bottom = other['bbox']
        if bottom > top + 2 or bottom < boundary or min(right, x1) <= max(left, x0):
            continue
        if other['kind'] == 'table':
            boundary = max(boundary, bottom)
            continue
        if not left <= (x0 + x1) / 2 <= right:
            continue
        label = clean(other.get('primary_text'))
        if re.fullmatch(r'[（(]?\s*단위\s*[:：]\s*(?:[^()（）]{1,40})[）)]?', label):
            candidates.append((bottom, 'unit', other, label))
        elif re.fullmatch(r"[❍○◦]\s*[가-힣A-Za-z].{0,79}", label):
            candidates.append((bottom, 'title', other, label))
        elif re.fullmatch(r'(?:\d+[).]|[가-힣][.)])\s*\S.{0,79}',label):
            candidates.append((bottom, 'numbered_title', other, label))
    context = {}
    for bottom, kind, other, label in sorted(candidates, key=lambda item: item[0], reverse=True):
        if bottom >= boundary:
            context.setdefault(kind, (other, label))
    return context


def projected_table_context(record, unit, piece, role, variant_id, nearby, anchors=None, records=()):
    """Export facts scoped to this projection and pointers into its saved extraction.

    Cell pointers address parsed primary/alternative extraction JSON. SourceAnchors
    replaces provisional windows with contiguous original-block ranges for N-02.
    """
    body_lines={clean(line) for line in piece.splitlines()}
    facts=[copy.deepcopy(fact) for line,fact in unit.cell_lines
           if clean(line) and all(clean(part) in body_lines for part in line.splitlines() if clean(part))]
    raw = {'file':'source_records.jsonl','block_id':record['block_id'],'field':'primary_text'}
    if role=='alternative':
        index=next(i for i,alt in enumerate(record['source_alternatives']) if alt['block_id']==variant_id)
        raw.update(field='text', alternative_index=index, alternative_block_id=variant_id)
    table_pointer=getattr(unit,'table_pointer','')
    raw['table_json_pointer']=table_pointer
    # These pointers address parsed primary/alternative extraction JSON, not
    # offsets in the rendered search sentence and not a verified PDF quotation.
    for fact in facts:
        for key in ('source_cell','row_header_sources','column_header_sources'):
            values=fact.get(key,[])
            if isinstance(values,dict):values=[values]
            for ref in values:
                ref.update(source_record=copy.deepcopy(raw),
                           original_block_id=record['block_id'])
                if 'json_pointer' in ref:
                    ref['json_pointer']=table_pointer+ref['json_pointer']
    refs=unique([record.get('source_ref'),*record.get('source_refs',[])])
    physical_ref=refs[0] if len(refs)==1 and not table_pointer else None
    table_id=(f"{record['doc_id']}:p{record['pdf_page']:04d}:{physical_ref}"
              if physical_ref else record['block_id']+table_pointer)
    result={'table_id':table_id, 'pdf_page':record['pdf_page'],
            'verification_status':'unverified', 'source_record':raw,
            'cells':facts, 'structure_issues':copy.deepcopy(getattr(unit,'structure_issues',[]))}
    missing_keys=[f['source_cell']['json_pointer'] for f in facts if
                  f.get('_header_absence_reasons',{}).get('row')=='retained_form_row_key_missing_or_ambiguous']
    if missing_keys:
        result['structure_issues'].append(dict(code='form_row_key_missing_or_ambiguous',
                                               cell_json_pointers=missing_keys,
                                               meaning='Retained form values have no unambiguous original row key. Do not invent a label.'))
    if physical_ref:
        result['source_ref']=physical_ref
    title=nearby.get('title') or nearby.get('numbered_title')
    if title:
        title_record,result['title']=title
        result['title_source']={'block_id':title_record['block_id'],'bbox_pdf_pt':title_record['bbox']}
    if 'unit' in nearby:
        unit_record,raw_unit=nearby['unit']
        result['unit']=re.sub(r'^[（(]?\s*단위\s*[:：]\s*','',raw_unit).rstrip('）)').strip()
        result['unit_source']={'block_id':unit_record['block_id'],'bbox_pdf_pt':unit_record['bbox'],
                               'text':raw_unit}
    if anchors is not None:
        augment_metadata(result, record, records, anchors)
    return result


def chart_common_context(record, records):
    """Page-wide survey-note candidates, linked to originals without rewriting text.

    A wide note must precede the first chart and contain an explicit numeric
    survey scope. A later scope boundary blocks inheritance. No model calls.
    """
    kinds={'diagram','quantitative_picture','visual_numeric_panel'}
    if record.get('kind') not in kinds:return []
    peers=[r for r in records if r['pdf_page']==record['pdf_page'] and r.get('kind') in kinds]
    if not peers:return []
    left=min(r['bbox'][0] for r in peers);right=max(r['bbox'][2] for r in peers)
    top=min(r['bbox'][1] for r in peers)
    scoped=[]
    for r in records:
        if r['pdf_page']!=record['pdf_page'] or r.get('kind') not in {'text','paragraph','list_item'}:continue
        text=r.get('primary_text','')
        if parse(text) is not None or len(text)>400:continue
        if not re.search(r'\d',text) or not re.search(r'응답|표본|조사|설문',text):continue
        b=r['bbox']
        if min(right,b[2])-max(left,b[0]) < .75*(right-left):continue
        if b[3]-b[1]>65:continue
        scoped.append(r)
    candidates=[r for r in scoped if 0<=top-r['bbox'][3]<=200]
    if not candidates:return []
    note=max(candidates,key=lambda r:r['bbox'][3])
    if any(note['bbox'][3]<r['bbox'][1]<record['bbox'][1] for r in scoped if r is not note):return []
    return [note]


def same_line_labels(record,records):
    """Recover a short left-hand label beside a numeric value, using geometry.

    No across-line/column joins, no punctuation repair or semantic corrections.
    All contributing records and their review flags are retained in the output.
    """
    text=clean(record.get('primary_text',''))
    if (record['kind'] not in {'text','list_item','paragraph'} or
            parse(text) is not None or not re.search(r'\d',text) or len(text)>120):return []
    b=record['bbox'];found=[]
    for r in records:
        if r['block_id']==record['block_id'] or r['pdf_page']!=record['pdf_page']:continue
        t=clean(r.get('primary_text',''));a=r['bbox']
        if (r['kind'] not in {'text','list_item','paragraph'} or parse(t) is not None or
                not 3<=len(t)<=100 or re.search(r'\d',t)):continue
        overlap=min(a[3],b[3])-max(a[1],b[1]);height=min(a[3]-a[1],b[3]-b[1])
        if height>0 and overlap/height>=.65 and 0<=b[0]-a[2]<=40:
            found.append(r)
    # Ambiguous adjacent labels are left separate for review.
    return found if len(found)==1 else []

def pack_native(chunks,max_chars):
    result=[]
    for c in chunks:
        eligible=lambda x:(x['search_projection']['role']=='primary' and
                          x['search_projection']['source_kind']=='text' and x['search_projection']['plain_text'])
        if (result and eligible(c) and eligible(result[-1]) and c['pdf_pages']==result[-1]['pdf_pages']
                and len(c['text'])+len(result[-1]['text'])+1<=max_chars
                and len(c['search_text'])+len(result[-1]['search_text'])+1<=max_chars):
            prev=result[-1]
            prev['text']+='\n'+c['text'];prev['search_text']+='\n'+c['search_text'];prev['char_count']=len(prev['text'])
            for key in ('source_block_ids','source_spans','source_record_ids','block_reviews','source_locators','structured_source_refs','original_source_spans'):
                prev[key]+=c[key]
            prev['review_required']=prev['review_required'] or c['review_required']
            if prev['review_required']:prev['answer_policy']='cite_with_uncertainty_do_not_resolve_conflicts'
            prev['chunk_id']=prev['doc_id']+':packed_'+hashlib.sha256(
                json.dumps(prev['source_spans'],sort_keys=True).encode()).hexdigest()[:20]
            prev['search_projection']['variant_source_block_ids']+=c['search_projection']['variant_source_block_ids']
        else:result.append(copy.deepcopy(c))
    return result


def prepare(folder,output,max_chars=1000,max_source_chars=4000,reviewed_repairs=None,source_pdf=None):
    root=Path(folder).resolve();out=Path(output).resolve()
    if out==root or (out.exists() and any(out.iterdir())):
        raise ValueError('새 빈 output 폴더를 지정하세요.')
    records=read(root/'source_records.jsonl')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8-sig'))
    if source_pdf:
        from pdf_header_geometry import validate_pdf
        validate_pdf(source_pdf,manifest['version_sha256'])
    original_blocks={b['block_id']:b for b in read(root/'blocks.jsonl')}
    input_blocks=copy.deepcopy(original_blocks)
    anchors=SourceAnchors(records,original_blocks)
    chunks=[];blocks=[];by_page=collections.defaultdict(list);unrendered=[]
    for r in records:
        primary=r.get('primary_text')
        if primary is None:
            raise ValueError('primary_text가 없는 원본입니다: '+r['block_id'])
        obj=parse(primary)
        units=readable_units(obj) if obj is not None else [primary]
        origin=original_blocks[r['block_id']]
        linked=same_line_labels(r,records) if obj is None else []
        contexts=nearby_headings(r,records) if obj is not None else []
        table_context = table_above_context(r, records) if r['kind'] == 'table' and obj is not None else {}
        common_chart_notes = chart_common_context(r,records)
        contributors = linked + [entry[0] for entry in table_context.values()] + common_chart_notes
        contributors = list({x['block_id']:x for x in contributors}.values())
        prefix=manifest['document_title']+'\n'
        if 'title' in table_context:
            contexts = []
            prefix += '표 소제목: ' + table_context['title'][1] + '\n'
        elif 'numbered_title' in table_context:
            contexts = []
            prefix += '표 소제목: ' + table_context['numbered_title'][1] + '\n'
        elif contexts:
            prefix += '관련 페이지 제목: ' + ' / '.join(x[1] for x in contexts) + '\n'
        if 'unit' in table_context:
            prefix += table_context['unit'][1] + '\n'
        if linked:prefix+='같은 줄의 항목: '+' / '.join(clean(x['primary_text']) for x in linked)+'\n'
        for note in common_chart_notes:prefix += '공통 조사조건: '+clean(note['primary_text'])+'\n'
        # Record titles repeat across a long structured record; no invented topic tags.
        titles=[]
        if isinstance(obj,dict):
            for item in obj.get('items',[]):
                if item.get('role') in ('title','chart_title') or item.get('type') in ('section_header','header'):
                    if isinstance(item.get('text'),str):titles.append(clean(item['text']))
        if titles:prefix+='제목: '+' / '.join(unique(titles))[:250]+'\n'
        variants=[('primary',r['block_id'],units)]
        alternative_units=[];alternative_ids=[];alternative_tables=[]
        for alt in r.get('source_alternatives',[]):
            text=alt.get('text','');parsed=parse(text)
            parts=readable_units(parsed) if parsed is not None else [text]
            if any(isinstance(x,SearchUnit) for x in parts):
                alternative_tables.append(('alternative',alt['block_id'],parts))
            else:
                alternative_units.extend(x for x in parts if clean(x))
                alternative_ids.append(alt['block_id'])
        variants.extend(alternative_tables)
        if alternative_units:variants.append(('alternative','|'.join(alternative_ids),['\n'.join(unique(alternative_units))]))
        if not any(clean(x) for _,_,vs in variants for x in vs):unrendered.append(r['block_id'])
        seen=set()
        for role,variant_id,values in variants:
            for ui,unit in enumerate(values):
                for piece in paragraphs(unit,max(100,max_chars-len(prefix))):
                    text=(prefix+piece).strip()
                    # Identical alternatives remain in raw records, but need no duplicate vector.
                    table_pointer=getattr(unit,'table_pointer','')
                    identity=(table_pointer,text)
                    if identity in seen:continue
                    seen.add(identity)
                    bid=r['block_id']+':search_'+hashlib.sha256((role+variant_id+table_pointer+text).encode()).hexdigest()[:16]
                    block=copy.deepcopy(origin)
                    block.update(block_id=bid,block_index=len(blocks),text=text,
                                 source_record_ref={'file':'source_records.jsonl','block_id':r['block_id']},
                                 text_origin='readable_projection_of_unverified_extraction')
                    if contributors:
                        components=copy.deepcopy(origin.get('source_components',[]))
                        for x in contributors:components+=copy.deepcopy(original_blocks[x['block_id']].get('source_components',[]))
                        boxes=[r['bbox']]+[x['bbox'] for x in contributors]
                        loc=copy.deepcopy(origin['source_locator'])
                        loc['bbox']=[min(b[0] for b in boxes),min(b[1] for b in boxes),
                                     max(b[2] for b in boxes),max(b[3] for b in boxes)]
                        block['source_locator']=loc;block['source_components']=components
                        block['review_required']=r['review_required'] or any(x['review_required'] for x in contributors)
                        block['answer_policy'] = (
                            'cite_with_uncertainty_do_not_resolve_conflicts'
                            if block['review_required'] else r['answer_policy'])
                    blocks.append(block);by_page[r['pdf_page']].append(text)
                    chunk={'schema_version':'rag-chunk/1','chunk_id':bid, 'doc_id':r['doc_id'],
                        'version_sha256':r['version_sha256'],'document_title':manifest['document_title'],
                        'title_verified_by_human':False,'source_url':manifest.get('source_url'),
                        'pdf_pages':[r['pdf_page']],'source_block_ids':[bid],
                        'source_spans':[{'block_id':bid,'pdf_page':r['pdf_page'],'start_char':0,'end_char':len(text),
                                         'source_locator':origin['source_locator']}],
                        'text':text,'search_text':unicodedata.normalize('NFKC',text),'char_count':len(text),
                        'chunker_version':VERSION,'verification_status':'unverified',
                        'review_required':r['review_required'],'answer_policy':r['answer_policy'],
                        'block_reviews':[{'block_id':bid,'review_required':r['review_required'],
                                         'review_reasons':r.get('review_reasons',[]),'answer_policy':r['answer_policy']}],
                        'source_record_ids':[r['block_id']],'source_records_file':'source_records.jsonl',
                        'original_source_spans':[],
                        'source_locators':copy.deepcopy(origin.get('source_components',[])),
                        'structured_source_refs':[{'file':'source_records.jsonl','block_id':r['block_id']}],
                        'search_projection':{'version':VERSION,'role':role,'source_kind':r['kind'],
                            'plain_text':obj is None,'table_layout':getattr(unit,'layout',None),'variant_source_block_ids':variant_id.split('|'),
                            'page_context_record_ids':[x[2] for x in contexts]},
                        'text_origin':'readable_projection_not_verbatim_pdf_quote'}
                    if common_chart_notes:
                        chunk['chart_context']={'version':'shared-chart-source-context-1',
                            'scope':'page_wide_chart_scope_candidate_unverified',
                            'verification_status':'unverified','shared_notes':[
                            {'text':note['primary_text'], 'source_span':{
                                'file':'original_blocks.jsonl','block_id':note['block_id'],
                                'pdf_page':note['pdf_page'],'start_char':0,
                                'end_char':len(original_blocks[note['block_id']]['text']),
                                'source_locator':copy.deepcopy(original_blocks[note['block_id']]['source_locator'])}}
                            for note in common_chart_notes]}
                        chunk['search_projection']['chart_context_record_ids']=[n['block_id'] for n in common_chart_notes]
                    if hasattr(unit,'row_context'):
                        chunk['search_projection']['split_row_context']=copy.deepcopy(unit.row_context)
                    if isinstance(unit,SearchUnit):
                        structured_context=projected_table_context(r,unit,piece,role,variant_id,table_context,anchors,records)
                        chunk['table_id']=structured_context['table_id']
                        chunk['table_context']=structured_context
                    if contributors:
                        chunk['source_spans'][0]['source_locator']=copy.deepcopy(block['source_locator'])
                        chunk['source_locators']=copy.deepcopy(block['source_components'])
                        chunk['review_required']=block['review_required'];chunk['answer_policy']=block['answer_policy']
                        chunk['source_record_ids'] += [x['block_id'] for x in contributors]
                        chunk['structured_source_refs'] += [{'file':'source_records.jsonl','block_id':x['block_id']} for x in contributors]
                        chunk['block_reviews'] += [{'block_id':bid,'source_record_id':x['block_id'],
                            'review_required':x['review_required'],'review_reasons':x.get('review_reasons',[]),
                            'answer_policy':x['answer_policy']} for x in contributors]
                        if linked:
                            chunk['search_projection']['same_line_context_record_ids']=[x['block_id'] for x in linked]
                        if table_context:
                            chunk['search_projection']['table_context_record_ids'] = {
                                kind: entry[0]['block_id'] for kind, entry in table_context.items()
                                }
                    for source_id in dict.fromkeys(chunk['source_record_ids']):
                        raw_block=original_blocks[source_id]
                        chunk['original_source_spans'].append({
                            'file':'original_blocks.jsonl', 'block_id':source_id,
                            'pdf_page':r['pdf_page'], 'start_char':0,
                            'end_char':len(raw_block['text']),
                            'source_locator':copy.deepcopy(raw_block['source_locator']),
                            'scope':'source_block_context_not_rendered_text_alignment'})
                    chunks.extend(anchors.anchor(chunk,piece,max_source_chars))
    # Do not pack independent source windows: the unchanged N-02 contract
    # requires each chunk to reconstruct from a contiguous page region.
    unique_chunks={}
    identical_chunks=0
    for chunk in chunks:
        key=chunk['chunk_id']
        if key in unique_chunks:
            if unique_chunks[key]!=chunk:
                raise ValueError('Conflicting chunks share an original-source ID: '+key)
            identical_chunks+=1
        else:
            unique_chunks[key]=chunk
    chunks=list(unique_chunks.values())
    out.mkdir(parents=True)
    shutil.copyfile(root/'source_records.jsonl',out/'source_records.jsonl')
    shutil.copyfile(root/'blocks.jsonl',out/'original_blocks.jsonl')
    manifest=copy.deepcopy(manifest);manifest.setdefault('metadata',{})['search_projection_version']=VERSION
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    # The canonical source inventory is never replaced with search projections.
    write(out/'blocks.jsonl',list(original_blocks.values()))
    write(out/'search_projection_blocks.jsonl',blocks)
    write(out/'chunks.jsonl',chunks)
    if (root/'pages.jsonl').is_file():
        shutil.copyfile(root/'pages.jsonl',out/'pages.jsonl')
    else:
        source_pages=collections.defaultdict(list)
        for b in original_blocks.values():source_pages[b['pdf_page']].append(b['text'])
        write(out/'pages.jsonl',[{'doc_id':manifest['doc_id'],'version_sha256':manifest['version_sha256'],
            'pdf_page':p,'text':'\n'.join(source_pages[p]),'char_count':len('\n'.join(source_pages[p]))}
            for p in range(1,manifest['page_count']+1)])
    report={'version':VERSION,'source_records':len(records),'chunks':len(chunks),
        'primary_chunks':sum(c['search_projection']['role']=='primary' for c in chunks),
        'alternative_chunks':sum(c['search_projection']['role']=='alternative' for c in chunks),
        'review_chunks':sum(c['review_required'] for c in chunks),
        'source_records_byte_identical':(root/'source_records.jsonl').read_bytes()==(out/'source_records.jsonl').read_bytes(),
        'original_blocks_byte_identical':(root/'blocks.jsonl').read_bytes()==(out/'original_blocks.jsonl').read_bytes(),
        'source_span_contract':'text reconstructs from original blocks; readable projection retained in search_text',
        'canonical_blocks_byte_identical':(root/'blocks.jsonl').read_bytes()==(out/'blocks.jsonl').read_bytes(),
        'input_original_blocks_unchanged':all(original_blocks[key]==value for key,value in input_blocks.items()),
        'retained_original_alternative_blocks_added':len(anchors.added_alternative_block_ids),
        'rag_compatibility_requirement':'unchanged N-02 contiguous source contract',
        'max_source_chars_target':max_source_chars,
        'source_windows_exceeding_target':sum(c['search_projection'].get('source_window_exceeds_target',False) for c in chunks),
        'identical_source_chunks_reused':identical_chunks,
        'unrendered_records_preserved_in_source_records':unrendered,
        'table_layout_chunks':dict(collections.Counter(c['search_projection']['table_layout'] for c in chunks if c['search_projection'].get('table_layout'))),
        'automatic_spelling_corrections':0,'model_calls':0,'semantic_accuracy':'unverified'}
    (out/'search_prepare_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if reviewed_repairs:
        from reviewed_table_repairs import apply_reviewed_repairs
        repair_report=apply_reviewed_repairs(out,reviewed_repairs)
        final_chunks=read(out/'chunks.jsonl')
        report.update(reviewed_table_repairs=repair_report,
                      chunks=repair_report['output_chunks'],
                      source_records=repair_report['output_source_records'],
                      primary_chunks=sum(c['search_projection']['role']=='primary' for c in final_chunks),
                      alternative_chunks=sum(c['search_projection']['role']=='alternative' for c in final_chunks),
                      review_chunks=sum(c['review_required'] for c in final_chunks),
                      source_records_byte_identical=(root/'source_records.jsonl').read_bytes()==(out/'source_records.jsonl').read_bytes(),
                      canonical_blocks_byte_identical=(root/'blocks.jsonl').read_bytes()==(out/'blocks.jsonl').read_bytes(),
                      table_layout_chunks=dict(collections.Counter(c['search_projection']['table_layout'] for c in final_chunks if c['search_projection'].get('table_layout'))))
        (out/'search_prepare_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if source_pdf:
        from pdf_header_geometry import apply_pdf_header_links
        report['pdf_header_geometry']=apply_pdf_header_links(out,source_pdf)
        final_chunks=read(out/'chunks.jsonl')
        report['review_chunks']=sum(c['review_required'] for c in final_chunks)
        (out/'search_prepare_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--max-chars',type=int,default=1000)
    p.add_argument('--max-source-chars',type=int,default=4000,
                   help='Target original-window characters; a single atomic table cell/row may exceed it')
    p.add_argument('--reviewed-table-repairs',help='Explicit PDF-reviewed linkage plan; original block hashes must match')
    p.add_argument('--source-pdf',help='Optional hash-matched original PDF for conservative grid-based header links; requires PyMuPDF and NumPy')
    a=p.parse_args()
    if a.max_chars<500:p.error('max-chars >=500')
    if a.max_source_chars<500:p.error('max-source-chars >=500')
    print(json.dumps(prepare(a.input,a.output,a.max_chars,a.max_source_chars,a.reviewed_table_repairs,a.source_pdf),ensure_ascii=False,indent=2))
if __name__=='__main__':main()

