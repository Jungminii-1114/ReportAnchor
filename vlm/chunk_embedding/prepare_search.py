"""Rebuild readable retrieval chunks from saved v13 source records; no inference."""
import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import unicodedata

VERSION='readable-search/5-split-row-context'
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
    def __new__(cls, context, body, layout='form_row'):
        context=clean_context(context)
        value=(context+'\n'+body).strip() if context else body.strip()
        obj=super().__new__(cls,value)
        obj.context=context
        obj.body=body
        obj.layout=layout
        return obj

def clean_context(text):
    return '\n'.join(unique(clean(line) for line in text.splitlines()))

def normalized_cells(obj):
    """Accept stored canonical cells, Docling cells, and VLM table-cell items."""
    raw=obj.get('cells')
    if raw is None:raw=obj.get('table_cells')
    if raw is None and isinstance(obj.get('items'),list):
        raw=[i for i in obj['items'] if isinstance(i,dict) and i.get('type')!='table' and
             ((isinstance(i.get('rows'),list) and isinstance(i.get('columns'),list)) or
              (isinstance(i.get('row_range'),list) and isinstance(i.get('column_range'),list)) or
              ('row' in i and ('col' in i or 'column' in i)))]
    if not raw and isinstance(obj.get('rows'),list):
        raw=[]
        for ri,row in enumerate(obj['rows']):
            if isinstance(row,dict) and isinstance(row.get('cells'),list):
                for ci,cell in enumerate(row['cells']):
                    copy_cell=dict(cell);copy_cell.setdefault('row',row.get('row_index',ri))
                    copy_cell.setdefault('col',cell.get('column_index',ci));raw.append(copy_cell)
        if not raw and all(isinstance(row,list) for row in obj['rows']):
            header_rows=obj.get('header_rows',[])
            matrix=[*header_rows,*obj['rows']]
            raw=[{'row':ri,'col':ci,'text':str(value),'header':ri<len(header_rows)}
                 for ri,row in enumerate(matrix) for ci,value in enumerate(row)]
    if not raw and isinstance(obj.get('data'),list) and all(isinstance(row,list) for row in obj['data']):
        raw=[{'row':ri,'col':ci,'text':str(value),'header':False}
             for ri,row in enumerate(obj['data']) for ci,value in enumerate(row)]
    if not raw:return []
    cells=[]
    for c in raw:
        text=str(c.get('text',''))
        if 'rows' in c and 'columns' in c:
            rows,cols=c['rows'],c['columns']
        elif 'row_range' in c and 'column_range' in c:
            rows,cols=c['row_range'],c['column_range']
        elif 'start_row_offset_idx' in c:
            rows=[c['start_row_offset_idx'],c['end_row_offset_idx']]
            cols=[c['start_col_offset_idx'],c['end_col_offset_idx']]
        elif 'row' in c and ('col' in c or 'column' in c):
            row=c['row'];col=c.get('col',c.get('column'))
            rows=[row,row+c.get('rowspan',c.get('row_span',1))]
            cols=[col,col+c.get('colspan',c.get('col_span',1))]
        else:
            raise ValueError('표 셀의 행·열 범위를 확인할 수 없습니다.')
        if (len(rows)!=2 or len(cols)!=2 or any(type(v) is not int for v in [*rows,*cols])
                or min(*rows,*cols)<0 or rows[1]<=rows[0] or cols[1]<=cols[0]):
            raise ValueError('표 셀의 행·열 범위가 잘못됐습니다.')
        cells.append({'rows':list(rows),'columns':list(cols),'text':text,
            'split_row_context':copy.deepcopy(c.get('split_row_context')),
            'header':bool(c.get('header',c.get('is_header',c.get('column_header',c.get('role')=='column_header'))))})
    return cells

def cells_in_row(cells,row):
    return sorted((c for c in cells if c['rows'][0]<=row<c['rows'][1]),key=lambda c:c['columns'][0])

def form_shape(cells):
    """Distinguish form rows from true column-header matrices using span layout."""
    ncols=max(c['columns'][1] for c in cells);nrows=max(c['rows'][1] for c in cells)
    first=cells_in_row(cells,0);caption=None
    if (len(first)==2 and any(c['header'] for c in first) and
            first[0]['columns'][0]==0 and 0<len(clean(first[0]['text']))<=40 and
            0<len(clean(first[1]['text']))<=180 and
            first[1]['columns'][1]-first[1]['columns'][0]>=2 and
            first[1]['columns'][1]-first[1]['columns'][0]>=ncols/2):
        caption=': '.join(clean(c['text']) for c in first)
    rows=[cells_in_row(cells,row) for row in range(1 if caption else 0,nrows)]
    # A band of three or more short column headers indicates a matrix.
    column_bands=any(len(row)>=3 and all(c['header'] and len(clean(c['text']))<=60 for c in row)
                     for row in rows)
    repeated_pairs=any(len(row)>=5 for row in rows)
    long_form=(ncols<=4 and sum(bool(row) and len(clean(row[-1]['text']))>100
                                and len(row)<=3 for row in rows)>=max(1,len(rows)//2))
    return (not column_bands and ((caption is not None and repeated_pairs) or long_form)),caption

def form_units(cells,caption):
    units=[];nrows=max(c['rows'][1] for c in cells)
    for rownum in range(1 if caption else 0,nrows):
        row=cells_in_row(cells,rownum)
        if not row or not any(c['rows'][0]==rownum for c in row):continue
        first=row[0]
        if first['columns'][0]!=0 or len(clean(first['text']))>120:
            units.append(SearchUnit(caption or '', '\n'.join(c['text'] for c in row)))
            continue
        labels=[clean(first['text'])];payload=row[1:]
        # An odd payload begins with a shared row field before repeated key/value pairs.
        if len(payload)>=3 and len(payload)%2==1 and len(clean(payload[0]['text']))<=60:
            labels.append(clean(payload.pop(0)['text']))
        context='\n'.join(x for x in [caption,' / '.join(unique(labels))] if x)
        if not payload:
            units.append(SearchUnit(caption or '',first['text']));continue
        if len(payload)%2==0 and all(0<len(clean(payload[i]['text']))<=60 for i in range(0,len(payload),2)):
            pairs=[(clean(payload[i]['text']),payload[i+1]['text']) for i in range(0,len(payload),2)]
            if len(pairs)==1:
                key,value=pairs[0]
                units.append(SearchUnit(context+' / '+key,value))
            else:
                units.append(SearchUnit(context,'\n'.join(k+': '+clean(v) for k,v in pairs)))
        else:
            units.append(SearchUnit(context,'\n'.join(c['text'] for c in payload)))
    return units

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
        body=[k+': '+v for k,v in pairs if v and k+': '+v not in identifiers]
        units.append(SearchUnit('\n'.join(identifiers),'\n'.join(body),layout='grouped_row'))
    return units

def table_units(obj):
    """Use form-row facts for key/value tables; retain column facts for matrices."""
    cells=normalized_cells(obj)
    if not cells:return []
    context_units=split_context_units(cells)
    if context_units is not None:return context_units
    is_form,caption=form_shape(cells)
    if is_form:return form_units(cells,caption)
    ncols=max(c['columns'][1] for c in cells)
    def at(row,col):
        return unique(clean(c['text']) for c in cells if c['rows'][0]<=row<c['rows'][1]
                      and c['columns'][0]<=col<c['columns'][1])
    # A side-by-side table has its own row-label axis in each panel.
    # Only explicit label headers establish a new axis; do not infer it from values.
    label_cols={0}
    for c in cells:
        if c['header'] and re.sub(r'\s+','',c['text']) in {'항목','구분'}:
            label_cols.add(c['columns'][0])
    units=grouped_row_units(cells)
    for col in range(1,ncols):
        if col in label_cols:continue
        label_col=max(axis for axis in label_cols if axis<col)
        headers=unique(clean(c['text']) for c in cells if c.get('header') and
                       c['columns'][0]<=col<c['columns'][1])
        lines=[]
        for c in sorted(cells,key=lambda c:(c['rows'][0],c['columns'][0])):
            if c.get('header') or not c['columns'][0]<=col<c['columns'][1]:continue
            labels=at(c['rows'][0],label_col)
            value=clean(c.get('text'))
            if value:lines.append((' / '.join(labels)+': ' if labels else '')+value)
        if lines:units.append(SearchUnit(' / '.join(headers) or '열','\n'.join(unique(lines)),layout='column_matrix'))
    return units or [SearchUnit('','\n'.join(unique(clean(c.get('text')) for c in cells)),layout='cell_text')]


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
            if clean(c['text']):lines.append((' / '.join(headers) or '열')+': '+clean(c['text']))
        unit=SearchUnit(context,'\n'.join(lines) if lines else clean(label['text']),layout='split_row_context')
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
    for item in items:
        if not isinstance(item,dict):continue
        side=clean(item.get('side',''))
        cells=item.get('cells')
        if item.get('type')=='table_header' and isinstance(cells,list):
            generation+=1
            headers[side]=(generation,[clean(x) for x in cells])
        elif item.get('type')=='table_row' and isinstance(cells,list) and cells:
            values=[clean(x) for x in cells];entry=headers.get(side)
            header=entry[1] if entry else None
            if header and len(values)==len(header) and len(values)>=2:
                label=values[0]
                for ci,(title,value) in enumerate(zip(header[1:],values[1:]),1):
                    if value:
                        context=' / '.join(x for x in [side,title] if x)
                        columns.setdefault((entry[0],ci,context),[]).append(label+': '+value)
            else:
                # Preserve unbound rows without inventing a year/column relationship.
                units.append(SearchUnit(side,' / '.join(values),layout='unbound_table_row'))
        elif item.get('type') not in {'table_header','table_superheader','table_row'}:
            lines=item_lines(item)
            if lines:units.append('\n'.join(lines))
    units.extend(SearchUnit(context,'\n'.join(lines),layout='explicit_table_row')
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
    if normalized_cells(obj):return table_units(obj)
    row_units=explicit_table_rows(obj)
    if row_units is not None:return row_units
    if not isinstance(obj.get('items'),list):return ['\n'.join(item_lines(obj))]
    items=obj['items']
    if any(isinstance(x,dict) and x.get('type')=='table' for x in items):
        units=[]
        for item in items:
            if isinstance(item,dict) and item.get('type')=='table':
                units.extend(readable_units(item))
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
    context = {}
    for bottom, kind, other, label in sorted(candidates, key=lambda item: item[0], reverse=True):
        if bottom >= boundary:
            context.setdefault(kind, (other, label))
    return context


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
        if result and eligible(c) and eligible(result[-1]) and c['pdf_pages']==result[-1]['pdf_pages'] and len(c['text'])+len(result[-1]['text'])+1<=max_chars:
            prev=result[-1]
            prev['text']+='\n'+c['text'];prev['search_text']+='\n'+c['search_text'];prev['char_count']=len(prev['text'])
            for key in ('source_block_ids','source_spans','source_record_ids','block_reviews','source_locators','structured_source_refs'):
                prev[key]+=c[key]
            prev['review_required']=prev['review_required'] or c['review_required']
            if prev['review_required']:prev['answer_policy']='cite_with_uncertainty_do_not_resolve_conflicts'
            prev['chunk_id']=prev['doc_id']+':packed_'+hashlib.sha256((''.join(prev['source_block_ids'])).encode()).hexdigest()[:20]
            prev['search_projection']['variant_source_block_ids']+=c['search_projection']['variant_source_block_ids']
        else:result.append(copy.deepcopy(c))
    return result


def prepare(folder,output,max_chars=1000):
    root=Path(folder).resolve();out=Path(output).resolve()
    if out==root or (out.exists() and any(out.iterdir())):
        raise ValueError('새 빈 output 폴더를 지정하세요.')
    records=read(root/'source_records.jsonl')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8-sig'))
    original_blocks={b['block_id']:b for b in read(root/'blocks.jsonl')}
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
        contributors = linked + [entry[0] for entry in table_context.values()]
        prefix=manifest['document_title']+'\n'
        if 'title' in table_context:
            contexts = []
            prefix += '표 소제목: ' + table_context['title'][1] + '\n'
        elif contexts:
            prefix += '관련 페이지 제목: ' + ' / '.join(x[1] for x in contexts) + '\n'
        if 'unit' in table_context:
            prefix += table_context['unit'][1] + '\n'
        if linked:prefix+='같은 줄의 항목: '+' / '.join(clean(x['primary_text']) for x in linked)+'\n'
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
                    if text in seen:continue
                    seen.add(text)
                    bid=r['block_id']+':search_'+hashlib.sha256((role+variant_id+text).encode()).hexdigest()[:16]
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
                        'source_locators':copy.deepcopy(origin.get('source_components',[])),
                        'structured_source_refs':[{'file':'source_records.jsonl','block_id':r['block_id']}],
                        'search_projection':{'version':VERSION,'role':role,'source_kind':r['kind'],
                            'plain_text':obj is None,'table_layout':getattr(unit,'layout',None),'variant_source_block_ids':variant_id.split('|'),
                            'page_context_record_ids':[x[2] for x in contexts]},
                        'text_origin':'readable_projection_not_verbatim_pdf_quote'}
                    if hasattr(unit,'row_context'):
                        chunk['search_projection']['split_row_context']=copy.deepcopy(unit.row_context)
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
                                kind: entry[0]['block_id'] for kind, entry in table_context.items()}
                    chunks.append(chunk)
    chunks=pack_native(chunks,max_chars)
    out.mkdir(parents=True)
    shutil.copyfile(root/'source_records.jsonl',out/'source_records.jsonl')
    manifest=copy.deepcopy(manifest);manifest.setdefault('metadata',{})['search_projection_version']=VERSION
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    write(out/'blocks.jsonl',blocks);write(out/'chunks.jsonl',chunks)
    write(out/'pages.jsonl',[{'doc_id':manifest['doc_id'],'version_sha256':manifest['version_sha256'],
        'pdf_page':p,'text':'\n'.join(by_page[p]),'char_count':len('\n'.join(by_page[p]).strip()),'text_origin':VERSION} for p in range(1,manifest['page_count']+1)])
    report={'version':VERSION,'source_records':len(records),'chunks':len(chunks),
        'primary_chunks':sum(c['search_projection']['role']=='primary' for c in chunks),
        'alternative_chunks':sum(c['search_projection']['role']=='alternative' for c in chunks),
        'review_chunks':sum(c['review_required'] for c in chunks),
        'source_records_byte_identical':(root/'source_records.jsonl').read_bytes()==(out/'source_records.jsonl').read_bytes(),
        'unrendered_records_preserved_in_source_records':unrendered,
        'table_layout_chunks':dict(collections.Counter(c['search_projection']['table_layout'] for c in chunks if c['search_projection'].get('table_layout'))),
        'automatic_spelling_corrections':0,'model_calls':0,'semantic_accuracy':'unverified'}
    (out/'search_prepare_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--max-chars',type=int,default=1000)
    a=p.parse_args()
    if a.max_chars<500:p.error('max-chars >=500')
    print(json.dumps(prepare(a.input,a.output,a.max_chars),ensure_ascii=False,indent=2))
if __name__=='__main__':main()

