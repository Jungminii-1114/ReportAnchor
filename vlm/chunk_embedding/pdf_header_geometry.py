"""Opt-in conservative header linkage recovery from a hash-matched PDF grid.

Only single-band headers with explicit blank cells qualify. Original extraction
cells, text, spans and approval state are never rewritten. Raster evidence is
saved separately; recovered links still require review.
"""
import copy
import hashlib
import json
from pathlib import Path


def validate_pdf(path, expected_sha256):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('Source PDF hash differs from the bridge document')


def groups(mask):
    import numpy as np
    indexes = np.flatnonzero(mask)
    if not len(indexes):
        return []
    return [(int(g[0]), int(g[-1])) for g in np.split(indexes, np.where(np.diff(indexes)>1)[0]+1)]


def grid_evidence(image, column_count):
    """Require agreeing line topology at two darkness thresholds, not OCR text."""
    proofs=[]
    for threshold in (160, 200):
        dark=image < threshold
        horizontal=[g for g in groups(dark.mean(axis=1)>.85) if g[1]-g[0]<10]
        if len(horizontal)<3 or horizontal[0][0]>12:
            return None
        top, header_end, bottom=horizontal[0][1],horizontal[1][1],horizontal[-1][0]
        if header_end-top<18 or bottom-header_end<30:
            return None
        body=dark[header_end+5:bottom-5]
        vertical=[g for g in groups(body.mean(axis=0)>.65)
                  if g[1]-g[0]<10 and g[0]>12 and g[1]<image.shape[1]-12]
        if len(vertical)!=column_count-1:
            return None
        xs=[(a+b)//2 for a,b in vertical]
        band=dark[top+4:header_end-4]
        states=[];coverage=[]
        for x in xs:
            line=band[:,max(0,x-1):x+2].mean(axis=1)>.5
            ratio=float(line.mean())
            runs=groups(line)
            longest=max((b-a+1 for a,b in runs),default=0)/len(line)
            state='absent' if ratio<.30 and longest<.35 else 'present' if ratio>.75 and longest>.75 else 'ambiguous'
            states.append(state);coverage.append(round(ratio,4))
        if 'ambiguous' in states:
            return None
        proofs.append(dict(threshold=threshold,separator_pixels=xs,header_separator_states=states,
                           header_dark_coverage=coverage,header_band_pixels=[top,header_end]))
    if proofs[0]['header_separator_states']!=proofs[1]['header_separator_states']:
        return None
    if any(abs(a-b)>3 for a,b in zip(proofs[0]['separator_pixels'],proofs[1]['separator_pixels'])):
        return None
    return proofs


def eligible_extensions(cells):
    if not cells:
        return []
    headers=sorted((c for c in cells if c['header']),key=lambda c:c['columns'][0])
    if not headers or any(c['rows']!=[0,1] for c in headers):
        return []
    # No gaps, overlaps, inferred multi-row bands, or missing explicit cells.
    ncols=max(c['columns'][1] for c in cells)
    if headers[0]['columns'][0]!=0 or headers[-1]['columns'][1]!=ncols:
        return []
    if any(a['columns'][1]!=b['columns'][0] for a,b in zip(headers,headers[1:])):
        return []
    if any(c['rows'][0]==0 and not c['header'] for c in cells):
        return []
    candidates=[]
    for i,h in enumerate(headers):
        if not h['text'].strip():
            continue
        blanks=[]
        for following in headers[i+1:]:
            if following['text'].strip():
                break
            blanks.append(following)
        if blanks:
            candidates.append((h,h['columns'][1],blanks[-1]['columns'][1],ncols))
    return candidates


def apply_pdf_header_links(folder, source_pdf):
    import fitz
    import numpy as np
    from prepare_search import normalized_cells, cell_reference
    from source_anchors import SourceAnchors
    from reviewed_table_repairs import read, write, force_review, identify
    from table_context_contract import bind_cell_units

    root=Path(folder)
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8-sig'))
    validate_pdf(source_pdf,manifest['version_sha256'])
    chunks=read(root/'chunks.jsonl');records=read(root/'source_records.jsonl')
    blocks={b['block_id']:b for b in read(root/'blocks.jsonl')}
    anchors=SourceAnchors(records,blocks)
    cache={};repairs=[];changed=set();unique=set()
    with fitz.open(source_pdf) as pdf:
        for index,chunk in enumerate(chunks):
            ctx=chunk.get('table_context') or {}; source=ctx.get('source_record') or {}
            # Whole-table primary extraction only. Alternatives and nested tables
            # need independent geometry alignment and are deliberately skipped.
            if source.get('field')!='primary_text' or source.get('table_json_pointer') or 'alternative_index' in source:
                continue
            bid=source.get('block_id');record=anchors.records.get(bid)
            if not record:
                continue
            if bid not in cache:
                raw,_,obj,_=anchors.field(record)
                try:
                    cells=normalized_cells(obj) if isinstance(obj,dict) else []
                except (ValueError,TypeError,KeyError):
                    cells=[]
                candidates=eligible_extensions(cells)
                locator=blocks[bid]['source_locator'];box=locator.get('bbox')
                found=[]
                if candidates and locator.get('coordinate_space')=='pymupdf_unrotated_page' and box:
                    page=pdf[record['pdf_page']-1]
                    if not page.rotation and fitz.Rect(box).is_valid and page.rect.contains(fitz.Rect(box)):
                        pix=page.get_pixmap(matrix=fitz.Matrix(3,3),clip=fitz.Rect(box),colorspace=fitz.csGRAY,alpha=False)
                        image=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width)
                        proof=grid_evidence(image,candidates[0][3])
                        if proof:
                            states=proof[0]['header_separator_states']
                            for header,start,end,ncols in candidates:
                                if all(states[k-1]=='absent' for k in range(start,end)) and (end==ncols or states[end-1]=='present'):
                                    ref=cell_reference(header);ref['source_record']=copy.deepcopy(source)
                                    if not anchors.cell(ref):
                                        continue
                                    sp=ref['source_span'];text=blocks[sp['block_id']]['text'][sp['start_char']:sp['end_char']]
                                    item=dict(block_id=bid,pdf_page=record['pdf_page'],header_source=ref,
                                              recovered_column_range=[header['columns'][0],end],
                                              previously_unbound_columns=[start,end],raster_proof=proof,
                                              original_block_text_sha256=hashlib.sha256(blocks[bid]['text'].encode()).hexdigest())
                                    item['proof_id']='pdf-header-'+hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()[:16]
                                    repairs.append(item);found.append((start,end,ref,text,item['proof_id']))
                cache[bid]=found
            for start,end,ref,text,proof_id in cache[bid]:
                for fact in ctx.get('cells',[]):
                    cell=fact['source_cell'];cols=cell.get('column_range',[]);rows=cell.get('row_range',[])
                    if (fact.get('column_header_sources') or not fact.get('row_header_sources')
                        or len(cols)!=2 or len(rows)!=2 or rows[0]<1
                        or not start<=cols[0]<cols[1]<=end
                        or cell['source_span']['block_id']!=ref['source_span']['block_id']):
                        continue
                    fact['column_header_sources']=[copy.deepcopy(ref)]
                    fact['column_header_path']=[text]
                    fact['display_column_header_path']=[text]
                    fact.setdefault('header_status',{})['column']={'status':'anchored'}
                    fact['source_link_repair']=dict(status='header_linkage_restored_from_pdf_grid',
                        review_origin='original_pdf_raster_grid_check',plan_id=proof_id,
                        human_approved=False,original_text_unchanged=True)
                    unique.add((cell['source_span']['block_id'],cell['source_span']['start_char'],cell['source_span']['end_char']))
                    changed.add(index)
            if index in changed:
                bind_cell_units(ctx,anchors)
                force_review(chunk,'pdf_grid_header_linkage_requires_review')
                identify(chunk)
    report=dict(source_pdf_sha256=manifest['version_sha256'],restored_unique_cells=len(unique),
                changed_chunks=len(changed),proofs=repairs,model_calls=0,
                original_extraction_unchanged=True,human_approval_claimed=False)
    write(root/'chunks.jsonl',chunks)
    (root/'header_geometry_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report
