"""Complete partially intersected OCR blocks; geometry is not text validation."""


def _area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])


def _intersection(a, b):
    return _area([max(a[0], b[0]), max(a[1], b[1]),
                  min(a[2], b[2]), min(a[3], b[3])])


def _crossing_bottom_lines(page, box, excluded):
    """Find text-like ink crossing the bottom edge, without relying on OCR."""
    import numpy as np
    import pymupdf
    from scipy import ndimage

    x0, _, x1, edge = box
    scale = 2
    strip = pymupdf.Rect(x0, edge-18, x1, edge+18) & page.rect
    if strip.is_empty:
        return []
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=strip,
                          colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    background = ndimage.maximum_filter(gray, size=9)
    ink = (gray < 210) & (background.astype(np.int16)-gray > 30)
    for box in excluded:
        x0, y0, x1, y1 = (pymupdf.Rect(box)*pymupdf.Matrix(scale, scale)).irect
        x0, x1 = max(0, x0-pix.x), min(pix.width, x1-pix.x)
        y0, y1 = max(0, y0-pix.y), min(pix.height, y1-pix.y)
        if x0 < x1 and y0 < y1:
            ink[y0:y1, x0:x1] = False

    # Bridge a one-pixel gap in the projection, then measure each ink band.
    rows = ink.sum(axis=1) >= 6*scale
    rows[1:-1] |= rows[:-2] & rows[2:]
    lines = []
    for (run,) in ndimage.find_objects(ndimage.label(rows)[0]):
        top, bottom = (run.start+pix.y)/scale, (run.stop+pix.y)/scale
        if not (top <= edge-.5 and bottom >= edge+.5 and 2.5 <= bottom-top <= 16):
            continue
        ys, xs = np.nonzero(ink[run])
        if np.unique(xs).size < 24*scale:
            continue
        # A solid horizontal rule has ink across most of its bounding box.
        if xs.size >= .65*(run.stop-run.start)*(xs.max()-xs.min()+1):
            continue
        lines.append([(xs.min()+pix.x)/scale, (ys.min()+run.start+pix.y)/scale,
                      (xs.max()+pix.x+1)/scale, (ys.max()+run.start+pix.y+1)/scale])
    return lines


def repair_bottom_edge(page, region, blockers, margins):
    """Expand vertically when raster evidence shows a clipped last body line."""
    original = region['input_bbox']
    visuals = [r['input_bbox'] for r in blockers]
    excluded = visuals + margins + [m['bbox'] for m in region.get('context_masks', [])]
    lines = _crossing_bottom_lines(page, original, excluded)
    if not lines:
        return
    proposed = [*original[:3], min(page.rect.y1, max(line[3] for line in lines)+3)]
    blocked = [r['region_id'] for r in blockers
               if _intersection(proposed, r['input_bbox']) > _intersection(original, r['input_bbox'])+.01]
    if any(_intersection(proposed, b) > _intersection(original, b)+.01 for b in margins):
        blocked.append('page_header_or_footer')
    evidence = region['evidence']
    evidence['bottom_edge_pixel_check'] = {
        'original_input_bbox': list(original), 'proposed_input_bbox': proposed,
        'crossing_line_boxes': lines, 'blocked_by': blocked,
        'semantic_accuracy': 'unverified'}
    if blocked:
        region['reason'].append('bottom_text_boundary_conflict_requires_review')
        return
    audit = evidence.setdefault('text_crop_repair', {
        'method': 'raster_bottom_edge_ink_with_classified_region_barriers',
        'original_input_bbox': list(original), 'semantic_accuracy': 'unverified'})
    audit['repaired_input_bbox'] = list(proposed)
    region['input_bbox'] = proposed
    region['target_bbox'] = [*region['target_bbox'][:3], proposed[3]]
    region['reason'].append('expanded_to_include_bottom_line_visible_in_source_pixels')


def repair_top_edge(page, region, blockers, margins):
    """Recover an adjacent first text line that OCR did not provide at all.

    Only a narrow source-pixel strip is inspected. Comparable glyph bands must
    exist both above and below the current edge in the same column. This does
    not infer a word or claim that the resulting crop is semantically complete.
    """
    import numpy as np
    import pymupdf
    from scipy import ndimage

    original = list(region['input_bbox'])
    edge = original[1]
    strip = pymupdf.Rect(original[0], edge-24, original[2], edge+24) & page.rect
    if strip.is_empty or page.rotation or page.cropbox.x0 or page.cropbox.y0:
        return
    scale = 2
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale,scale), clip=strip,
                         colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width)
    if np.median(gray) < 128:
        background = ndimage.minimum_filter(gray,size=9)
        ink = (gray > 155) & (gray.astype(np.int16)-background > 40)
    else:
        background = ndimage.maximum_filter(gray,size=9)
        ink = (gray < 210) & (background.astype(np.int16)-gray > 30)
    excluded = [r['input_bbox'] for r in blockers]+margins+[
        m['bbox'] for m in region.get('context_masks',[])]
    for b in excluded:
        x0,y0,x1,y1 = (pymupdf.Rect(b)*pymupdf.Matrix(scale,scale)).irect
        x0,x1=max(0,x0-pix.x),min(pix.width,x1-pix.x)
        y0,y1=max(0,y0-pix.y),min(pix.height,y1-pix.y)
        if x0<x1 and y0<y1: ink[y0:y1,x0:x1]=False
    rows = ink.sum(axis=1) >= 6*scale
    rows[1:-1] |= rows[:-2] & rows[2:]
    bands=[]
    for (run,) in ndimage.find_objects(ndimage.label(rows)[0]):
        top,bottom=(run.start+pix.y)/scale,(run.stop+pix.y)/scale
        if not 2.5 <= bottom-top <= 16: continue
        ys,xs=np.nonzero(ink[run])
        if np.unique(xs).size < 24*scale: continue
        if xs.size >= .65*(run.stop-run.start)*(xs.max()-xs.min()+1): continue
        bands.append([(xs.min()+pix.x)/scale,top,(xs.max()+pix.x+1)/scale,bottom])
    above=[b for b in bands if b[1]<edge and b[3]>=edge-16]
    below=[b for b in bands if b[1]>=edge and b[1]<=edge+20]
    if not above or not below: return
    first=min(below,key=lambda b:b[1]); last=max(above,key=lambda b:b[3])
    a,b=last[3]-last[1],first[3]-first[1]
    common=max(0,min(last[2],first[2])-max(last[0],first[0]))
    if (min(a,b)<.5*max(a,b) or first[1]-last[3]>max(12,2*max(a,b))
            or common<.55*min(last[2]-last[0],first[2]-first[0])): return
    proposed=[original[0],max(0,last[1]-3),original[2],original[3]]
    blocked=[r['region_id'] for r in blockers
             if _intersection(proposed,r['input_bbox'])>_intersection(original,r['input_bbox'])+.01]
    if any(_intersection(proposed,m)>_intersection(original,m)+.01 for m in margins):
        blocked.append('page_header_or_footer')
    region['evidence']['top_edge_pixel_check']={
        'original_input_bbox':original,'proposed_input_bbox':proposed,
        'adjacent_line_boxes':[last,first],'blocked_by':blocked,
        'semantic_accuracy':'unverified'}
    if blocked:
        region['reason'].append('top_text_boundary_conflict_requires_review')
        return
    region['input_bbox']=proposed
    region['target_bbox']=[region['target_bbox'][0],min(region['target_bbox'][1],proposed[1]),
                           region['target_bbox'][2],region['target_bbox'][3]]
    region['reason'].append('expanded_to_include_top_line_visible_in_source_pixels')


def repair_text_crop(region, texts, blockers, width, height, margin=10, pixel_blocks=()):
    """Expand only clipped body inputs, retaining all participating source refs.

    Fixed-point closure includes a crossing heading and any paragraph touched by
    the expanded input. Classified pictures/tables/diagrams act as barriers.
    A blocked repair is recorded, never treated as a complete transcription.
    Inputs already containing whole OCR blocks remain byte-for-byte unchanged.
    """
    original = list(region['input_bbox'])
    current = list(original)
    included, blocked = [], []
    source_refs = {t['ref'] for t in texts}
    blocks = list(texts)+list(pixel_blocks)
    # At most one successful inclusion per text box, plus one final pass.
    for _ in range(len(blocks)+1):
        changed = False
        for text in blocks:
            b = text['bbox']
            overlap = _intersection(current, b)
            x_overlap = max(0, min(current[2], b[2])-max(current[0], b[0]))
            y_gap = max(0, b[1]-current[3], current[1]-b[3])
            adjacent = (bool(included) and y_gap <= 40 and
                        x_overlap >= .55*min(current[2]-current[0], b[2]-b[0]))
            if (overlap <= .01 and not adjacent) or overlap >= _area(b)-.01:
                continue
            proposed = [max(0, min(current[0], b[0]-margin)),
                        max(0, min(current[1], b[1]-margin)),
                        min(width, max(current[2], b[2]+margin)),
                        min(height, max(current[3], b[3]+margin))]
            if not included:
                # OCR may stop above the last baseline. Retain a safety border
                # on all original edges when repairing a clipped input.
                proposed = [max(0, min(proposed[0], original[0]-margin)),
                            max(0, min(proposed[1], original[1]-margin)),
                            min(width, max(proposed[2], original[2]+margin)),
                            min(height, max(proposed[3], original[3]+margin))]
            barriers = [x['region_id'] for x in blockers
                        if _intersection(proposed, x['input_bbox']) >
                        _intersection(original, x['input_bbox'])+.01]
            if barriers:
                blocked.append({'source_ref': text['ref'], 'blockers': barriers})
                continue
            current = proposed
            included.append(text['ref'])
            changed = True
        if not changed:
            break
    if current == original and not blocked:
        return
    remaining = [t['ref'] for t in texts
                 if .01 < _intersection(current, t['bbox']) < _area(t['bbox'])-.01]
    audit = {'method': 'whole_ocr_block_closure_with_classified_region_barriers',
             'original_input_bbox': original, 'repaired_input_bbox': current,
             'expanded_source_refs': list(dict.fromkeys(x for x in included if x in source_refs)),
             'expanded_pixel_candidates': list(dict.fromkeys(x for x in included if x not in source_refs)),
             'remaining_partial_source_refs': remaining,
             'blocked_expansions': list({x['source_ref']: x for x in blocked}.values()),
             'margin_pt': margin, 'semantic_accuracy': 'unverified'}
    region['evidence']['text_crop_repair'] = audit
    if current != original:
        # Include complete paragraphs in the extraction target, not just context.
        region['target_bbox'] = list(current)
        region['input_bbox'] = list(current)
        region['input_padding_pt'] = 0
        contained = [t['ref'] for t in texts
                     if _intersection(current, t['bbox']) >= _area(t['bbox'])-.01]
        audit['contained_source_refs'] = contained
        region['source_refs'] = list(dict.fromkeys(region['source_refs']+contained))
        region['reason'].append('expanded_to_preserve_crossing_ocr_blocks')
    if remaining:
        region['reason'].append('crop_boundary_conflict_requires_review')
