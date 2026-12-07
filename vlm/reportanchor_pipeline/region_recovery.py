"""Source-image evidence for possible OCR omissions, without reading or guessing text."""
import math
import statistics


def text_geometry_signal(lines):
    """Conservative routing signal; sparse bright texture can mimic glyph lines.

    Weak evidence stays available for manual review, not silently discarded.
    This does not assert that a candidate is a photograph or contains no text.
    """
    heights=[line['bbox'][3]-line['bbox'][1] for line in lines]
    width=sum(line['bbox'][2]-line['bbox'][0] for line in lines)
    density=sum(line['glyph_count'] for line in lines)/max(width,1e-9)
    median_height=statistics.median(heights)
    weak=density<.12 and median_height>14
    return {'status':'weak_text_evidence' if weak else 'text_like_unverified',
            'component_density_per_pt':round(density,4),
            'median_line_height_pt':round(median_height,2),
            'weak_rule':'density_lt_0.12_and_median_height_gt_14pt',
            'semantic_text_presence':'unknown'}


def _find_uncovered_text(page, text_boxes, excluded_boxes, scale=2.0, light_text=False, min_lines=3):
    """Detect repeated text-like lines not covered by extracted text or figures.

    This is a routing signal, not proof of OCR correctness or page completeness.
    It uses only pixels and coordinates; no document/page/label dictionaries.
    """
    import numpy as np
    from scipy import ndimage as ndi
    import pymupdf

    if page.rotation or page.cropbox.x0 or page.cropbox.y0:
        return [], {'status': 'unsupported_page_geometry', 'completeness': 'unknown'}
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    # Local contrast preserves gray text while suppressing flat page backgrounds.
    background = ndi.maximum_filter(gray, size=max(5, int(6*scale)))
    dark_ink = (background.astype('int16') - gray.astype('int16') > 32) & (gray < 220)
    # Reverse contrast is required for light lettering on a dark raster page.
    # It is a pixel-routing signal; it never supplies guessed text.
    dark_background = bool(np.median(gray) < 128)
    foreground = ndi.minimum_filter(gray, size=max(5, int(6*scale)))
    light_ink = (gray.astype('int16') - foreground.astype('int16') > 40) & (gray > 155)
    ink = light_ink if light_text else dark_ink
    ink[:int(12*scale), :] = False
    ink[-int(12*scale):, :] = False
    ink[:, :int(12*scale)] = False
    ink[:, -int(12*scale):] = False
    for b in text_boxes + excluded_boxes:
        margin = 1.5 if b in text_boxes else 3.0
        x0=max(0,math.floor((b[0]-margin)*scale)); y0=max(0,math.floor((b[1]-margin)*scale))
        x1=min(pix.width,math.ceil((b[2]+margin)*scale)); y1=min(pix.height,math.ceil((b[3]+margin)*scale))
        ink[y0:y1,x0:x1] = False
    labels, count = ndi.label(ink)
    sizes = np.bincount(labels.ravel())
    glyphs = []
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        yy,xx=sl; h=yy.stop-yy.start; w=xx.stop-xx.start
        if (1.5*scale <= h <= 18*scale and .5*scale <= w <= 22*scale
                and sizes[i] >= 2*scale and .035 <= sizes[i]/(h*w) <= .97):
            glyphs.append([xx.start/scale,yy.start/scale,xx.stop/scale,yy.stop/scale])
    rows = []
    for b in sorted(glyphs, key=lambda b:(b[1]+b[3])/2):
        cy=(b[1]+b[3])/2; height=b[3]-b[1]
        row=next((r for r in reversed(rows) if abs(r['cy']-cy) <= max(2, .45*max(r['height'],height))),None)
        if row is None:
            rows.append({'cy':cy,'height':height,'boxes':[b]})
        else:
            row['boxes'].append(b)
            row['cy']=sum((v[1]+v[3])/2 for v in row['boxes'])/len(row['boxes'])
            row['height']=max(row['height'],height)
    lines=[]
    for row in rows:
        runs=[]
        for b in sorted(row['boxes'],key=lambda b:b[0]):
            if runs and b[0]-runs[-1][-1][2] <= max(8,row['height']*2):
                runs[-1].append(b)
            else:
                runs.append([b])
        for run in runs:
            bbox=[min(b[0] for b in run),min(b[1] for b in run),max(b[2] for b in run),max(b[3] for b in run)]
            if len(run)>=6 and bbox[2]-bbox[0]>=max(35,.04*page.rect.width):
                lines.append({'bbox':bbox,'glyph_count':len(run)})
    # Group vertically neighboring, horizontally overlapping lines into text columns.
    groups=[]
    for line in sorted(lines,key=lambda l:l['bbox'][1]):
        b=line['bbox']
        group=next((g for g in reversed(groups) if 0 <= b[1]-g['bbox'][3] <= 32
                    and min(b[2],g['bbox'][2])-max(b[0],g['bbox'][0]) >= .35*min(b[2]-b[0],g['bbox'][2]-g['bbox'][0])),None)
        if group is None:
            groups.append({'bbox':list(b),'lines':[line]})
        else:
            group['bbox']=[min(group['bbox'][0],b[0]),min(group['bbox'][1],b[1]),max(group['bbox'][2],b[2]),max(group['bbox'][3],b[3])]
            group['lines'].append(line)
    candidates=[]
    for g in groups:
        short_light_block = light_text and len(g['lines']) == 2
        if light_text:
            heights = [l['bbox'][3]-l['bbox'][1] for l in g['lines']]
            if (not dark_background or len(g['lines']) < 2
                    or not all(l['glyph_count'] >= 16 for l in g['lines'])
                    or max(heights) > 14 or min(heights) < .6*max(heights)
                    or text_geometry_signal(g['lines'])['component_density_per_pt'] < .13):
                continue
        elif len(g['lines']) < min_lines:
            continue
        if g['bbox'][2]-g['bbox'][0] < .1*page.rect.width:
            continue
        candidates.append({'bbox':g['bbox'], 'uncovered_line_boxes':[l['bbox'] for l in g['lines']],
                           'text_geometry_signal':text_geometry_signal(g['lines']),
                           'uncovered_line_count':len(g['lines']),
                           'line_components':g['lines'],
                           'text_like_component_count':sum(l['glyph_count'] for l in g['lines']),
                           'contrast_polarity':'light_on_dark' if light_text else 'dark_on_light',
                           'short_light_text_block':short_light_block})
    return candidates, {'status':'completed','method':'uncovered_raster_text_like_components',
                        'text_like_lines':len(lines),'candidate_groups':len(candidates),
                        'dark_background':dark_background,
                        'completeness':'unknown_not_proven_by_pixel_coverage'}


def find_uncovered_text(page, text_boxes, excluded_boxes, scale=2.0, text_records=None, table_boxes=()):
    """Retain the original dark-ink route and add conservative reverse contrast."""
    candidates, audit = _find_uncovered_text(page, text_boxes, excluded_boxes, scale)
    if audit.get('dark_background'):
        light, light_audit = _find_uncovered_text(page, text_boxes, excluded_boxes, scale, light_text=True)
        for candidate in light:
            b = candidate['bbox']
            if not any(c['bbox'][0] <= b[0] and c['bbox'][1] <= b[1]
                       and c['bbox'][2] >= b[2] and c['bbox'][3] >= b[3] for c in candidates):
                candidates.append(candidate)
        audit['reverse_contrast_audit'] = light_audit
        # A recognized OCR rectangle can contain an omitted middle line. Its
        # whole area must not be treated as proof that every pixel was read.
        # Recheck only multi-line, small light lettering inside an existing OCR
        # block; the same glyph/density guards and visual exclusions still apply.
        covered_light, covered_audit = _find_uncovered_text(
            page, [], excluded_boxes, scale, light_text=True)
        for candidate in covered_light:
            b = candidate['bbox']
            size = max((b[2]-b[0])*(b[3]-b[1]), 1e-9)
            matching = [t for t in text_boxes if
                        max(0,min(b[2],t[2])-max(b[0],t[0])) *
                        max(0,min(b[3],t[3])-max(b[1],t[1])) / size >= .8]
            if not matching or any(c['bbox'][0] <= b[0] and c['bbox'][1] <= b[1]
                                   and c['bbox'][2] >= b[2] and c['bbox'][3] >= b[3]
                                   for c in candidates):
                continue
            candidate['recognized_ocr_block_requires_pixel_review'] = True
            candidate['matching_ocr_boxes'] = matching
            candidates.append(candidate)
        audit['recognized_reverse_contrast_block_audit'] = covered_audit
        audit['candidate_groups'] = len(candidates)
    if text_records is not None and not audit.get('dark_background'):
        # An OCR rectangle is not evidence that every character inside was read.
        # Compare visible glyph components with retained text, without recognizing
        # or correcting any word. Tables and classified visuals remain masked.
        raw, raw_audit = _find_uncovered_text(page, [], excluded_boxes, scale, min_lines=2)
        extra = []
        def overlap(a, b):
            return max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
        for candidate in raw:
            # Separate body/footnote lines from a neighboring large heading.
            small=[l for l in candidate['line_components'] if l['bbox'][3]-l['bbox'][1] <= 14]
            if len(small) >= 2 and max(l['bbox'][3]-l['bbox'][1] for l in candidate['line_components']) > 20:
                candidate=dict(candidate)
                candidate['bbox']=[min(l['bbox'][0] for l in small),min(l['bbox'][1] for l in small),max(l['bbox'][2] for l in small),max(l['bbox'][3] for l in small)]
                candidate['uncovered_line_boxes']=[l['bbox'] for l in small]
                candidate['uncovered_line_count']=len(small)
                candidate['text_like_component_count']=sum(l['glyph_count'] for l in small)
                candidate['text_geometry_signal']=text_geometry_signal(small)
            b=candidate['bbox']; count=candidate['text_like_component_count']
            records=[t for t in text_records if overlap(t['bbox'],b) / max((t['bbox'][2]-t['bbox'][0])*(t['bbox'][3]-t['bbox'][1]),1e-9) >= .5]
            chars=sum(sum(ch.isalnum() for ch in t.get('text','')) for t in records)
            heights=[l[3]-l[1] for l in candidate['uncovered_line_boxes']]
            density=candidate['text_geometry_signal']['component_density_per_pt']
            # Short footnotes need two dense small-text lines; larger sparse
            # lettering needs multiple independently recognized text anchors.
            corroborated=(len([t for t in records if sum(c.isalnum() for c in t.get('text','')) >= 6]) >= 2
                          or any(sum(c.isalnum() for c in t.get('text','')) >= 10 for t in records))
            plausible=(density >= .13 and max(heights) <= 14) or (corroborated and density >= .06)
            if not plausible or chars >= .65*count:
                continue
            candidate.update(recognized_ocr_block_requires_pixel_review=True,
                possible_ocr_omission=True, retained_alphanumeric_chars=chars,
                visible_component_count=count, matching_ocr_boxes=[t['bbox'] for t in records],
                ocr_component_ratio=round(chars/max(count,1),3))
            candidate['text_geometry_signal']['status']='text_like_unverified'
            extra.append(candidate)
        # Replace overlapping weak candidates with the corroborated source block.
        for c in extra:
            b=c['bbox']
            candidates=[a for a in candidates if overlap(a['bbox'],b) / max((a['bbox'][2]-a['bbox'][0])*(a['bbox'][3]-a['bbox'][1]),1e-9) < .8]
            candidates.append(c)
        audit['recognized_dark_text_audit']=raw_audit
        audit['candidate_groups']=len(candidates)
    # A single missing condition or footnote near a table needs its own route.
    # This route is restricted to unmapped source ink outside OCR/visual boxes;
    # it never changes table cells or treats an OCR word as the source truth.
    if table_boxes:
        singles, single_audit = _find_uncovered_text(page, text_boxes, excluded_boxes,
                                                    scale, min_lines=1)
        # A colored hyperlink or spaced punctuation can split one source line.
        # Join only neighboring runs on the same baseline, never separate rows.
        joined=[]
        for candidate in sorted(singles,key=lambda a:(a['bbox'][1],a['bbox'][0])):
            b=candidate['bbox'];height=b[3]-b[1]
            previous=next((a for a in reversed(joined)
                if a['uncovered_line_count']==candidate['uncovered_line_count']==1
                and abs((a['bbox'][1]+a['bbox'][3]-b[1]-b[3])/2)<=2
                and 0<=b[0]-a['bbox'][2]<=max(32,3*height)),None)
            if previous:
                a=previous['bbox'];previous['bbox']=[min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
                previous['text_like_component_count']+=candidate['text_like_component_count']
                previous['uncovered_line_boxes']=[previous['bbox']]
                previous['text_geometry_signal']=text_geometry_signal([{'bbox':previous['bbox'],'glyph_count':previous['text_like_component_count']}])
            else:joined.append(candidate)
        for candidate in joined:
            if candidate['uncovered_line_count'] != 1:
                continue
            b=candidate['bbox']; height=b[3]-b[1];width=b[2]-b[0]
            density=candidate['text_geometry_signal']['component_density_per_pt']
            if not (3 <= height <= 18 and width >= .2*page.rect.width
                    and candidate['text_like_component_count'] >= 16 and density >= .075):
                continue
            related=[]
            for t in table_boxes:
                horizontal=min(b[2],t[2])-max(b[0],t[0])
                distance=t[1]-b[3] if b[3]<=t[1] else b[1]-t[3] if b[1]>=t[3] else -1
                if horizontal >= .5*min(width,t[2]-t[0]) and 0<=distance<=40:
                    related.append(t)
            if not related or any(a['bbox'][0]<=b[0] and a['bbox'][1]<=b[1]
                                  and a['bbox'][2]>=b[2] and a['bbox'][3]>=b[3] for a in candidates):
                continue
            candidate.update(single_line_table_note_requires_review=True,
                possible_ocr_omission=True, nearby_table_boxes=related)
            candidate['text_geometry_signal']['status']='text_like_unverified'
            candidates.append(candidate)
        audit['single_line_table_note_audit']=single_audit
        audit['candidate_groups']=len(candidates)
    return candidates, audit
