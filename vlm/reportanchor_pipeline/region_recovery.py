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


def find_uncovered_text(page, text_boxes, excluded_boxes, scale=2.0):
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
    ink = (background.astype('int16') - gray.astype('int16') > 32) & (gray < 220)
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
        if len(g['lines'])<3 or g['bbox'][2]-g['bbox'][0]<.1*page.rect.width:
            continue
        candidates.append({'bbox':g['bbox'], 'uncovered_line_boxes':[l['bbox'] for l in g['lines']],
                           'text_geometry_signal':text_geometry_signal(g['lines']),
                           'uncovered_line_count':len(g['lines']),
                           'text_like_component_count':sum(l['glyph_count'] for l in g['lines'])})
    return candidates, {'status':'completed','method':'uncovered_raster_text_like_components',
                        'text_like_lines':len(lines),'candidate_groups':len(candidates),
                        'completeness':'unknown_not_proven_by_pixel_coverage'}
