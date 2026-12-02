"""Recover embedded visual text missed by Docling picture segmentation."""
import re


def _area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def _coverage(a,b):
    return _area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])/max(_area(a),1e-9)


def embedded_visual_candidates(page, texts, regions):
    """OCR-rich large PDF images with little native text are review candidates.

    No page numbers or vocabulary are used. This signal does not prove the
    image is a diagram or that its OCR is wrong. Existing routed images win.
    """
    words=page.get_text('words')
    if not words:
        return [], {'status':'not_applicable','reason':'raster_page_uses_existing_recovery'}
    candidates=[];checked=[]
    for image in page.get_image_info():
        b=list(image['bbox'])
        if (_area(b)<.08*_area(list(page.rect)) or b[2]-b[0]<.2*page.rect.width
                or b[3]-b[1]<.12*page.rect.height):
            continue
        if any(_coverage(b,r['target_bbox'])>=.8 for r in regions):
            continue
        inside=[t for t in texts if _coverage(t['bbox'],b)>=.8]
        native=[w for w in words if b[0]<=(w[0]+w[2])/2<=b[2]
                and b[1]<=(w[1]+w[3])/2<=b[3]]
        chars=lambda strings:sum(len(re.sub(r'\s+','',s)) for s in strings)
        ocr_chars=chars(t['text'] for t in inside)
        native_chars=chars(w[4] for w in native)
        ratio=native_chars/max(ocr_chars,1)
        signal={'pdf_image_number':image['number'],'bbox':b,
                'ocr_block_count':len(inside),'ocr_characters':ocr_chars,
                'native_characters_in_image':native_chars,'native_to_ocr_ratio':round(ratio,4),
                'method':'pdf_embedded_image_ocr_native_coverage_gap',
                'semantic_accuracy':'unverified'}
        checked.append(signal)
        if len(inside)>=6 and ocr_chars>=80 and ratio<=.35:
            # The same image may be painted twice at the same coordinates.
            if not any(_coverage(b,c['bbox'])>.98 and _coverage(c['bbox'],b)>.98 for c in candidates):
                candidates.append({**signal,'source_refs':[t['ref'] for t in inside]})
    return candidates, {'status':'completed','checked_images':checked,
                         'completeness':'unknown_not_a_proof_of_no_other_visuals'}
