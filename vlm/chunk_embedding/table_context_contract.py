"""table-context/4: exact extraction references, separate display projections.

`value` and header paths equal the referenced serialized block slices (JSON
escapes are NOT decoded). `display_value` and display_*_header_path normalize
whitespace after JSON decoding, solely for display/search. source_span offsets
are Python Unicode character offsets, end-exclusive, in immutable ExtractedBlock
text, never PDF glyph offsets. Missing axes/units are explicit unresolved states,
not invented labels and not human approval. See table_context.schema.json.
"""
import copy
import json
import re

SCHEMA_VERSION = 'table-context/4'
_UNIT_NOTE = re.compile(r'[（(]?\s*단위\s*[:：]\s*([^()（）\n]{1,40})[）)]?')
_HEADER_UNIT = re.compile(r'[（(]\s*((?:백만|천|억)?원|%|퍼센트|명|개|건|회|시간|일|개월|년|톤|kg|km|㎡)\s*[）)]')
_STANDALONE_UNIT = re.compile(r'\s*((?:백만|천|억)?원|%|명|개|건|회)\s*')
_INLINE_AMOUNT_UNIT = re.compile(r'\s*[△Δ▲+\-]?[\d,]+(?:\.\d+)?\s*((?:백만|천|억)?원|%|명|개|건|회|㎡)\s*')


def display(text):
    return re.sub(r'\s+', ' ', text).strip()


def reference_text(ref, anchors):
    span = ref['source_span']
    block = anchors.blocks[span['block_id']]
    return block['text'][span['start_char']:span['end_char']]


def unique_source(ref, anchors):
    """Give legacy RAG's unit lookup an exact, unique substring, not an nth guess."""
    ref = copy.deepcopy(ref)
    span = ref['source_span']
    block = anchors.blocks[span['block_id']]
    text = reference_text(ref, anchors)
    ref['source_scope'] = 'exact_original_scalar'
    if block['text'].count(text) != 1:
        if 'source_record' not in ref:
            return None
        ref['source_scope'] = 'enclosing_original_cell_or_row'
        parent = copy.deepcopy(ref)
        pointer = parent['json_pointer']
        if pointer.endswith('/text') or pointer.endswith('/unit') or pointer.rsplit('/',1)[-1].isdigit():
            parent['json_pointer'] = pointer.rsplit('/', 1)[0]
        span = anchors.object_span(parent)
        text = anchors.blocks[span['block_id']]['text'][span['start_char']:span['end_char']]
        if block['text'].count(text) != 1 or '\n' in text:
            return None
    ref.update(block_id=span['block_id'], pdf_page=span['pdf_page'],
               text=text, source_span=copy.deepcopy(span))
    return ref


def field_source(record, anchors, start, end):
    span = anchors.span(record, start, end)
    return dict(block_id=span['block_id'], pdf_page=span['pdf_page'],
                text=record['primary_text'][start:end], source_span=span)


def _scalar_sources(record, source, anchors):
    """Yield only original scalar text fields, scoped to the selected table."""
    raw, _, parsed, ranges = anchors.field(record, source.get('alternative_index'))
    if parsed is None:
        return
    prefix = source.get('table_json_pointer', '')
    from source_anchors import resolve_pointer
    for pointer in ranges:
        if prefix and not pointer.startswith(prefix + '/'):
            continue
        parts = pointer.split('/')[1:]
        if not parts:
            continue
        if any(part in {'issues','relationships','source_ref','split_row_context','source_part_ids'} for part in parts):
            continue
        if parts[-1] not in {'text', 'unit', 'title', 'label'} and not parts[-1].isdigit():
            continue
        value = resolve_pointer(parsed, pointer)
        if not isinstance(value, str) or not value.strip():
            continue
        ref = dict(json_pointer=pointer, source_record=copy.deepcopy(source))
        anchors.cell(ref)
        yield value, ref


def unit_field_kind(ref, anchors):
    """Distinguish printed headers/unit notes from ordinary body descriptions."""
    from source_anchors import resolve_pointer
    source=ref['source_record']
    record=anchors.records[source['block_id']]
    _,_,parsed,_=anchors.field(record,source.get('alternative_index'))
    pointer=ref['json_pointer']
    if pointer.rsplit('/',1)[-1]=='unit':
        return 'unit_note'
    if any(part in {'headers','header_rows','column_headers'} for part in pointer.split('/')):
        return 'header'
    parent_pointer=pointer.rsplit('/',1)[0]
    parent=resolve_pointer(parsed,parent_pointer)
    if isinstance(parent,dict):
        if (parent.get('column_header') or parent.get('is_header') or parent.get('header')
            or parent.get('role')=='column_header'
            or parent.get('type') in {'table_header','table_superheader'}):
            return 'header'
        if (parent.get('subtype')=='unit' or parent.get('role')=='unit'
            or parent.get('type')=='unit' or parent.get('context_type')=='unit'):
            return 'unit_note'
    if isinstance(parent,list):
        container_pointer=parent_pointer.rsplit('/',1)[0]
        container=resolve_pointer(parsed,container_pointer)
        if isinstance(container,dict) and container.get('type') in {'table_header','table_superheader'}:
            return 'header'
    return 'body'


def augment_metadata(context, record, records, anchors):
    """Bind explicit nearby unit notes or units printed in the same table.

    No unit inference from amounts, other pages, or a neighbouring table. All
    candidate ranges are retained on conflict; no arbitrary first unit wins.
    """
    source = context['source_record']
    candidates = []
    escaped_units = []
    inline_units_seen = False
    # Preserve the existing nearby title, but bind its exact original text too.
    for name in ('title', 'unit'):
        src = context.get(name + '_source')
        if not src:
            continue
        r = anchors.records[src['block_id']]
        text = r['primary_text']
        # Metadata from plain text is a literal substring, never a cleaned copy.
        if name == 'title':
            start = len(text) - len(text.lstrip())
            end = len(text.rstrip())
            context['title_source'] = field_source(r, anchors, start, end)
            context['title'] = text[start:end]
    left, top, right, bottom = record['bbox']
    for other in records:
        if other['pdf_page'] != record['pdf_page'] or other['block_id'] == record['block_id']:
            continue
        if other.get('kind') == 'table':
            continue
        text = other.get('primary_text', '')
        try:
            json.loads(text)
            continue
        except (ValueError, TypeError):
            pass
        x0, y0, x1, y1 = other['bbox']
        above = y1 <= top + 2 and top - y1 <= 40
        below = y0 >= bottom - 2 and y0 - bottom <= 24
        if not (above or below) or min(right, x1) <= max(left, x0) or not left <= (x0+x1)/2 <= right:
            continue
        # Do not inherit a note across another table's body.
        if any(t is not record and t.get('kind') == 'table' and t['pdf_page'] == record['pdf_page']
               and min(right, t['bbox'][2]) > max(left, t['bbox'][0])
               and ((above and y1 < t['bbox'][3] <= top) or
                    (below and bottom <= t['bbox'][1] < y0)) for t in records):
            continue
        match = _UNIT_NOTE.search(text)
        if match:
            ref = field_source(other, anchors, match.start(), match.end())
            # Physical line breaks can't be rendered by unchanged RAG's unit lookup.
            if '\n' not in ref['text']:
                candidates.append((display(match[1]), ref))
    header_pointers={ref['json_pointer'] for fact in context['cells']
                     for ref in fact['column_header_sources'] if 'json_pointer' in ref}
    for value, ref in _scalar_sources(record, source, anchors):
        kind=unit_field_kind(ref, anchors)
        if ref['json_pointer'] in header_pointers or ref['json_pointer'].rsplit('/',1)[0] in header_pointers:
            kind='header'
        if kind=='body' and _INLINE_AMOUNT_UNIT.fullmatch(value):
            inline_units_seen=True
        match = _UNIT_NOTE.search(value)
        if match is None and kind in {'header','unit_note'}:
            match = _HEADER_UNIT.search(value) or _STANDALONE_UNIT.fullmatch(value)
        # Body percentages and amount suffixes do not override a printed table
        # unit. Unit-labelled headers or explicit unit notes remain authoritative
        # candidates (unverified extraction, never human approval).
        if match:
            resolved = unique_source(ref, anchors)
            if resolved is not None:
                unit = display(match[1])
                if unit in resolved['text']:
                    candidates.append((unit, resolved))
                else:
                    escaped_units.append(dict(unit=unit, source=resolved))
    units = {unit for unit, _ in candidates}
    context.pop('unit', None)
    context.pop('unit_source', None)
    if len(units) == 1:
        unit, ref = candidates[0]
        context.update(unit=unit, unit_source=ref, unit_status=dict(status='anchored'))
    elif units:
        context['unit_status'] = dict(status='unresolved', reason='conflicting_explicit_units',
                                      candidates=[dict(unit=u, source=r) for u, r in candidates])
    elif escaped_units:
        context['unit_status'] = dict(status='unresolved', reason='unit_only_json_escaped_no_literal_label', candidates=escaped_units)
    else:
        reason=('only_cell_specific_inline_units_no_table_wide_unit_note' if inline_units_seen else
                'no_explicit_unit_in_retained_table_or_nearby_notes')
        context['unit_status'] = dict(status='unavailable', reason=reason)
    context['title_status'] = dict(status='anchored') if context.get('title_source') else dict(
        status='unavailable', reason='no_scoped_title_in_retained_nearby_text')
    return context


def finalize(context, anchors):
    context['schema_version'] = SCHEMA_VERSION
    for fact in context['cells']:
        missing_reasons=fact.pop('_header_absence_reasons',{})
        fact['display_value'] = fact['value']
        fact['value'] = reference_text(fact['source_cell'], anchors)
        box = fact['source_cell'].get('bbox_pdf_pt')
        if box:
            fact['bbox_pdf_pt'] = copy.deepcopy(box)
        status = {}
        for axis in ('row', 'column'):
            path_key, refs_key = axis + '_header_path', axis + '_header_sources'
            fact['display_' + path_key] = list(fact[path_key])
            # One path element per unique source cell, including merged headers.
            refs = []
            seen = set()
            for ref in fact[refs_key]:
                span = ref.get('source_span')
                if not span:
                    continue
                marker = (span['block_id'], span['start_char'], span['end_char'])
                if marker not in seen:
                    refs.append(ref)
                    seen.add(marker)
            fact[refs_key] = refs
            fact[path_key] = [reference_text(ref, anchors) for ref in refs]
            status[axis] = (dict(status='anchored') if refs else dict(
                status='unavailable', reason=missing_reasons.get(axis,
                    'no_explicit_' + axis + '_header_in_retained_layout')))
            if not refs and missing_reasons.get(axis)=='retained_form_row_key_missing_or_ambiguous':
                status[axis]['status']='unresolved'
                fact['structure_status']=dict(status='review_required', reason='header_mapping_blocked_by_source_layout')
        issues=context.get('structure_issues',[])
        if not fact['column_header_sources'] and any(i['code'] in {
                'body_columns_outside_header_coverage','numeric_body_span_crosses_header_columns'} for i in issues):
            status['column']=dict(status='unresolved', reason='retained_table_column_structure_inconsistent')
            fact['structure_status']=dict(status='review_required', reason='header_mapping_blocked_by_source_layout')
        fact['header_status'] = status
