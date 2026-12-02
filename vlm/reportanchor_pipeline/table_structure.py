"""Conservative table reconstruction from PDF ruling lines and native words.

No document names, page numbers, expected values or label dictionaries are used.
Docling objects are never modified. A reconstruction is an unverified alternative.
"""
from collections import Counter
from copy import deepcopy

from selection_policy import source_canonical, to_box, coverage, audit_source_table

VERSION = 'pdf-ruling-lines-v1'


def _axis(values, tolerance=.75):
    groups = []
    for value in sorted(values):
        if groups and value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [sum(g) / len(g) for g in groups]


def _signature(data):
    return Counter((c['start_row_offset_idx'], c['end_row_offset_idx'],
                    c['start_col_offset_idx'], c['end_col_offset_idx'],
                    bool(c.get('column_header')), source_canonical(c.get('text', '')))
                   for c in data.get('table_cells', []) if c.get('text', '').strip())


def _reconstruct(table, obj, page):
    rects = list(dict.fromkeys(tuple(c) for c in table.cells if c))
    xs = _axis([v for b in rects for v in (b[0], b[2])])
    ys = _axis([v for b in rects for v in (b[1], b[3])])
    if len(xs) < 3 or len(ys) < 3:
        raise ValueError('insufficient_ruling_grid')
    headers = [c for c in obj['data'].get('table_cells', [])
               if c.get('column_header') and c.get('text', '').strip()]
    if not headers or any(not c.get('bbox') for c in headers):
        raise ValueError('header_extent_unavailable')
    bottom = max(to_box({'bbox': c['bbox']}, page.rect.height)[3] for c in headers)
    cut = next((y for y in ys[1:] if y >= bottom - .75), None)
    if cut is None or cut >= ys[-1] or cut - bottom > 12:
        raise ValueError('header_extent_ambiguous')
    words = page.get_text('words')
    inside = {i for i, w in enumerate(words) if table.bbox[0] <= (w[0]+w[2])/2 <= table.bbox[2]
              and table.bbox[1] <= (w[1]+w[3])/2 <= table.bbox[3]}
    used = set()
    cells = []
    grid = [[None for _ in xs[1:]] for _ in ys[1:]]
    for b in rects:
        r0, r1 = (min(range(len(ys)), key=lambda i: abs(ys[i]-y)) for y in (b[1], b[3]))
        c0, c1 = (min(range(len(xs)), key=lambda i: abs(xs[i]-x)) for x in (b[0], b[2]))
        if r0 >= r1 or c0 >= c1 or b[1] < cut - .75 < b[3] - .75:
            raise ValueError('ambiguous_cell_or_header_boundary')
        ids = [i for i in sorted(inside) if b[0] <= (words[i][0]+words[i][2])/2 < b[2]
               and b[1] <= (words[i][1]+words[i][3])/2 < b[3]]
        if used.intersection(ids):
            raise ValueError('duplicate_native_words')
        used.update(ids)
        lines = {}
        for i in ids:
            w = words[i]
            lines.setdefault((w[5], w[6]), []).append(w)
        ordered = sorted(lines.values(), key=lambda line: (min(w[1] for w in line), min(w[0] for w in line)))
        text = '\n'.join(' '.join(w[4] for w in sorted(line, key=lambda w: w[0])) for line in ordered)
        cell = dict(text=text, bbox=dict(l=b[0], t=b[1], r=b[2], b=b[3], coord_origin='TOPLEFT'),
                    start_row_offset_idx=r0, end_row_offset_idx=r1,
                    start_col_offset_idx=c0, end_col_offset_idx=c1,
                    row_span=r1-r0, col_span=c1-c0, column_header=b[3] <= cut+.75,
                    row_header=False)
        for r in range(r0, r1):
            for c in range(c0, c1):
                if grid[r][c] is not None:
                    raise ValueError('overlapping_ruling_cells')
                grid[r][c] = cell
        cells.append(cell)
    if not inside or used != inside or any(c is None for row in grid for c in row):
        raise ValueError('incomplete_native_word_or_grid_coverage')
    # Every original character must be conserved, including numbers and signs.
    original = Counter(source_canonical(''.join(c.get('text', '') for c in obj['data']['table_cells'])))
    candidate = Counter(source_canonical(''.join(c['text'] for c in cells)))
    if original != candidate:
        raise ValueError('source_character_inventory_disagrees')
    return dict(num_rows=len(ys)-1, num_cols=len(xs)-1, table_cells=cells, grid=grid)


def prepare_tables(raw, page):
    """Return separate table alternatives and reasons; fail closed per table."""
    results = []
    try:
        tables = page.find_tables(strategy='lines_strict').tables
        discovery_error = None
    except Exception as exc:
        tables = []
        discovery_error = f'line_detection_failed: {type(exc).__name__}'
    for obj in raw.get('tables', []):
        prov = next((p for p in obj.get('prov', []) if int(p['page_no']) == page.number+1), None)
        if prov is None:
            continue
        item = dict(source_ref=obj['self_ref'], version=VERSION, status='review_required',
                    verification_status='unverified', issues=[], corrected_data=None)
        try:
            bbox = to_box(prov, page.rect.height)
            matches = [t for t in tables if coverage(bbox, t.bbox) >= .95 and coverage(t.bbox, bbox) >= .95]
            if len(matches) != 1:
                raise ValueError(discovery_error or 'no_unique_matching_ruling_table')
            data = _reconstruct(matches[0], obj, page)
            if _signature(data) == _signature(obj['data']):
                item['status'] = 'unchanged'
            else:
                item.update(status='reconstructed_unverified', corrected_data=data,
                            original_shape=[obj['data']['num_rows'], obj['data']['num_cols']],
                            corrected_shape=[data['num_rows'], data['num_cols']],
                            method='pdf_ruling_lines_and_native_word_centers',
                            content_check='normalized_character_inventory_equal')
            candidate = deepcopy(obj)
            candidate['data'] = data
            item['source_audit'] = audit_source_table(candidate, page)
            if not item['source_audit']['reuse_candidate']:
                item['issues'].append('source_audit_requires_review')
        except Exception as exc:
            item['issues'].append(str(exc)[:200])
        results.append(item)
    return results


def apply_table_routing(decision, checks):
    by_ref = {x['source_ref']: x for x in checks}
    for region in decision.get('regions', []):
        if region.get('kind') != 'table':
            continue
        check = next((by_ref[r] for r in region.get('source_refs', []) if r in by_ref), None)
        if not check:
            continue
        region['evidence']['table_structure'] = {k: v for k, v in check.items() if k not in ('corrected_data', 'source_audit')}
        # Reconstruction never bypasses a source check or grants RAG approval.
        if check['status'] == 'reconstructed_unverified' and not check['issues']:
            region['evidence']['reconstructed_source_audit'] = check['source_audit']
            region['decision'] = 'parser_only'
            region['reason'] = ['ruling_grid_reconstructed_with_native_text_agreement']
        elif check['status'] == 'review_required' or check['issues']:
            region['decision'] = 'review_required'
            region['reason'] = list(dict.fromkeys(region['reason'] + ['ruling_grid_or_source_requires_review']))
