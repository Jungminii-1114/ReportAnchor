"""Preserve numbered row ancestry after split-table assembly.

Only explicit numbering within a source panel is interpreted. These are
reviewable structural inferences, not model or human-verified relationships.
"""
import copy
import re
import unicodedata

VERSION = 'split-numbered-context-1'


def marker(text):
    text = re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()
    roman = re.match(r'^([IVX]+)[.．]\s*(\S.*)$', text)
    romans = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']
    if roman and roman[1] in romans:
        return 1, romans.index(roman[1]) + 1
    arabic = re.match(r'^(\d+)[.．]\s*(\S.*)$', text)
    if arabic:
        return 2, int(arabic[1])
    parenthesized = re.match(r'^\((\d+)\)\s*(\S.*)$', text)
    if parenthesized:
        return 3, int(parenthesized[1])
    return None


def add_split_row_context(extraction):
    """Return a copy; retain all cell values, coordinates and existing relations."""
    result = copy.deepcopy(extraction)
    items = result.get('items', [])
    cells = [c for c in items if c.get('type') == 'table_cell']
    if not cells:
        return result
    # Reapplying the operation replaces only our own annotations and relations.
    for cell in cells:
        cell.pop('split_row_context', None)
    relationships = [r for r in result.get('relationships', [])
                     if r.get('inference_version') != VERSION]
    axes = sorted({c['columns'][0] for c in cells if c.get('is_header')
                   and re.sub(r'\s+', '', c.get('text', '')) in ('항목', '구분')
                   and c['columns'][1] - c['columns'][0] == 1})
    if not axes:
        return result
    last_col = max(c['columns'][1] for c in cells)
    for position, axis in enumerate(axes):
        end = axes[position + 1] if position + 1 < len(axes) else last_col
        scope = [axis, end]
        stack = {}
        last_number = {}
        labels = sorted([c for c in cells if not c.get('is_header')
                         and c['columns'] == [axis, axis + 1]],
                        key=lambda c: (c['rows'][0], c['rows'][1]))
        row_counts = {}
        for cell in labels:
            row_counts[cell['rows'][0]] = row_counts.get(cell['rows'][0], 0) + 1
        for cell in labels:
            label = cell.get('text', '')
            if not isinstance(label, str) or not label.strip():
                continue
            annotation = dict(version=VERSION, panel_columns=scope,
                              status='unresolved', parent_source_cell_index=None,
                              path_source_cell_indices=[cell['source_cell_index']],
                              path_texts=[label], evidence=[])
            cell['split_row_context'] = annotation
            m = marker(label)
            if cell['rows'][1] - cell['rows'][0] != 1 or row_counts[cell['rows'][0]] != 1:
                stack.clear(); last_number.clear()
                annotation['reason'] = 'Ambiguous label row or spanning label; ancestry not assigned.'
                continue
            if m is None:
                stack.clear(); last_number.clear()
                annotation['reason'] = 'Unnumbered row resets ancestry; no parent inferred.'
                continue
            level, number = m
            # A new sibling/root always invalidates old descendants, even on failure.
            for depth in list(stack):
                if depth >= level:
                    del stack[depth]
            for depth in list(last_number):
                if depth > level:
                    del last_number[depth]
            valid_parent = level == 1 or level - 1 in stack
            expected = last_number.get(level, 0) + 1
            if not valid_parent or number != expected:
                # Do not attach later rows to a stale parent after a broken sequence.
                for depth in list(last_number):
                    if depth >= level:
                        del last_number[depth]
                annotation['reason'] = 'Missing preceding parent or numbering sequence; review required.'
                continue
            parents = [stack[i] for i in range(1, level)]
            annotation.update(
                status='numbering_inferred_unverified' if parents else 'numbered_root',
                parent_source_cell_index=parents[-1]['source_cell_index'] if parents else None,
                path_source_cell_indices=[c['source_cell_index'] for c in parents] + [cell['source_cell_index']],
                path_texts=[c['text'] for c in parents] + [label],
                evidence=[dict(source_cell_index=c['source_cell_index'], rows=c['rows'],
                               columns=c['columns'], bbox_pdf_pt=c['bbox_pdf_pt'], text=c['text'])
                          for c in parents + [cell]])
            if parents:
                relationships.append(dict(
                    type='table_row_parent', inference_version=VERSION,
                    parent_source_cell_index=parents[-1]['source_cell_index'],
                    child_source_cell_index=cell['source_cell_index'], panel_columns=scope,
                    verification_status='numbering_inferred_unverified',
                    basis='Sequential explicit numbering and source row order in the same panel',
                    evidence=copy.deepcopy(annotation['evidence'])))
            stack[level] = cell
            last_number[level] = number
    result['relationships'] = relationships
    return result
