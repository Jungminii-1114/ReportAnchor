"""Anchor search projections to exact character ranges in retained input blocks.

Search sentences are transformations. They belong in search_text, never in a
replacement ExtractedBlock. These ranges address serialized extraction text;
they are not an assertion of verified verbatim PDF text.
"""
import copy
import json
import re
import hashlib
import unicodedata
from table_context_contract import finalize, SCHEMA_VERSION


def json_ranges(text):
    """Index JSON values by RFC 6901 pointer, retaining their original offsets."""
    decoder = json.JSONDecoder()
    ranges = {}

    def space(pos):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        return pos

    def visit(pos, pointer):
        pos = space(pos)
        start = pos
        if text[pos] == '{':
            pos = space(pos + 1)
            keys = set()
            while text[pos] != '}':
                key, pos = decoder.raw_decode(text, pos)
                if not isinstance(key, str) or key in keys:
                    raise ValueError('Ambiguous JSON object keys')
                keys.add(key)
                pos = space(pos)
                if text[pos] != ':':
                    raise ValueError('Invalid JSON member')
                escaped = key.replace('~', '~0').replace('/', '~1')
                pos = space(visit(pos + 1, pointer + '/' + escaped))
                if text[pos] == '}':
                    break
                if text[pos] != ',':
                    raise ValueError('Invalid JSON separator')
                pos = space(pos + 1)
            end = pos + 1
        elif text[pos] == '[':
            pos = space(pos + 1)
            index = 0
            while text[pos] != ']':
                pos = space(visit(pos, pointer + '/' + str(index)))
                index += 1
                if text[pos] == ']':
                    break
                if text[pos] != ',':
                    raise ValueError('Invalid JSON separator')
                pos = space(pos + 1)
            end = pos + 1
        else:
            _, end = decoder.raw_decode(text, pos)
        ranges[pointer] = (start, end)
        return end

    if space(visit(0, '')) != len(text):
        raise ValueError('Trailing JSON content')
    return ranges


def resolve_pointer(obj, pointer):
    for part in pointer.split('/')[1:]:
        part = part.replace('~1', '/').replace('~0', '~')
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


class SourceAnchors:
    def __init__(self, records, blocks):
        self.records = {r['block_id']: r for r in records}
        self.blocks = blocks
        self.cache = {}
        self.field_blocks = {}
        self.added_alternative_block_ids = []
        # Some older bridge inventories retained alternatives only in source
        # records. Materialize those exact extraction texts under their source
        # IDs; never construct a source block from a rendered search sentence.
        for record in records:
            for alternative in record.get('source_alternatives', []):
                marker = self.alternative_marker(alternative)
                origin = blocks[record['block_id']]
                if marker + alternative['text'] in origin['text']:
                    continue
                key = alternative['block_id']
                if key in blocks:
                    if blocks[key]['text'] != alternative['text']:
                        raise ValueError('Conflicting original alternative block: ' + key)
                    continue
                block = copy.deepcopy(origin)
                block.update(block_id=key, text=alternative['text'],
                             extraction_method=alternative.get('extraction_method', 'unknown'),
                             text_origin='retained_original_alternative_extraction',
                             source_record_ref=dict(file='source_records.jsonl', block_id=record['block_id'],
                                                    alternative_block_id=key))
                if isinstance(alternative.get('bbox'), list) and len(alternative['bbox']) == 4:
                    block['source_locator']['bbox'] = copy.deepcopy(alternative['bbox'])
                block['source_components'] = [dict(source_block_id=key, role='alternative',
                    source_locator=copy.deepcopy(block['source_locator']))]
                blocks[key] = block
                self.added_alternative_block_ids.append(key)

    @staticmethod
    def alternative_marker(alternative):
        return ('[추출 대안: ' + alternative.get('extraction_method', '')
                + '; ' + alternative['block_id'] + ']\n')

    def field(self, record, alternative_index=None):
        key = (record['block_id'], alternative_index)
        if key not in self.cache:
            block = self.blocks[record['block_id']]
            if alternative_index is None:
                raw = record['primary_text']
                marker = '[주 추출 결과]\n'
            else:
                alternative = record['source_alternatives'][alternative_index]
                raw = alternative['text']
                marker = self.alternative_marker(alternative)
                if marker + raw not in block['text']:
                    block = self.blocks[alternative['block_id']]
            marked = block['text'].find(marker + raw)
            if marked >= 0:
                offset = marked + len(marker)
            else:
                offset = block['text'].find(raw)
                if offset < 0 or block['text'].find(raw, offset + 1) >= 0:
                    raise ValueError('Source field is absent or ambiguous in original block: '
                                     + record['block_id'])
            try:
                parsed = json.loads(raw)
            except (ValueError, TypeError):
                parsed, ranges = None, {}
            else:
                ranges = json_ranges(raw)
            self.cache[key] = (raw, offset, parsed, ranges)
            self.field_blocks[key] = block['block_id']
        return self.cache[key]

    def span(self, record, start, end, alternative_index=None):
        raw, offset, _, _ = self.field(record, alternative_index)
        if not 0 <= start < end <= len(raw):
            raise ValueError('Invalid original source range')
        block = self.blocks[self.field_blocks[(record['block_id'], alternative_index)]]
        return dict(block_id=block['block_id'], pdf_page=block['pdf_page'],
                    start_char=offset + start, end_char=offset + end,
                    source_locator=copy.deepcopy(block['source_locator']))

    def cell(self, ref):
        source = ref['source_record']
        record = self.records[source['block_id']]
        alternative_index = source.get('alternative_index')
        raw, _, parsed, ranges = self.field(record, alternative_index)
        pointer = ref['json_pointer']
        value = resolve_pointer(parsed, pointer)
        if isinstance(value, dict):
            pointer += '/text'
            value = resolve_pointer(parsed, pointer)
        start, end = ranges[pointer]
        # Exclude JSON quotes, but preserve escapes exactly as stored.
        if isinstance(value, str):
            start, end = start + 1, end - 1
        while start < end and raw[start].isspace():
            start += 1
        while end > start and raw[end - 1].isspace():
            end -= 1
        if start == end:
            return None
        result = self.span(record, start, end, alternative_index)
        ref['original_block_id'] = result['block_id']
        ref['source_span'] = copy.deepcopy(result)
        return result

    def content(self, record, piece, alternative_index=None):
        raw, _, parsed, ranges = self.field(record, alternative_index)
        normalized = re.sub(r'\s+', ' ', piece).strip()
        if parsed is not None:
            keys = {'text', 'label', 'title', 'name', 'description', 'value',
                    'unit', 'percentage', 'date', 'year', 'display'}
            spans = []
            for pointer, (start, end) in sorted(ranges.items(), key=lambda item: item[1]):
                if pointer.rsplit('/', 1)[-1] not in keys:
                    continue
                value = resolve_pointer(parsed, pointer)
                if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                    continue
                cleaned = re.sub(r'\s+', ' ', str(value)).strip()
                if cleaned and cleaned in normalized:
                    if isinstance(value, str):
                        start, end = start + 1, end - 1
                    spans.append(self.span(record, start, end, alternative_index))
            if spans:
                return spans
        # For plain text, retain the exact split fragment when available.
        offset = raw.find(piece)
        if offset >= 0 and piece:
            return [self.span(record, offset, offset + len(piece), alternative_index)]
        return [self.span(record, 0, len(raw), alternative_index)] if raw else []

    def object_span(self, ref):
        source = ref['source_record']
        record = self.records[source['block_id']]
        alternative_index = source.get('alternative_index')
        _, _, _, ranges = self.field(record, alternative_index)
        pointer = ref['json_pointer']
        # Explicit VLM row arrays keep the whole original row object together.
        if '/cells/' in pointer and '/items/' in pointer:
            pointer = pointer.rsplit('/cells/', 1)[0]
        start, end = ranges[pointer]
        return self.span(record, start, end, alternative_index)

    @staticmethod
    def same_row(label, value):
        if label.get('row_range') and value.get('row_range'):
            return label['row_range'] == value['row_range']
        a, b = label.get('json_pointer', ''), value.get('json_pointer', '')
        return '/cells/' in a and '/cells/' in b and a.rsplit('/cells/',1)[0] == b.rsplit('/cells/',1)[0]

    def anchor(self, chunk, piece, max_source_chars=4000):
        record = self.records[chunk['source_record_ids'][0]]
        spans = []
        seen = set()

        def add(span):
            if span is None:
                return
            key = (span['block_id'], span['start_char'], span['end_char'])
            if key not in seen:
                spans.append(span)
                seen.add(key)

        context = chunk.get('table_context', {})
        for name in ('title_source', 'unit_source'):
            ref = context.get(name, {})
            if ref.get('block_id') and ref['block_id'] not in chunk['source_record_ids']:
                chunk['source_record_ids'].append(ref['block_id'])
        facts = context.get('cells', [])
        candidates = []
        for fact in facts:
            for ref in [*fact['column_header_sources'], *fact['row_header_sources'], fact['source_cell']]:
                self.cell(ref)
            row = [self.object_span(fact['source_cell'])]
            row.extend(self.object_span(ref) for ref in fact['row_header_sources']
                       if self.same_row(ref, fact['source_cell']))
            if len({span['block_id'] for span in row}) != 1:
                raise ValueError('A physical table row crosses original extraction blocks')
            window = copy.deepcopy(row[0])
            window['start_char'] = min(s['start_char'] for s in row)
            window['end_char'] = max(s['end_char'] for s in row)
            candidates.append((window, [fact]))
        if not facts:
            role = chunk['search_projection']['role']
            if role == 'primary':
                for span in self.content(record, piece):
                    add(span)
            else:
                ids = chunk['search_projection']['variant_source_block_ids']
                for index, alternative in enumerate(record.get('source_alternatives', [])):
                    if alternative['block_id'] in ids:
                        for span in self.content(record, piece, index):
                            add(span)
        candidates.extend((span, []) for span in spans)
        if not candidates:
            raise ValueError('No original source anchors for ' + chunk['chunk_id'])
        groups = []
        for span, mapped in candidates:
            if (groups and groups[-1][0]['block_id'] == span['block_id']
                    and max(groups[-1][0]['end_char'],span['end_char'])
                    - min(groups[-1][0]['start_char'],span['start_char']) <= max_source_chars):
                window, group_facts = groups[-1]
                window['start_char'] = min(window['start_char'],span['start_char'])
                window['end_char'] = max(window['end_char'],span['end_char'])
                group_facts.extend(mapped)
            else:
                groups.append((copy.deepcopy(span),list(mapped)))
        results = []
        for window, group_facts in groups:
            result = copy.deepcopy(chunk)
            result['source_spans'] = [window]
            result['source_block_ids'] = [window['block_id']]
            result['source_span_layout'] = 'contiguous_original_window'
            result['text'] = self.blocks[window['block_id']]['text'][window['start_char']:window['end_char']]
            result['char_count'] = len(result['text'])
            result['text_origin'] = 'exact_contiguous_unverified_extraction_not_verbatim_pdf_quote'
            result['search_projection']['text_is_source_fragments'] = False
            result['search_projection']['source_window_exceeds_target'] = len(result['text']) > max_source_chars
            if len(groups) > 1:
                # Rebuild each split projection from only its own mapped facts.
                context = result.get('table_context', {})
                lines = [result['document_title']]
                for note in result.get('chart_context',{}).get('shared_notes',[]):
                    lines.append('공통 조사조건: '+note['text'].strip())
                if context.get('title'):lines.append('표 소제목: '+context['title'])
                if context.get('unit'):lines.append('(단위: '+context['unit']+')')
                if group_facts:
                    for fact in group_facts:
                        labels = [*fact['column_header_path'], *fact['row_header_path']]
                        lines.append(' / '.join(labels)+': '+fact['value'])
                else:
                    # The exact source slice is safe search content when a
                    # non-table projection must be divided across source fields.
                    lines.append(result['text'])
                result['search_text'] = unicodedata.normalize('NFKC','\n'.join(lines))
            if 'table_context' in result:
                result['table_context']['cells'] = copy.deepcopy(group_facts)
                finalize(result['table_context'], self)
                if result['table_context'].get('structure_issues'):
                    result['review_required'] = True
                unit = result['table_context'].get('unit')
                if unit and '(단위' not in result['search_text']:
                    lines = result['search_text'].splitlines()
                    lines.insert(1, '(단위: ' + unit + ')')
                    result['search_text'] = '\n'.join(lines)
            digest = hashlib.sha256(json.dumps(dict(table_context_schema=SCHEMA_VERSION,window=window,role=result['search_projection']['role'],
                search_text=result['search_text']),sort_keys=True).encode()).hexdigest()[:20]
            result['chunk_id'] = record['block_id']+':sourcechunk_'+digest
            self.review(result)
            results.append(result)
        return results

    def review(self, chunk):
        # Keep every source's review state; never treat mapping as approval.
        reviews = []
        for source_id in dict.fromkeys([*chunk['source_block_ids'], *chunk['source_record_ids'],
                                        *chunk['search_projection'].get('page_context_record_ids', [])]):
            block = self.blocks[source_id]
            reviews.append(dict(block_id=source_id, review_required=block.get('review_required', False),
                                review_reasons=copy.deepcopy(block.get('review_reasons', [])),
                                answer_policy=block.get('answer_policy', chunk['answer_policy'])))
        if chunk.get('table_context', {}).get('structure_issues'):
            for review in reviews:
                if review['block_id'] in chunk['source_block_ids']:
                    review['review_required'] = True
                    reason = 'table_source_layout_requires_review'
                    if reason not in review['review_reasons']:
                        review['review_reasons'].append(reason)
        chunk['block_reviews'] = reviews
        chunk['review_required'] |= any(r['review_required'] for r in reviews)
        if chunk['review_required']:
            chunk['answer_policy'] = 'cite_with_uncertainty_do_not_resolve_conflicts'
