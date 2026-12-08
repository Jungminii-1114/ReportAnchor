"""Parse one response, allowing only traceable, content-preserving syntax repairs."""
import hashlib
import json
import re

VERSION = 'response-format-recovery-1'


class ParsedExtraction(dict):
    def __init__(self, value, audit):
        super().__init__(value)
        self.format_recovery = audit


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def _constant(value):
    raise ValueError('Non-finite JSON number: ' + value)


def validate_extraction(content):
    if not isinstance(content, str):
        raise ValueError('Expected string model content')
    content = content.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*\n(.*?)\n\s*```', content, re.I | re.S)
    if fenced:
        content = fenced.group(1).strip()
    obj = json.loads(content, object_pairs_hook=_pairs, parse_constant=_constant)
    if not isinstance(obj, dict) or not isinstance(obj.get('kind'), str):
        raise ValueError('Expected object with string kind')
    for key in ('items', 'relationships', 'issues'):
        if not isinstance(obj.get(key), list):
            raise ValueError('Missing or invalid list: ' + key)
    if any(not isinstance(x, dict) for key in ('items', 'relationships') for x in obj[key]):
        raise ValueError('items/relationships must contain objects')
    if any(not isinstance(x, str) for x in obj['issues']):
        raise ValueError('issues must contain strings')
    return obj


def _key_quote_repair(content):
    # Track lexical state. A schema-looking substring inside a text value must
    # never be edited. Only one root-level list-key quote may be inserted.
    starts = set()
    quoted = escaped = False
    depth = 0
    for pos, char in enumerate(content):
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            if depth == 1:
                starts.add(pos)
            quoted = True
        elif char in '{[':
            depth += 1
        elif char in '}]':
            depth -= 1
    matches = [m for m in re.finditer(r'"(?P<key>items|relationships|issues):(?=\s*\[)', content)
               if m.start() in starts]
    if len(matches) != 1:
        return None
    match = matches[0]
    prefix = content[:match.start()].rstrip()
    if not prefix or prefix[-1] not in '{,':
        return None
    offset = match.end('key')
    return (content[:offset] + '"' + content[offset:],
            {'operation': 'insert_missing_key_quote', 'key': match.group('key'), 'offset': offset})


def decode_response_content(content):
    """Never choose a JSON substring, close containers, fill values or edit text."""
    if not isinstance(content, str):
        raise ValueError('Expected string model content')
    original = content
    edits = []
    normalized = content.strip()
    # A complete ordinary Markdown fence is supported by the strict parser.
    # A bare language marker is accepted only if ALL remaining content parses.
    if re.match(r'^json\s*\n', normalized, re.I):
        normalized = re.sub(r'^json\s*\n', '', normalized, count=1, flags=re.I).strip()
        if normalized.endswith('```'):
            normalized = normalized[:-3].rstrip()
        edits.append({'operation': 'remove_bare_json_wrapper'})
    try:
        obj = validate_extraction(normalized)
    except json.JSONDecodeError:
        repaired = _key_quote_repair(normalized)
        if repaired is None:
            raise
        normalized, edit = repaired
        obj = validate_extraction(normalized)
        edits.append(edit)
    if not edits:
        return obj
    return ParsedExtraction(obj, {
        'version': VERSION,
        'status': 'syntax_repaired_content_unverified',
        'edits': edits,
        'original_content_sha256': hashlib.sha256(original.encode('utf-8')).hexdigest(),
        'normalized_content_sha256': hashlib.sha256(normalized.encode('utf-8')).hexdigest(),
        'semantic_accuracy': 'unverified_requires_source_review',
    })
