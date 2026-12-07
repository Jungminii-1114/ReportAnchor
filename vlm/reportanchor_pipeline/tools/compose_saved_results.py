"""Compose saved page results for offline review; never parse or call a model.

Later overlays replace whole pages. Raw source folders remain unchanged.
This is not a new end-to-end pipeline run or an extraction quality approval.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

VERSION = 'saved-result-composition-1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def write_rows(path, values):
    path.write_text(''.join(json.dumps(v, ensure_ascii=False)+'\n' for v in values), encoding='utf-8')


def load(root):
    root = Path(root).resolve()
    files = [root/name for name in ('document_result.json', 'manifest.json',
                                   'rag_candidates.jsonl', 'rag_selected.jsonl')]
    data, manifest = read(files[0]), read(files[1])
    doc = data['document']
    identity = (doc['doc_id'], doc['sha256'], doc['page_count'])
    if manifest.get('sha256') != doc['sha256']:
        raise ValueError('Manifest/document identity mismatch: '+str(root))
    pages = {page['pdf_page']: page for page in data['pages']}
    if len(pages) != len(data['pages']) or any(type(p) is not int or not 1 <= p <= doc['page_count'] for p in pages):
        raise ValueError('Duplicate or invalid source page: '+str(root))
    candidates, selected = rows(files[2]), rows(files[3])
    lookup = {r['block_id']: r for r in candidates}
    if len(lookup) != len(candidates):
        raise ValueError('Duplicate candidate ID: '+str(root))
    for record in [*candidates, *selected]:
        if ((record['doc_id'], record['version_sha256']) != identity[:2]
                or record['pdf_page'] not in pages):
            raise ValueError('Record/document/page mismatch: '+str(root))
    for record in selected:
        if not record.get('rag_eligible') or lookup.get(record['block_id']) != record:
            raise ValueError('Selected record differs from saved candidate: '+str(root))
    if len({r['block_id'] for r in selected}) != len(selected):
        raise ValueError('Duplicate selected ID: '+str(root))
    settings = {key: manifest.get(key, default) for key, default in
                [('verbatim_extraction', False), ('vlm_render_scale', None), ('compact_table_context', False)]}
    return dict(root=root, result=data, manifest=manifest, identity=identity, pages=pages,
                candidates=candidates, selected=selected, settings=settings,
                hashes={p.name: digest(p) for p in files})


def compose(base, overlays, output):
    sources = [load(path) for path in [base, *overlays]]
    first = sources[0]
    for source in sources[1:]:
        if source['identity'] != first['identity']:
            raise ValueError('Cannot compose different source PDF identities')
        if source['settings'] != first['settings']:
            raise ValueError('Different prompt/render conditions; keep this experiment separate: '+str(source['root']))
    out = Path(output).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Use a new empty output folder')
    if any(out == source['root'] or source['root'] in out.parents for source in sources):
        raise ValueError('Output must be outside source folders')
    owners = {}
    for index, source in enumerate(sources):
        for number in source['pages']:
            owners[number] = index
    result = copy.deepcopy(first['result'])
    result['pages'] = []
    candidates, selected = [], []
    for number, owner in sorted(owners.items()):
        source = sources[owner]
        page = copy.deepcopy(source['pages'][number])
        page['saved_source_output_root'] = str(source['root'])
        result['pages'].append(page)
        for key, target in [('candidates', candidates), ('selected', selected)]:
            for record in source[key]:
                if record['pdf_page'] == number:
                    record = copy.deepcopy(record)
                    record['source_output_root'] = str(source['root'])
                    target.append(record)
    for values in (candidates, selected):
        if len({r['block_id'] for r in values}) != len(values):
            raise ValueError('Duplicate source record ID after composition')
    regions = [r for page in result['pages'] for r in page.get('selection', {}).get('regions', [])]
    failed_pages = [p['pdf_page'] for p in result['pages'] if p.get('status') != 'selected']
    complete = len(owners) == first['identity'][2] and not failed_pages
    progress = dict(processed_pages=len(owners), total_pages=first['identity'][2], failed_pages=failed_pages,
                    document_pages_complete=complete, requested_pages_complete=complete,
                    ocr_attempts_this_run=0, vlm_attempts_this_run=0,
                    failed_vlm_regions=sum(r.get('vlm', {}).get('status') == 'failed' for r in regions),
                    pending_vlm_regions=sum(r.get('decision') in ('vlm_candidate', 'review_required')
                                            and r.get('vlm', {}).get('status', 'not_run') == 'not_run' for r in regions),
                    unresolved_regions=sum(r.get('decision') == 'review_unresolved' for r in regions),
                    quality_review_regions=sum(r.get('vlm', {}).get('quality_audit', {}).get('status') == 'review_required'
                                               or r.get('vlm', {}).get('status') == 'content_unreadable_requires_review' for r in regions))
    progress['supplements_complete'] = complete and all(
        r.get('ocr', {}).get('status') == 'extracted_unverified' if r.get('decision') == 'ocr_candidate' else
        r.get('vlm', {}).get('status') == 'schema_valid_content_unverified' if r.get('decision') in ('vlm_candidate', 'review_required') else
        r.get('decision') != 'review_unresolved' for r in regions)
    result.update(progress=progress, partial=not complete, quality_status='unverified_requires_source_review')
    result['rag_selection'] = dict(policy_version='saved_source_records_preserved', candidate_records=len(candidates),
                                   selected_records=len(selected), semantic_accuracy='unverified')
    report = dict(version=VERSION, artifact_type='offline_composition_not_new_pipeline_run',
                  input_identity=dict(zip(('doc_id', 'sha256', 'page_count'), first['identity'])),
                  inference_calls_this_run=dict(parser=0, docling=0, ocr=0, vlm=0),
                  source_settings=first['settings'],
                  sources=[dict(root=str(s['root']), input_sha256=s['hashes'],
                                retained_pages=[n for n, owner in sorted(owners.items()) if owner == i])
                           for i, s in enumerate(sources)],
                  processed_pages=len(owners), failed_vlm_regions=progress['failed_vlm_regions'],
                  pending_vlm_regions=progress['pending_vlm_regions'], unresolved_regions=progress['unresolved_regions'],
                  selected_records=len(selected), selected_with_review=sum(r['review_required'] for r in selected),
                  semantic_accuracy='unverified_requires_original_pdf_review',
                  asset_policy='Original source folders retained; resolve relative crop/response paths against saved_source_output_root')
    if any(digest(s['root']/name) != expected for s in sources for name, expected in s['hashes'].items()):
        raise ValueError('Source changed during composition')
    report['inputs_unchanged'] = True
    out.mkdir(parents=True, exist_ok=True)
    write(out/'document_result.json', result)
    write_rows(out/'rag_candidates.jsonl', candidates)
    write_rows(out/'rag_selected.jsonl', selected)
    write(out/'manifest.json', dict(sha256=first['identity'][1], doc_id=first['identity'][0],
                                   artifact_type=report['artifact_type'], source_settings=first['settings']))
    selection = dict(document=result['document'], source_result=str(out/'document_result.json'),
                     source_result_sha256=digest(out/'document_result.json'),
                     candidate_records=len(candidates), selected_records=len(selected),
                     selected_with_review=report['selected_with_review'],
                     pages_without_selected_text=sorted(set(owners)-{r['pdf_page'] for r in selected}),
                     inference_calls_this_run=report['inference_calls_this_run'], semantic_accuracy='unverified')
    write(out/'rag_selection_report.json', selection)
    write(out/'composition_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--overlay', action='append', default=[], type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        report = compose(args.base, args.overlay, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, str(exc)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
