"""Recheck saved OCR/VLM disagreements without inference or text replacement."""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extraction_audit import VERSION, audit_extraction
from run_pipeline import region_context, coverage, page_records


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def reaudit(source, pdf, output):
    import pymupdf
    source, pdf, output = map(lambda p: Path(p).resolve(), (source, pdf, output))
    if output == source or source in output.parents or (output.exists() and any(output.iterdir())):
        raise ValueError('Use a new empty output outside the original result folder')
    inputs = [source / n for n in ('document_result.json', 'manifest.json', 'rag_candidates.jsonl', 'rag_selected.jsonl')]
    before = {p.name: sha(p) for p in inputs}
    result = read(inputs[0])
    if sha(pdf) != result['document']['sha256']:
        raise ValueError('PDF SHA256 differs from saved extraction')
    changes, checked = [], 0
    with pymupdf.open(pdf) as document:
        for entry in result['pages']:
            page = document[entry['pdf_page'] - 1]
            for region in entry.get('selection', {}).get('regions', []):
                vlm = region.get('vlm', {})
                extraction = vlm.get('extraction')
                if extraction is None:
                    continue
                checked += 1
                frozen = copy.deepcopy(extraction)
                old = vlm.get('quality_audit', {})
                context = region_context(entry.get('docling', {}), page, region['input_bbox'])
                masks = region.get('separate_text_regions', []) + region.get('context_masks', [])
                context = [item for item in context if not any(coverage(item['bbox_pdf_pt'], mask['bbox']) >= .5 for mask in masks)]
                audit = audit_extraction(extraction, context, region)
                # Do not remove existing reasons, including repaired-response warnings.
                for flag in old.get('flags', []):
                    if flag not in audit['flags']:
                        audit['flags'].append(flag)
                if audit['flags'] or old.get('status') == 'review_required':
                    audit['status'] = 'review_required'
                vlm['quality_audit'] = audit
                assert frozen == extraction
                if old.get('status') != 'review_required' and audit['status'] == 'review_required':
                    changes.append({'pdf_page': entry['pdf_page'], 'region_id': region['region_id'],
                                    'flag_codes': sorted({f['code'] for f in audit['flags']})})
    records = []
    for entry in result['pages']:
        root = entry.get('saved_source_output_root', str(source))
        for record in page_records(entry, result['document']['doc_id'], result['document']['sha256']):
            record['source_output_root'] = root
            records.append(record)
    selected = [r for r in records if r['rag_eligible']]
    # Previously required review may not disappear during this metadata-only step.
    old_selected = [json.loads(s) for s in inputs[3].read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    old_by_id = {r['block_id']: r for r in old_selected}
    for r in selected:
        prior = old_by_id.get(r['block_id'], {})
        if prior.get('review_required'):
            r['review_required'] = True
            for reason in prior.get('review_reasons', []):
                if reason not in r['review_reasons']:
                    r['review_reasons'].append(reason)
    if {r['block_id']: r['primary_text'] for r in selected} != {r['block_id']: r['primary_text'] for r in old_selected}:
        raise ValueError('Selected source content changed; stopping metadata-only audit')
    regions = [r for e in result['pages'] for r in e.get('selection', {}).get('regions', [])]
    result.setdefault('progress', {})['quality_review_regions'] = sum(r.get('vlm', {}).get('quality_audit', {}).get('status') == 'review_required' or r.get('vlm', {}).get('status') == 'content_unreadable_requires_review' for r in regions)
    history = result.get('postprocessing', [])
    if not isinstance(history, list):
        history = [history]
    result['postprocessing'] = [*history, {'disagreement_audit': VERSION}]
    report = dict(version=VERSION, checked_vlm_regions=checked, newly_flagged_regions=changes,
                  selected_records=len(selected), selected_with_review=sum(bool(r['review_required']) for r in selected),
                  inference_calls_this_run=dict(parser=0, docling=0, ocr=0, vlm=0),
                  selected_text_unchanged=True, semantic_accuracy='unverified',
                  limitation='Review flags are not error verdicts. OCR and VLM can both be wrong.',
                  inputs_unchanged=all(sha(p) == before[p.name] for p in inputs))
    manifest = read(inputs[1])
    manifest.update(artifact_type='offline_disagreement_reaudit_not_new_pipeline_run',
                    source_output_root=str(source), disagreement_audit=VERSION)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [('document_result.json', result), ('manifest.json', manifest), ('disagreement_report.json', report)]:
        (output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for name, rows in [('rag_candidates.jsonl', records), ('rag_selected.jsonl', selected)]:
        (output/name).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True)
    ap.add_argument('--pdf', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    print(json.dumps(reaudit(args.input, args.pdf, args.output), ensure_ascii=False, indent=2))
