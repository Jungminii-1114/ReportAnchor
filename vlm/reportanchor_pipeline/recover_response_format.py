"""Reparse saved failed responses into a NEW output; no network/model calls."""
import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import run_pipeline as pipeline
from response_parsing import VERSION


def recover(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or source == output or source in output.parents:
        raise ValueError('Use a new output outside the input directory.')
    result = pipeline.read(source / 'document_result.json')
    recovered, rejected = [], []
    for page in result.get('pages', []):
        for region in page.get('selection', {}).get('regions', []):
            prior = region.get('vlm', {})
            if prior.get('status') != 'failed' or prior.get('parts'):
                continue
            try:
                parsed = pipeline.recover_saved_response(prior, source)
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                rejected.append({'region_id': region['region_id'], 'pdf_page': page['pdf_page'],
                                 'reason': str(exc)[:240]})
                continue
            region['vlm'] = {**prior, **pipeline.vlm_result_fields(region, parsed),
                             'recovered_from_saved_response': True,
                             'previous_error': prior.get('error')}
            region['vlm'].pop('error', None)
            proxy = SimpleNamespace(number=page['pdf_page']-1,
                                    rect=SimpleNamespace(height=page['page_size'][1]))
            context = pipeline.region_context(page.get('docling', {}), proxy, region['input_bbox'])
            pipeline.attach_quality_audit(region, context)
            recovered.append({'region_id': region['region_id'], 'pdf_page': page['pdf_page'],
                              'semantic_accuracy': 'unverified_requires_source_review'})
    all_regions = [r for p in result.get('pages', [])
                   for r in p.get('selection', {}).get('regions', [])]
    progress = result.setdefault('progress', {})
    progress['failed_vlm_regions'] = sum(r.get('vlm', {}).get('status') == 'failed' for r in all_regions)
    progress['quality_review_regions'] = sum(
        r.get('vlm', {}).get('quality_audit', {}).get('status') == 'review_required'
        or r.get('vlm', {}).get('status') == 'content_unreadable_requires_review' for r in all_regions)
    report = {'version': VERSION, 'model_calls': 0, 'input_unchanged': True,
              'recovered_regions': recovered, 'rejected_regions': rejected,
              'original_response_bytes_preserved': True,
              'semantic_accuracy': 'unverified_requires_source_review'}
    result.setdefault('postprocessing', []).append(report)
    # Do not change the frozen selection manifest; this is an offline copy of
    # that run, not a rerun of the current selector. Keep original inputs/raw files.
    shutil.copytree(source, output)
    # Export uses RULE for candidate metadata. Retain the source run's value.
    original_rule = pipeline.RULE
    try:
        pipeline.RULE = result.get('rule_version', original_rule)
        pipeline.export(output, result)
    finally:
        pipeline.RULE = original_rule
    pipeline.save(output / 'response_format_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = recover(args.input, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, str(exc) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
