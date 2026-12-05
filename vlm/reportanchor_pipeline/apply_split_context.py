"""Reassemble completed split outputs with row context, without model calls."""
import argparse
import json
from pathlib import Path
import shutil
import sys

from table_split import merge_parts
from split_row_context import VERSION
from rebuild_rag import rebuild


def apply(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or source == output or source in output.parents:
        raise ValueError('Use a new output outside the input directory.')
    file = source / 'document_result.json'
    result = json.loads(file.read_text(encoding='utf-8-sig'))
    updated = 0
    edges = 0
    for page in result.get('pages', []):
        for region in page.get('selection', {}).get('regions', []):
            vlm = region.get('vlm', {})
            parts = vlm.get('parts', [])
            if not parts:
                continue
            if vlm.get('status') != 'schema_valid_content_unverified':
                raise ValueError('Split result is incomplete: ' + region['region_id'])
            old_cells = vlm['extraction']['items']
            merged = merge_parts(parts, parts)
            # Exact source values and geometry must survive the operation.
            fields = ('source_cell_index', 'rows', 'columns', 'text', 'bbox_pdf_pt')
            project = lambda cells: [{key: c[key] for key in fields} for c in cells]
            if project(old_cells) != project(merged['items']):
                raise ValueError('Cell values or geometry differ; refusing to replace saved extraction.')
            vlm['extraction'] = merged
            vlm['row_context_postprocess'] = dict(version=VERSION, model_calls=0,
                verification_status='numbering_inferred_unverified',
                note='Original per-part model responses retained without alteration.')
            edges += len([r for r in merged['relationships'] if r.get('inference_version') == VERSION])
            updated += 1
    if not updated:
        raise ValueError('No completed split table results found.')
    extraction = output / 'extraction'
    # Keep crops, response references and caches usable; never edit the input.
    shutil.copytree(source, extraction)
    (extraction / 'document_result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    rebuild(extraction, output / 'rag')
    for name in ('rag_candidates.jsonl', 'rag_selected.jsonl'):
        shutil.copy2(output / 'rag' / name, extraction / name)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'chunk_embedding'))
    from connect import connect
    from prepare_search import prepare
    connect(output / 'rag', output / 'bridge')
    search = prepare(output / 'bridge', output / 'search', 1000)
    report = dict(version=VERSION, updated_tables=updated, inferred_parent_edges=edges,
                  model_calls=0, original_input_unchanged=True,
                  cell_values_and_coordinates_unchanged=True,
                  semantic_accuracy='unverified_numbering_inference', search=search)
    (output / 'row_context_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    try:
        report = apply(args.input, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.exit(1, str(exc) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
