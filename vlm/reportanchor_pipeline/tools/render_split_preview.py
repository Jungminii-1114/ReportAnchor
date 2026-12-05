"""Render saved table split plans with the existing pipeline renderer. No models."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import sys


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pdf', type=Path, required=True)
    ap.add_argument('--result', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--pipeline-dir', type=Path, default=Path('vlm/reportanchor_pipeline'))
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Output directory already exists; choose a new directory.')
    pipeline = args.pipeline_dir.resolve(strict=True)
    if not (pipeline / 'table_split.py').is_file():
        ap.error('table_split.py not found; check --pipeline-dir')
    sys.path.insert(0, str(pipeline))
    import pymupdf
    import table_split

    result = json.loads(args.result.read_text(encoding='utf-8-sig'))
    if result['document']['sha256'] != sha256(args.pdf):
        ap.error('PDF SHA256 differs from the saved result. No images were written.')
    plans = []
    for page in result.get('pages', []):
        for region in page.get('selection', {}).get('regions', []):
            if region.get('table_split', {}).get('status') == 'planned':
                vlm = region.get('vlm', {})
                if vlm.get('split_version') != table_split.VERSION:
                    ap.error('Saved split version differs from table_split.py')
                parts = vlm.get('parts', [])
                if len(parts) != region['table_split']['planned_parts']:
                    ap.error('Saved split plan is incomplete')
                plans.append((page, region, parts))
    if not plans:
        ap.error('No saved split plans found. Use document_result.json from the plan run.')
    with pymupdf.open(args.pdf) as doc:
        if len(doc) != result['document']['page_count']:
            ap.error('PDF page count differs from saved result')
        # Validate page and crop bounds before creating the output directory.
        for info, region, parts in plans:
            page = doc[info['pdf_page'] - 1]
            if list(page.rect)[2:] != info['page_size']:
                ap.error('Page size differs from saved plan')
            for part in parts:
                for key in ('header_bbox_pdf_pt', 'body_bbox_pdf_pt'):
                    rect = pymupdf.Rect(part[key])
                    if rect.is_empty or rect.is_infinite or not page.rect.contains(rect):
                        ap.error('Invalid saved crop rectangle')
        args.output.mkdir(parents=True)
        cards, records = [], []
        for index, (info, region, parts) in enumerate(plans, 1):
            page = doc[info['pdf_page'] - 1]
            prefix = f'p{info["pdf_page"]:04d}_table{index:02d}'
            original = prefix + '_source.png'
            page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(args.output / original)
            cards.append(f'<h2>Page {info["pdf_page"]} source</h2><p>Check the title, unit, '
                         f'headers, body and footnotes against each part.</p><img class="source" src="{original}">')
            cards.append('<div class="grid">')
            for number, part in enumerate(parts, 1):
                filename = prefix + f'_part{number:03d}.png'
                image = table_split.render_part(page, part)
                (args.output / filename).write_bytes(image)
                record = {k: v for k, v in part.items()
                          if k in ('part_id', 'row_range', 'column_range',
                                   'header_bbox_pdf_pt', 'body_bbox_pdf_pt',
                                   'header_cells', 'body_rows', 'source_ref')}
                record.update(pdf_page=info['pdf_page'], region_id=region['region_id'],
                              image=filename, sha256=hashlib.sha256(image).hexdigest())
                records.append(record)
                label = f'{part["part_id"]} | rows {part["row_range"]} | columns {part["column_range"]}'
                cards.append(f'<section><h3>{html.escape(label)}</h3><img src="{filename}"></section>')
                print('WROTE', filename, flush=True)
            cards.append('</div>')
    metadata = dict(pdf_sha256=result['document']['sha256'], split_version=table_split.VERSION,
                    renderer_sha256=sha256(pipeline / 'table_split.py'),
                    model_calls=0, docling_runs=0, parts=records,
                    note='Saved source geometry rendered without changing the plan. Visual verification required.')
    (args.output / 'preview_manifest.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    markup = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Table split preview</title>'
              '<style>body{font-family:system-ui;margin:24px;background:#f4f5f7;color:#17212b}'
              '.source{max-width:850px;width:100%}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}'
              'section{background:white;padding:12px;border:1px solid #ddd}section img{width:100%}h3{font-size:14px}</style>'
              '<h1>Saved table split preview</h1><p>No model calls or Docling analysis. '
              'Row and column ranges are zero-based, end-exclusive source indices. '
              'Images repeat the original header above each body crop. '
              'Check for clipped text, missing or repeated body rows, header groups and source context.</p>'
              + ''.join(cards) + '</html>')
    (args.output / 'index.html').write_text(markup, encoding='utf-8')
    print(f'DONE: {len(records)} parts; no model calls. Open {args.output / "index.html"}')


if __name__ == '__main__':
    main()
