"""Compare existing isolated/persistent workers with fresh, separate caches."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from docling_runtime import DoclingRunner

HERE = Path(__file__).resolve().parent


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def payload_hash(path):
    data = read(path)
    data.pop('_reportanchor_runtime', None)
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def startup_stats(logs):
    events = logs/'events.jsonl'
    starts = sum(json.loads(s).get('event') == 'worker_started'
                 for s in events.read_text(encoding='utf-8').splitlines()) if events.exists() else 0
    timings = []
    for path in logs.glob('session_*/stages.jsonl'):
        stages = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
        boot = next((s.get('seconds') for s in stages if s['stage']=='worker_boot'), None)
        first = next((s.get('seconds') for s in stages if s['stage']=='conversion_start'), None)
        if boot is not None and first is not None:
            timings.append(round(first-boot, 3))
    return {'worker_starts': starts, 'startup_before_first_conversion_seconds': timings,
            'startup_seconds_sum': round(sum(timings), 3) if timings else None}


def run_mode(pdf, pages, root, args, mode, worker=None):
    logs = root/mode/'diagnostics'
    records = []
    started = time.monotonic()
    with DoclingRunner(args.docling_python, worker or HERE/'docling_page_worker.py', logs,
                       mode=mode, timeout=args.timeout, threads=args.threads,
                       no_quantize=args.no_quantize, retries=args.retries,
                       pdf_backend=args.pdf_backend, backend_fallback=False) as runner:
        for page in pages:
            print('BENCHMARK', mode, 'PAGE', page, flush=True)
            dest = root/mode/'cache'/f'p{page:03d}.json'
            if dest.exists():
                raise RuntimeError('Fresh benchmark cache required: '+str(dest))
            try:
                report = dict(runner.ensure(pdf, page, dest))
                if report.get('status') != 'committed':
                    raise RuntimeError('Benchmark unexpectedly reused cache')
                report['payload_sha256'] = payload_hash(dest)
                report['conversion_seconds'] = read(dest).get('_reportanchor_runtime',{}).get('conversion_seconds')
            except Exception as exc:
                report = {**runner.last_report, 'page':page, 'status':'failed', 'error':str(exc)}
            records.append(report)
            save(root/mode/'page_timings.json', records)
    return {'mode':mode, 'total_wall_seconds':round(time.monotonic()-started,3),
            'failed_pages':[r['page'] for r in records if r['status']!='committed'],
            'shutdown_warning_pages':[r['page'] for r in records if r.get('shutdown_warning')],
            'pages':records, **startup_stats(logs)}


def comparison(results):
    if len(results)!=2:
        return {'status':'both_modes_required'}
    bymode = {r['mode']:r for r in results}
    a,b = bymode['isolated'],bymode['persistent']
    if a['failed_pages'] or b['failed_pages']:
        return {'status':'incomplete_due_to_failures', 'speedup':None}
    left = {p['page']:p['payload_sha256'] for p in a['pages']}
    right = {p['page']:p['payload_sha256'] for p in b['pages']}
    different = [page for page in left if left[page]!=right.get(page)]
    return {'status':'completed', 'speedup':round(a['total_wall_seconds']/max(b['total_wall_seconds'],1e-9),3),
            'saved_seconds':round(a['total_wall_seconds']-b['total_wall_seconds'],3),
            'exact_payload_different_pages':different,
            'semantic_accuracy':'unverified_even_if_payloads_identical'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pdf',type=Path,required=True)
    ap.add_argument('--pages',required=True,help='Comma-separated PDF viewer page numbers; timing sample only')
    ap.add_argument('--output',type=Path,required=True,help='New empty benchmark directory')
    ap.add_argument('--modes',default='isolated,persistent')
    ap.add_argument('--docling-python',default=sys.executable)
    ap.add_argument('--pdf-backend',choices=['default','pypdfium2'],default='pypdfium2')
    ap.add_argument('--no-quantize',action='store_true')
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--timeout',type=float,default=600)
    ap.add_argument('--retries',type=int,default=0)
    args = ap.parse_args()
    try:
        pages = list(dict.fromkeys(int(s.strip()) for s in args.pages.split(',')))
    except ValueError:
        ap.error('--pages must contain comma-separated integers')
    modes = args.modes.split(',')
    if len(modes)!=len(set(modes)) or not modes or any(m not in ('isolated','persistent') for m in modes):
        ap.error('--modes must contain isolated and/or persistent without duplicates')
    if args.threads<1 or args.timeout<=0 or args.retries<0:
        ap.error('Invalid threads/timeout/retries')
    pdf = args.pdf.resolve()
    if not pdf.is_file():
        ap.error('PDF not found: '+str(pdf))
    import pymupdf
    with pymupdf.open(pdf) as doc:
        if not pages or any(p<1 or p>len(doc) for p in pages):
            ap.error('Page number outside PDF')
    root = args.output.resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        ap.error('Use a new empty --output directory; existing results are preserved')
    sha = hashlib.sha256()
    with pdf.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            sha.update(chunk)
    report = {'pdf':str(pdf), 'pdf_sha256':sha.hexdigest(), 'pages':pages,
              'settings':{'backend':args.pdf_backend,'no_quantize':args.no_quantize,
                          'threads':args.threads,'retries':args.retries,'mode_order':modes},
              'notes':['Both modes use fresh independent caches and identical conversion settings.',
                       'Total wall time includes worker startup and shutdown.',
                       'First model download and OS disk caching can affect this single ordered trial.',
                       'This measures Docling only, not VLM or end-to-end pipeline time.'],
              'results':[]}
    save(root/'speed_report.json',report)
    for mode in modes:
        report['results'].append(run_mode(pdf,pages,root,args,mode))
        report['comparison'] = comparison(report['results'])
        save(root/'speed_report.json',report)
    print(json.dumps({'report':str(root/'speed_report.json'),**report['comparison']},ensure_ascii=False,indent=2))
    return 1 if any(r['failed_pages'] for r in report['results']) else 0


if __name__=='__main__':
    sys.exit(main())
