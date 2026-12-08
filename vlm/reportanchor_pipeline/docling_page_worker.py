"""Docling worker with durable stage logs and optional reusable conversion pipeline."""
import argparse
import faulthandler
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

_FAULT_HANDLE = None


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def strip_images(value):
    if isinstance(value, dict):
        return {k: strip_images(v) for k, v in value.items() if k != 'image'}
    if isinstance(value, list):
        return [strip_images(v) for v in value]
    return value


def build_converter(args, event):
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    os.environ['MKL_NUM_THREADS'] = str(args.threads)
    event('import_torch_start')
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    event('import_torch_done')
    event('import_easyocr_start')
    import easyocr
    event('import_easyocr_done')
    # Change only this child process, never installed packages or torch internals.
    reader_class = easyocr.Reader
    signature = inspect.signature(reader_class)
    if args.no_quantize and 'quantize' not in signature.parameters:
        raise RuntimeError('Installed EasyOCR does not expose quantize; profile unsupported')

    def traced_reader(*values, **keywords):
        bound = signature.bind(*values, **keywords)
        if args.no_quantize:
            bound.arguments['quantize'] = False
        event('easyocr_reader_start', quantize=bound.arguments.get('quantize', True))
        reader = reader_class(*bound.args, **bound.kwargs)
        event('easyocr_reader_done')
        return reader
    easyocr.Reader = traced_reader
    event('import_docling_start')
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
    from docling.datamodel.base_models import InputFormat
    event('import_docling_done')
    opt = PdfPipelineOptions()
    opt.do_ocr = True
    opt.do_table_structure = True
    opt.do_picture_classification = True
    opt.do_picture_description = False
    opt.ocr_options = EasyOcrOptions(lang=['ko', 'en'])
    opt.generate_page_images = False
    opt.generate_picture_images = True
    backend_options = {}
    if args.pdf_backend == 'pypdfium2':
        event('backend_import_start', backend=args.pdf_backend)
        from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
        backend_options['backend'] = PyPdfiumDocumentBackend
        event('backend_import_done', backend=args.pdf_backend)
    event('converter_setup_start', backend=args.pdf_backend)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opt, **backend_options)})
    resolved = converter.format_to_options[InputFormat.PDF].backend if hasattr(converter,'format_to_options') else None
    event('backend_selected', requested=args.pdf_backend,
          resolved=getattr(resolved,'__name__','default_or_unavailable'))
    event('converter_setup_done')
    if callable(getattr(converter, 'initialize_pipeline', None)):
        event('pipeline_initialize_start')
        converter.initialize_pipeline(InputFormat.PDF)
        event('pipeline_initialize_done')
    else:
        event('pipeline_initialize_deferred_to_first_conversion')
    return converter


def convert_page(converter, job, args, event):
    page = int(job['page'])
    started = time.monotonic()
    event('conversion_start', page=page)
    result = converter.convert(job['pdf'], page_range=(page, page))
    event('conversion_done', page=page, status=str(result.status))
    if str(result.status).split('.')[-1] != 'SUCCESS':
        raise RuntimeError('Docling status ' + str(result.status))
    event('export_json_start', page=page)
    data = strip_images(result.document.export_to_dict())
    if str(page) not in data.get('pages', {}):
        raise RuntimeError('Unexpected page index')
    event('export_markdown_start', page=page)
    markdown = result.document.export_to_markdown()
    dest = Path(job['dest'])
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Commit JSON only after both exports succeed. A post-commit shutdown crash
    # is diagnosed separately from conversion failure.
    dest.with_suffix('.md.tmp').write_text(markdown, encoding='utf-8')
    dest.with_suffix('.md.tmp').replace(dest.with_suffix('.md'))
    data['_reportanchor_runtime'] = {'profile': 'no_quantize' if args.no_quantize else 'baseline',
        'pdf_backend': args.pdf_backend,
        'threads': args.threads, 'worker_pid': os.getpid(),
        'page': page,
        'job_token': job.get('job_token') or os.environ.get('REPORTANCHOR_DOCLING_JOB_TOKEN'),
        'conversion_seconds': round(time.monotonic()-started, 3)}
    event('cache_commit_start', page=page)
    save(dest, data)
    event('cache_commit_done', page=page)
    print('DOC_SUCCESS', page, flush=True)


def main():
    global _FAULT_HANDLE
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf')
    parser.add_argument('--page', type=int)
    parser.add_argument('--dest')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--no-quantize', action='store_true')
    parser.add_argument('--pdf-backend',choices=['default','pypdfium2'],default='default')
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--ready', type=Path)
    parser.add_argument('--diagnostic-dir', type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    if args.serve and not args.ready:
        parser.error('--serve requires --ready')
    if not args.serve and not (args.pdf and args.page and args.dest):
        parser.error('single-page mode requires --pdf, --page and --dest')
    folder = args.diagnostic_dir or (args.ready.parent if args.serve else Path(args.dest).parent) / ('diagnostic_' + str(time.time_ns()))
    folder.mkdir(parents=True, exist_ok=True)
    _FAULT_HANDLE = (folder/'native_fault.log').open('a', encoding='utf-8', buffering=1)
    faulthandler.enable(file=_FAULT_HANDLE, all_threads=True)
    start = time.monotonic()

    def event(stage, **fields):
        record = {'stage': stage, 'pid': os.getpid(), 'seconds': round(time.monotonic()-start, 3), **fields}
        with (folder/'stages.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False)+'\n')
        print('DOC_STAGE', stage, fields.get('page', ''), flush=True)

    versions = {}
    for name in ('docling', 'docling-core', 'docling-parse', 'easyocr', 'torch', 'torchvision', 'numpy', 'opencv-python','pypdfium2','Pillow'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not-installed'
    save(folder/'environment.json', {'python': sys.version, 'executable': sys.executable,
        'platform': platform.platform(), 'versions': versions,
        'profile': 'no_quantize' if args.no_quantize else 'baseline', 'threads': args.threads,
        'pdf_backend':args.pdf_backend})
    try:
        event('worker_boot')
        converter = build_converter(args, event)
        if args.serve:
            save(args.ready, {'status': 'ready', 'pid': os.getpid()})
            event('worker_ready')
            for line in sys.stdin:
                job = json.loads(line)
                try:
                    convert_page(converter, job, args, event)
                    save(job['receipt'], {'status': 'committed', 'job_id': job['job_id'], 'page': job['page']})
                except Exception as exc:
                    event('page_exception', page=job.get('page'), error=str(exc))
                    traceback.print_exc()
                    save(job['receipt'], {'status': 'failed', 'job_id': job['job_id'], 'error': str(exc)})
                    return 2
        else:
            convert_page(converter, {'pdf': args.pdf, 'page': args.page, 'dest': args.dest}, args, event)
        event('worker_exit')
        return 0
    except Exception as exc:
        event('worker_exception', error=str(exc))
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
