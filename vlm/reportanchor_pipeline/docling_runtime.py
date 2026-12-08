"""Supervise Docling workers; never load Docling or torch in the parent process."""
import json
import copy
import os
from pathlib import Path
import subprocess
import time
import uuid


def valid_cache(path, page):
    try:
        return str(page) in json.loads(Path(path).read_text(encoding='utf-8-sig')).get('pages', {})
    except (OSError, ValueError, TypeError, AttributeError):
        return False


class DoclingRunner:
    def __init__(self, python, worker, logs, mode='isolated', timeout=600, threads=1,
                 no_quantize=False, retries=0, pdf_backend='default', backend_fallback=True):
        self.python, self.worker = str(python), str(worker)
        self.logs = Path(logs).resolve()
        self.logs.mkdir(parents=True, exist_ok=True)
        self.mode, self.timeout, self.threads = mode, timeout, threads
        self.no_quantize, self.retries = no_quantize, retries
        if pdf_backend not in ('default','pypdfium2'):
            raise ValueError('Unsupported Docling PDF backend')
        self.pdf_backend = pdf_backend
        self.backend_fallback = backend_fallback
        self._fallback_runner = None
        self.process = None
        self.handles = []
        self.folder = None
        self.last_report = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.close()
        finally:
            if self._fallback_runner:
                self._fallback_runner.close()

    def record(self, **fields):
        with (self.logs/'events.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'time': time.time(), **fields}, ensure_ascii=False)+'\n')

    def command(self):
        cmd = [self.python, '-X', 'faulthandler', self.worker,
               '--diagnostic-dir', str(self.folder), '--threads', str(self.threads),
               '--pdf-backend',self.pdf_backend]
        if self.no_quantize:
            cmd.append('--no-quantize')
        return cmd

    def launch(self, extra, job_token=None):
        self.folder = self.logs / ('session_' + str(time.time_ns()))
        self.folder.mkdir()
        self.handles = [(self.folder/name).open('wb') for name in ('stdout.log', 'stderr.log')]
        try:
            env = os.environ.copy()
            if job_token:
                env['REPORTANCHOR_DOCLING_JOB_TOKEN'] = job_token
            self.process = subprocess.Popen(self.command()+extra, stdin=subprocess.PIPE, env=env,
                stdout=self.handles[0], stderr=self.handles[1])
        except BaseException:
            self.close()
            raise
        self.record(event='worker_started', mode=self.mode, pid=self.process.pid,
                    diagnostic_dir=str(self.folder), no_quantize=self.no_quantize,pdf_backend=self.pdf_backend)
        print('DOCLING WORKER START', self.process.pid, self.mode, flush=True)

    def exit_description(self):
        code = self.process.poll() if self.process else None
        stage = None
        try:
            for line in (self.folder/'stages.jsonl').read_text(encoding='utf-8').splitlines():
                stage = json.loads(line).get('stage')
        except (OSError, ValueError):
            pass
        return {'exit_code': code, 'exit_hex': hex(code & 0xffffffff) if code is not None else None,
                'last_stage': stage, 'diagnostic_dir': str(self.folder)}

    def wait_file(self, path, deadline):
        while True:
            if path.is_file():
                return json.loads(path.read_text(encoding='utf-8-sig'))
            if self.process.poll() is not None:
                raise RuntimeError('Docling worker exited: '+json.dumps(self.exit_description()))
            if time.monotonic() >= deadline:
                raise TimeoutError('Docling worker timed out: '+json.dumps(self.exit_description()))
            time.sleep(.05)

    def close(self):
        if self.process:
            if self.process.stdin:
                try:
                    self.process.stdin.close()
                except OSError:
                    pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
                self.record(event='worker_forced_stop', diagnostic_dir=str(self.folder))
            self.record(event='worker_stopped', **self.exit_description())
            self.process = None
        for handle in self.handles:
            handle.close()
        self.handles = []

    def conversion_failed(self, report):
        """Retry only conversion-stage failures, not missing modules or disk errors."""
        try:
            events = [json.loads(line) for line in
                      (Path(report['diagnostic_dir'])/'stages.jsonl').read_text(encoding='utf-8').splitlines()
                      if line.strip()]
        except (OSError, ValueError, KeyError, TypeError):
            return False
        substantive = [event for event in events
                       if event.get('stage') not in ('page_exception', 'worker_exception')]
        starts = [event for event in substantive if event.get('stage') == 'conversion_start']
        return (bool(starts) and starts[-1].get('page') == report.get('page')
                and bool(substantive) and substantive[-1].get('stage') in
                ('conversion_start', 'conversion_done'))

    def ensure(self, pdf, page, dest):
        started = time.monotonic()
        try:
            return self._ensure_backend(pdf, page, dest)
        except Exception:
            primary = copy.deepcopy(self.last_report)
            if (not self.backend_fallback or self.pdf_backend != 'default'
                    or not self.conversion_failed(primary)):
                raise
        primary.setdefault('pdf_backend', 'default')
        primary.setdefault('mode', self.mode)
        primary.setdefault('seconds', round(time.monotonic()-started, 3))
        # Primary attempts have already closed the failed process. A separate
        # runner preserves backend identity and can reuse its models on later pages.
        self.record(event='backend_fallback_started', page=page,
                    from_backend='default', to_backend='pypdfium2', primary_failure=primary)
        print('DOCLING BACKEND FALLBACK', page, 'default -> pypdfium2', flush=True)
        if self._fallback_runner is None:
            self._fallback_runner = DoclingRunner(self.python, self.worker, self.logs,
                mode=self.mode, timeout=self.timeout, threads=self.threads,
                no_quantize=self.no_quantize, retries=0, pdf_backend='pypdfium2',
                backend_fallback=False)
        fallback = self._fallback_runner
        try:
            fallback.ensure(pdf, page, dest)
        except Exception as exc:
            self.last_report = copy.deepcopy(fallback.last_report)
            self.last_report.update(status='failed', requested_pdf_backend='default',
                pdf_backend='pypdfium2', seconds=round(time.monotonic()-started, 3),
                backend_fallback={'used': True, 'status': 'failed',
                                  'attempts': [primary, copy.deepcopy(fallback.last_report)]})
            self.record(event='backend_fallback_failed', **self.last_report)
            raise RuntimeError('Docling default and pypdfium2 conversion failed; '
                               + str(exc)) from exc
        self.last_report = copy.deepcopy(fallback.last_report)
        self.last_report.update(requested_pdf_backend='default',
            seconds=round(time.monotonic()-started, 3),
            backend_fallback={'used': True, 'status': 'recovered',
                              'attempts': [primary, copy.deepcopy(fallback.last_report)]})
        self.record(event='backend_fallback_committed', **self.last_report)
        return self.last_report

    def cache_committed_by_job(self, data, page, job_token):
        """A launcher PID need not equal the actual Windows worker PID."""
        runtime = data.get('_reportanchor_runtime', {})
        return (runtime.get('job_token') == job_token
                and runtime.get('page') == page
                and runtime.get('pdf_backend') == self.pdf_backend)

    def _ensure_backend(self, pdf, page, dest):
        dest = Path(dest).resolve()
        if valid_cache(dest, page):
            self.last_report = {'status': 'cache_reused', 'page': page}
            return self.last_report
        for attempt in range(self.retries+1):
            started = time.monotonic()
            job_token = uuid.uuid4().hex
            try:
                if self.mode == 'isolated':
                    self.close()
                    self.launch(['--pdf', str(pdf), '--page', str(page), '--dest', str(dest)], job_token)
                    try:
                        code = self.process.wait(timeout=self.timeout)
                    except subprocess.TimeoutExpired:
                        raise TimeoutError('Docling page timeout') from None
                    info = self.exit_description()
                    # A valid cache is accepted after a crash only if this worker
                    # demonstrably committed it; retain the abnormal exit as a warning.
                    committed = False
                    if valid_cache(dest, page):
                        data = json.loads(dest.read_text(encoding='utf-8'))
                        committed = self.cache_committed_by_job(data, page, job_token)
                    if code and not committed:
                        raise RuntimeError('Docling worker exited: '+json.dumps(info))
                    warning = info if code else None
                    self.close()
                else:
                    if not self.process or self.process.poll() is not None:
                        self.close()
                        ready = self.logs/('ready_'+str(time.time_ns())+'.json')
                        self.launch(['--serve', '--ready', str(ready)])
                        self.wait_file(ready, started+self.timeout)
                        ready.unlink()
                    job_id = str(time.time_ns())
                    receipt = self.folder / ('result_'+job_id+'.json')
                    job = {'pdf': str(pdf), 'page': page, 'dest': str(dest),
                           'job_id': job_id, 'receipt': str(receipt), 'job_token': job_token}
                    self.process.stdin.write((json.dumps(job)+'\n').encode('utf-8'))
                    self.process.stdin.flush()
                    reply = self.wait_file(receipt, time.monotonic()+self.timeout)
                    if reply.get('job_id') != job_id or reply.get('status') != 'committed':
                        raise RuntimeError('Docling conversion failed: '+json.dumps(reply))
                    warning = None
                if not valid_cache(dest, page):
                    raise RuntimeError('Docling did not produce a valid page cache')
                self.last_report = {'status': 'committed', 'page': page, 'mode': self.mode,
                    'pdf_backend':self.pdf_backend,
                    'attempt': attempt+1, 'seconds': round(time.monotonic()-started,3),
                    'profile': 'no_quantize' if self.no_quantize else 'baseline',
                    'diagnostic_dir': str(self.folder), 'shutdown_warning': warning}
                self.record(event='page_committed', **self.last_report)
                print('DOCLING PAGE DONE', page, self.last_report['seconds'], 'seconds', flush=True)
                return self.last_report
            except Exception as exc:
                info = self.exit_description()
                # Native destruction can crash between the durable JSON commit
                # and the IPC receipt. Preserve that result, with an explicit
                # shutdown warning, rather than converting it a second time.
                if self.process and self.process.poll() is not None and valid_cache(dest, page):
                    data = json.loads(dest.read_text(encoding='utf-8'))
                    if self.cache_committed_by_job(data, page, job_token):
                        self.last_report = {'status': 'committed', 'page': page, 'mode': self.mode,
                            'pdf_backend':self.pdf_backend,
                            'attempt': attempt+1, 'seconds': round(time.monotonic()-started,3),
                            'profile': 'no_quantize' if self.no_quantize else 'baseline',
                            'diagnostic_dir': str(self.folder), 'shutdown_warning': info,
                            'receipt_recovered_from_durable_commit': True}
                        self.record(event='page_committed_with_worker_exit', **self.last_report)
                        self.close()
                        return self.last_report
                self.last_report = {'status': 'failed', 'page': page, 'attempt': attempt+1,
                                    'error': str(exc), **info}
                self.record(event='page_failed', **self.last_report)
                self.close()
                if attempt == self.retries:
                    raise RuntimeError(str(exc)+'; diagnostics='+str(self.folder)) from exc
                print('DOCLING RETRY', page, 'after worker restart', flush=True)
