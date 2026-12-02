"""Supervise Docling workers; never load Docling or torch in the parent process."""
import json
from pathlib import Path
import subprocess
import time


def valid_cache(path, page):
    try:
        return str(page) in json.loads(Path(path).read_text(encoding='utf-8-sig')).get('pages', {})
    except (OSError, ValueError, TypeError, AttributeError):
        return False


class DoclingRunner:
    def __init__(self, python, worker, logs, mode='isolated', timeout=600, threads=1,
                 no_quantize=False, retries=0, pdf_backend='default'):
        self.python, self.worker = str(python), str(worker)
        self.logs = Path(logs).resolve()
        self.logs.mkdir(parents=True, exist_ok=True)
        self.mode, self.timeout, self.threads = mode, timeout, threads
        self.no_quantize, self.retries = no_quantize, retries
        if pdf_backend not in ('default','pypdfium2'):
            raise ValueError('Unsupported Docling PDF backend')
        self.pdf_backend = pdf_backend
        self.process = None
        self.handles = []
        self.folder = None
        self.last_report = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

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

    def launch(self, extra):
        self.folder = self.logs / ('session_' + str(time.time_ns()))
        self.folder.mkdir()
        self.handles = [(self.folder/name).open('wb') for name in ('stdout.log', 'stderr.log')]
        try:
            self.process = subprocess.Popen(self.command()+extra, stdin=subprocess.PIPE,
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

    def ensure(self, pdf, page, dest):
        dest = Path(dest).resolve()
        if valid_cache(dest, page):
            self.last_report = {'status': 'cache_reused', 'page': page}
            return self.last_report
        for attempt in range(self.retries+1):
            started = time.monotonic()
            try:
                if self.mode == 'isolated':
                    self.close()
                    self.launch(['--pdf', str(pdf), '--page', str(page), '--dest', str(dest)])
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
                        committed = data.get('_reportanchor_runtime',{}).get('worker_pid') == self.process.pid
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
                           'job_id': job_id, 'receipt': str(receipt)}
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
                    if data.get('_reportanchor_runtime',{}).get('worker_pid') == self.process.pid:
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
