"""Exercise actual worker supervision with a tiny local subprocess, no models."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docling_runtime import DoclingRunner

WORKER = r'''
import argparse, json, os, sys
from pathlib import Path
p=argparse.ArgumentParser()
for flag in ('pdf','page','dest','diagnostic-dir','threads','pdf-backend','ready'):
    p.add_argument('--'+flag)
p.add_argument('--serve',action='store_true')
p.add_argument('--no-quantize',action='store_true')
a=p.parse_args()
scenario=Path(__file__).with_name('scenario.txt').read_text()
folder=Path(a.diagnostic_dir)
def stage(name,**kw):
    with (folder/'stages.jsonl').open('a') as f:
        f.write(json.dumps(dict(stage=name,**kw))+'\n')
def convert(job):
    page=int(job['page'])
    with Path(__file__).with_name('calls.jsonl').open('a') as f:
        f.write(json.dumps(dict(backend=a.pdf_backend,page=page,pid=os.getpid()))+'\n')
    if scenario=='startup_fail':
        stage('import_easyocr_start');os._exit(2)
    stage('conversion_start',page=page)
    fail=(scenario=='both_fail' or (a.pdf_backend=='default' and scenario not in
        ('committed_crash','launcher_pid_mismatch','wrong_token')))
    if scenario=='selective':fail=a.pdf_backend=='default' and page in (7,8)
    if fail:os._exit(3)
    dest=Path(job['dest']);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(dict(pages={str(page):{}},_reportanchor_runtime={
        'worker_pid':os.getpid()+999 if scenario=='launcher_pid_mismatch' else os.getpid(),
        'page':page,'job_token':'wrong' if scenario=='wrong_token' else
            job.get('job_token',os.environ.get('REPORTANCHOR_DOCLING_JOB_TOKEN')),
        'pdf_backend':a.pdf_backend})))
    stage('cache_commit_done',page=page)
    if scenario in ('committed_crash','launcher_pid_mismatch','wrong_token'):os._exit(3)
if a.serve:
    Path(a.ready).write_text(json.dumps(dict(status='ready')))
    for line in sys.stdin:
        job=json.loads(line);convert(job)
        Path(job['receipt']).write_text(json.dumps(dict(status='committed',job_id=job['job_id'])))
else:convert(dict(page=a.page,dest=a.dest))
'''


class BackendFallback(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.worker=self.root/'worker.py';self.worker.write_text(WORKER)
        self.dest=self.root/'cache/p007.json'

    def run_case(self,scenario='default_fail',**options):
        (self.root/'scenario.txt').write_text(scenario)
        return DoclingRunner(sys.executable,self.worker,self.root/'logs',
                             timeout=5,**options)

    def calls(self):
        p=self.root/'calls.jsonl'
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def test_default_conversion_crash_recovers_once_with_distinct_diagnostics(self):
        with contextlib.redirect_stdout(io.StringIO()), self.run_case() as runner:
            report=runner.ensure('fixture.pdf',7,self.dest)
        self.assertEqual([x['backend'] for x in self.calls()],['default','pypdfium2'])
        self.assertEqual(report['status'],'committed')
        self.assertEqual(report['pdf_backend'],'pypdfium2')
        attempts=report['backend_fallback']['attempts']
        self.assertEqual([x['status'] for x in attempts],['failed','committed'])
        self.assertNotEqual(attempts[0]['diagnostic_dir'],attempts[1]['diagnostic_dir'])
        self.assertEqual(json.loads(self.dest.read_text())['_reportanchor_runtime']['pdf_backend'],'pypdfium2')

    def test_both_backends_fail_preserves_both_errors_without_loop(self):
        with contextlib.redirect_stdout(io.StringIO()), self.run_case('both_fail') as runner:
            with self.assertRaises(RuntimeError):runner.ensure('fixture.pdf',7,self.dest)
            self.assertEqual(runner.last_report['backend_fallback']['status'],'failed')
            self.assertEqual(len(runner.last_report['backend_fallback']['attempts']),2)
        self.assertEqual(len(self.calls()),2)
        self.assertFalse(self.dest.exists())

    def test_existing_cache_is_reused_without_starting_any_worker(self):
        self.dest.parent.mkdir();self.dest.write_text(json.dumps({'pages':{'7':{}}}))
        original=self.dest.read_bytes()
        with self.run_case() as runner:
            report=runner.ensure('fixture.pdf',7,self.dest)
        self.assertEqual(report['status'],'cache_reused')
        self.assertEqual(self.calls(),[])
        self.assertEqual(self.dest.read_bytes(),original)

    def test_explicit_pdfium_backend_does_not_retry_again(self):
        with contextlib.redirect_stdout(io.StringIO()), self.run_case('both_fail',pdf_backend='pypdfium2') as runner:
            with self.assertRaises(RuntimeError):runner.ensure('fixture.pdf',7,self.dest)
        self.assertEqual([x['backend'] for x in self.calls()],['pypdfium2'])

    def test_explicit_disable_preserves_old_single_backend_behavior(self):
        with contextlib.redirect_stdout(io.StringIO()), self.run_case(backend_fallback=False) as runner:
            with self.assertRaises(RuntimeError):runner.ensure('fixture.pdf',7,self.dest)
        self.assertEqual([x['backend'] for x in self.calls()],['default'])

    def test_import_failure_does_not_trigger_pdf_backend_fallback(self):
        with contextlib.redirect_stdout(io.StringIO()), self.run_case('startup_fail') as runner:
            with self.assertRaises(RuntimeError):runner.ensure('fixture.pdf',7,self.dest)
        self.assertEqual([x['backend'] for x in self.calls()],['default'])

    def test_postcommit_crash_keeps_cache_without_reconverting(self):
        with contextlib.redirect_stdout(io.StringIO()), self.run_case('committed_crash') as runner:
            report=runner.ensure('fixture.pdf',7,self.dest)
        self.assertEqual(report['status'],'committed')
        self.assertTrue(report['shutdown_warning'])
        self.assertEqual([x['backend'] for x in self.calls()],['default'])

    def test_persistent_fallback_runner_is_reused_and_closed(self):
        with contextlib.redirect_stdout(io.StringIO()), self.run_case('selective',mode='persistent') as runner:
            runner.ensure('fixture.pdf',7,self.dest)
            fallback=runner._fallback_runner
            child=fallback.process
            runner.ensure('fixture.pdf',8,self.dest.with_name('p008.json'))
            self.assertIs(fallback.process,child)
            runner.ensure('fixture.pdf',9,self.dest.with_name('p009.json'))
            self.assertEqual(runner.last_report['pdf_backend'],'default')
        self.assertIsNone(runner.process)
        self.assertIsNone(fallback.process)
        self.assertEqual([x['backend'] for x in self.calls()],
                         ['default','pypdfium2','default','pypdfium2','default'])

    def test_launcher_pid_mismatch_accepts_only_this_job_commit(self):
        for mode in ('isolated','persistent'):
            with self.subTest(mode=mode):
                dest=self.dest.with_name(mode+'.json')
                with contextlib.redirect_stdout(io.StringIO()), self.run_case(
                        'launcher_pid_mismatch',mode=mode) as runner:
                    report=runner.ensure('fixture.pdf',7,dest)
                self.assertEqual(report['status'],'committed')
                self.assertTrue(report['shutdown_warning'])
        self.assertEqual([x['backend'] for x in self.calls()],['default','default'])

    def test_wrong_job_token_cannot_recover_crashed_worker_cache(self):
        for mode in ('isolated','persistent'):
            with self.subTest(mode=mode):
                with contextlib.redirect_stdout(io.StringIO()), self.run_case(
                        'wrong_token',mode=mode,backend_fallback=False) as runner:
                    with self.assertRaises(RuntimeError):
                        runner.ensure('fixture.pdf',7,self.dest.with_name(mode+'.json'))

    def test_commit_identity_checks_page_and_backend_too(self):
        with self.run_case() as runner:
            meta=dict(job_token='nonce',page=7,pdf_backend='default')
            self.assertTrue(runner.cache_committed_by_job({'_reportanchor_runtime':meta},7,'nonce'))
            for key,value in [('page',8),('pdf_backend','pypdfium2'),('job_token','stale')]:
                with self.subTest(key=key):
                    self.assertFalse(runner.cache_committed_by_job(
                        {'_reportanchor_runtime':dict(meta,**{key:value})},7,'nonce'))


if __name__=='__main__':unittest.main()
