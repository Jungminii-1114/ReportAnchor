import argparse
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
import embedding_test as m

class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text) + [1, 2]

class Tests(unittest.TestCase):
    def test_split_exact_coverage_and_budget(self):
        text = '한국어 본문. ' * 200
        spans = m.split_text(text, Tokenizer(), 64)
        self.assertEqual(''.join(text[a:b] for a,b in spans), text)
        self.assertTrue(all(m.token_count(Tokenizer(), 'passage: '+text[a:b]) <= 64 for a,b in spans))
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], len(text))
        self.assertTrue(all(a[1] == b[0] for a,b in zip(spans, spans[1:])))

    def test_prepare_preserves_source_and_review(self):
        with tempfile.TemporaryDirectory() as td:
            folder, out = Path(td)/'in', Path(td)/'out'
            folder.mkdir()
            c = {'chunk_id':'a','doc_id':'d','pdf_pages':[1], 'search_text':'본문 '*100,
                 'review_required':True, 'source_locators':[{'bbox':[1,2,3,4]}],
                 'answer_policy':'cite_with_uncertainty_do_not_resolve_conflicts'}
            m.write_jsonl(folder/'chunks.jsonl', [c])
            raw = b'{"source":"full raw record"}\n'
            (folder/'source_records.jsonl').write_bytes(raw)
            chunks, segs = m.prepare([str(folder)], out, Tokenizer(), 64)
            self.assertEqual(chunks[0]['source_locators'], c['source_locators'])
            self.assertTrue(chunks[0]['review_required'])
            self.assertEqual((out/chunks[0]['embedding_source_directory']/'source_records.jsonl').read_bytes(), raw)
            self.assertEqual(''.join(s['search_text'] for s in segs), c['search_text'])
            with self.assertRaises(ValueError):
                m.prepare([str(folder),str(folder)], out, Tokenizer(), 64)

    def test_rank_unique_original_chunks(self):
        cs = [{'chunk_id':'a'}, {'chunk_id':'b'}]
        for c in cs: c['embedding_source_directory']='sources/x'
        segs = [{'chunk_index':0}, {'chunk_index':0}, {'chunk_index':1}]
        result = m.rank_chunks([.9,.8,.7], segs, cs, 5)
        self.assertEqual([x['chunk']['chunk_id'] for x in result], ['a','b'])

    def test_real_http_contract_cache_and_model_identity(self):
        calls = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def reply(self, data):
                body=json.dumps(data).encode(); self.send_response(200); self.end_headers(); self.wfile.write(body)
            def do_GET(self):
                self.reply({'models':[{'name':'bge-m3:latest','digest':'sha256:test'}]}
                           if self.path=='/api/tags' else {'version':'test'})
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append(data)
                self.reply({'embeddings':[[1,len(t)+1] for t in data['input']]})
        server=HTTPServer(('127.0.0.1',0), Handler)
        thread=threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        args=argparse.Namespace(ollama_url=f'http://127.0.0.1:{server.server_port}', timeout=5, batch_size=2)
        try:
            backend=m.Backend('bge', args, 'unused')
            with tempfile.TemporaryDirectory() as td:
                a, stats=m.cached_encode(backend, ['one','two','one'], 'document', Path(td), 2)
                self.assertEqual(stats['new_unique_texts'],2)
                b, stats=m.cached_encode(backend, ['one','two','one'], 'document', Path(td), 2)
                np.testing.assert_array_equal(a,b)
                self.assertEqual(stats['new_unique_texts'],0)
                self.assertEqual(len(calls),1)
                self.assertIs(calls[0]['truncate'], False)
                backend.identity['digest']='new-model'
                m.cached_encode(backend, ['one'], 'document', Path(td), 2)
                self.assertEqual(len(calls),2)
                backend.close()
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_invalid_vectors_and_prefixes(self):
        for invalid in [[[0,0]], [[float('nan'),1]], []]:
            with self.assertRaises(ValueError): m.normalize(invalid,1)
        self.assertEqual(m.formatted('e5','안녕',True),'query: 안녕')
        self.assertEqual(m.formatted('gemma2','본문'),'title: none | text: 본문')
        self.assertEqual(m.formatted('bge','본문'),'본문')
        self.assertTrue(m.formatted('qwen','질문',True).startswith('Instruct: '))

if __name__ == '__main__': unittest.main()
