"""Compare local dense retrieval using existing ReportAnchor v13 chunks. No PDF/VLM calls."""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import numpy as np

VERSION = 'reportanchor-embedding-test/1'
E5 = 'intfloat/multilingual-e5-small'
MODELS = {'gemma2': 'embeddinggemma-2:270m', 'e5': E5,
          'bge': 'bge-m3:latest', 'qwen': 'qwen3-embedding:0.6b'}

def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')

def api(base, route, data=None, timeout=1800):
    req = urllib.request.Request(base.rstrip('/') + route,
          data=None if data is None else json.dumps(data).encode(),
          headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'Ollama HTTP {e.code}: {e.read().decode(errors="replace")[:500]}') from e
    except urllib.error.URLError as e:
        raise RuntimeError('Ollama 연결 실패. Ollama 앱 실행 및 ollama list 확인: ' + str(e.reason)) from e

def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))

def split_text(text, tokenizer, budget=448):
    """Exact character coverage; recursively split, never silently truncate."""
    def recurse(start, end):
        if token_count(tokenizer, 'passage: ' + text[start:end]) <= budget:
            return [(start, end)]
        if end - start < 2:
            raise ValueError('A single character exceeds token budget')
        middle = (start + end) // 2
        # Prefer whitespace near the midpoint without removing any characters.
        positions = [i + 1 for i in range(max(start + 1, middle - 80), min(end - 1, middle + 80))
                     if text[i].isspace()]
        cut = min(positions, key=lambda i: abs(i - middle)) if positions else middle
        return recurse(start, cut) + recurse(cut, end)
    return recurse(0, len(text))

def prepare(inputs, output, tokenizer, budget):
    chunks, segments, seen = [], [], set()
    for input_name in inputs:
        folder = Path(input_name).resolve()
        rows = read_jsonl(folder / 'chunks.jsonl')
        if not rows:
            raise ValueError(f'청크가 없습니다: {folder}')
        # A self-contained copy retains all bridge/source metadata, byte-for-byte.
        identity = digest({'chunks': rows})[:12]
        destination = output / 'sources' / identity
        destination.mkdir(parents=True, exist_ok=True)
        for name in ['manifest.json', 'chunks.jsonl', 'blocks.jsonl', 'pages.jsonl',
                     'source_records.jsonl', 'bridge_report.json']:
            source = folder / name
            if source.exists() and source.resolve() != (destination / name).resolve():
                shutil.copy2(source, destination / name)
        for original in rows:
            c = dict(original)
            cid = c['chunk_id']
            if cid in seen:
                raise ValueError(f'중복 chunk_id: {cid}. 같은 입력을 두 번 넣지 마세요.')
            seen.add(cid)
            text = c.get('search_text')
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'search_text가 없습니다: {cid}')
            c['embedding_source_directory'] = destination.relative_to(output).as_posix()
            index = len(chunks)
            chunks.append(c)
            for start, end in split_text(text, tokenizer, budget):
                segments.append({'chunk_index': index, 'chunk_id': cid,
                    'start_char_in_search_text': start, 'end_char_in_search_text': end,
                    'search_text': text[start:end]})
    write_jsonl(output / 'chunks_with_metadata.jsonl', chunks)
    write_jsonl(output / 'embedding_segments.jsonl', segments)
    return chunks, segments

def normalize(vectors, count):
    a = np.asarray(vectors, dtype=np.float32)
    if a.ndim != 2 or len(a) != count or a.shape[1] == 0 or not np.isfinite(a).all():
        raise ValueError(f'잘못된 임베딩 응답 shape={a.shape}; expected rows={count}')
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norm <= 0):
        raise ValueError('0 벡터를 받았습니다')
    return a / norm

def formatted(alias, text, query=False):
    if alias == 'e5':
        return ('query: ' if query else 'passage: ') + text
    if alias == 'gemma2':
        return ('task: search result | query: ' if query else 'title: none | text: ') + text
    if alias == 'qwen' and query:
        return 'Instruct: Given a question, retrieve relevant passages that answer the question\nQuery: ' + text
    return text

class Backend:
    def __init__(self, alias, args, revision):
        self.alias, self.args, self.model = alias, args, MODELS[alias]
        self.encoder = None
        if alias == 'e5':
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.model, revision=revision, device='cpu',
                                              trust_remote_code=False)
            self.encoder.max_seq_length = 512
            self.identity = {'backend': 'sentence-transformers-cpu', 'model': self.model,
                             'revision': revision,
                             'sentence_transformers': importlib.metadata.version('sentence-transformers'),
                             'transformers': importlib.metadata.version('transformers'),
                             'torch': importlib.metadata.version('torch')}
        else:
            tags = api(args.ollama_url, '/api/tags', timeout=args.timeout)['models']
            found = next((m for m in tags if m.get('name') == self.model or m.get('model') == self.model), None)
            if found is None:
                raise RuntimeError('모델 미설치: ollama pull ' + self.model)
            self.identity = {'backend': 'ollama-local-dense', 'model': self.model,
                             'digest': found['digest'],
                             'server_version': api(args.ollama_url, '/api/version')['version']}
        self.identity['format_version'] = VERSION
        self.identity['query_example'] = formatted(alias, '{text}', True)
        self.identity['document_example'] = formatted(alias, '{text}')

    def encode(self, texts):
        if self.encoder is not None:
            for text in texts:
                if token_count(self.encoder.tokenizer, text) > 512:
                    raise ValueError('E5 512토큰 초과: 입력을 잘라 버리지 않고 중단합니다.')
            return normalize(self.encoder.encode(texts, batch_size=self.args.batch_size,
                         normalize_embeddings=True, convert_to_numpy=True,
                         show_progress_bar=False, prompt=''), len(texts))
        response = api(self.args.ollama_url, '/api/embed', {'model': self.model,
                       'input': texts, 'truncate': False, 'keep_alive': '10m'}, self.args.timeout)
        return normalize(response.get('embeddings', []), len(texts))

    def close(self):
        if self.encoder is None:
            try:
                api(self.args.ollama_url, '/api/embed',
                    {'model': self.model, 'input': [], 'keep_alive': 0}, self.args.timeout)
            except Exception as e:
                print('모델 메모리 해제 안내:', e, flush=True)
        self.encoder = None
        gc.collect()

def cached_encode(backend, texts, kind, output, batch_size):
    folder = output / 'vector_cache' / digest(backend.identity)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'model.json', backend.identity)
    vectors, misses = {}, []
    keys = [digest({'kind': kind, 'text': t}) for t in texts]
    for key, text in dict(zip(keys, texts)).items():
        file = folder / (key + '.npy')
        if file.exists():
            vectors[key] = normalize(np.load(file, allow_pickle=False)[None, :], 1)[0]
        else:
            misses.append((key, text))
    started = time.perf_counter()
    for start in range(0, len(misses), batch_size):
        batch = misses[start:start + batch_size]
        result = backend.encode([t for _, t in batch])
        for (key, _), vector in zip(batch, result):
            temp = folder / (key + '.tmp')
            with temp.open('wb') as f:
                np.save(f, vector, allow_pickle=False)
            temp.replace(folder / (key + '.npy'))
            vectors[key] = vector
        print(f'{backend.alias} {kind}: {min(start+batch_size,len(misses))}/{len(misses)} 신규 입력', flush=True)
    matrix = normalize([vectors[key] for key in keys], len(keys))
    return matrix, {'seconds': round(time.perf_counter() - started, 4),
                    'new_unique_texts': len(misses), 'cached_unique_texts': len(vectors)-len(misses)}

def rank_chunks(scores, segments, chunks, top_k):
    best = {}
    for idx, score in enumerate(scores):
        ci = segments[idx]['chunk_index']
        if ci not in best or score > best[ci][0]:
            best[ci] = (float(score), idx)
    ranked = sorted(best, key=lambda ci: (-best[ci][0], chunks[ci]['chunk_id']))[:top_k]
    return [{'rank': rank+1, 'cosine_similarity': best[ci][0],
             'chunk': chunks[ci], 'matched_segment': segments[best[ci][1]],
             'source_records_path': chunks[ci]['embedding_source_directory']+'/source_records.jsonl'}
            for rank, ci in enumerate(ranked)]

def relevant(query, chunk):
    # Smoke test only: a page match does not prove the returned text answers the question.
    return any(chunk['doc_id'] == target['doc_id'] and
               bool(set(chunk['pdf_pages']) & set(target['pdf_pages']))
               for target in query.get('expected_sources', []))

def evaluate(alias, docs, queries_matrix, queries, chunks, segments, output, k):
    results, reciprocal, hit1, hitk = [], [], [], []
    for query, vector in zip(queries, queries_matrix):
        hits = rank_chunks(docs @ vector, segments, chunks, k)
        first = next((h['rank'] for h in hits if relevant(query, h['chunk'])), None)
        eligible = bool(query.get('expected_sources'))
        if eligible:
            reciprocal.append(1/first if first else 0)
            hit1.append(first == 1)
            hitk.append(first is not None)
        results.append({'query': query, 'expected_page_first_rank': first,
                        'evaluation': 'coarse_page_smoke_test_not_answer_accuracy', 'hits': hits})
    write_jsonl(output / alias / 'search_results.jsonl', results)
    mean = lambda xs: sum(xs)/len(xs) if xs else None
    return {'evaluated_questions': len(hitk), 'page_hit_at_1': mean(hit1),
            f'page_hit_at_{k}': mean(hitk), f'page_mrr_at_{k}': mean(reciprocal)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', nargs='+', required=True, help='v13 청크 폴더들')
    p.add_argument('--output', default='embedding_test_v14')
    p.add_argument('--models', nargs='+', choices=MODELS, default=['gemma2', 'e5', 'bge'])
    p.add_argument('--queries', default=str(Path(__file__).with_name('embedding_queries.jsonl')))
    p.add_argument('--ollama-url', default='http://127.0.0.1:11434')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--segment-tokens', type=int, default=448)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    if args.batch_size < 1 or args.top_k < 1 or not 32 <= args.segment_tokens <= 480:
        p.error('batch-size/top-k >=1, segment-tokens 32~480')
    if urllib.parse.urlparse(args.ollama_url).hostname not in ('localhost', '127.0.0.1', '::1'):
        p.error('이 테스트는 로컬 Ollama 전용입니다. 유료 클라우드로 자동 전송하지 않습니다.')
    output = Path(args.output).resolve()
    if any(output == Path(s).resolve() for s in args.input):
        p.error('output은 input 폴더와 달라야 합니다.')
    output.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    from huggingface_hub import HfApi
    # Resolve once and persist a real immutable revision; never reuse changed weights under same cache key.
    revision_file = output / 'e5_revision.json'
    if revision_file.exists():
        revision = json.loads(revision_file.read_text())['revision']
    else:
        revision = HfApi().model_info(E5).sha
        write_json(revision_file, {'model': E5, 'revision': revision})
    print('공통 입력 길이 검사: E5 tokenizer 로딩 (첫 실행은 다운로드)', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(E5, revision=revision, trust_remote_code=False)
    chunks, segments = prepare(args.input, output, tokenizer, args.segment_tokens)
    queries = read_jsonl(Path(args.queries))
    available = {c['doc_id'] for c in chunks}
    queries = [q for q in queries if not q.get('expected_sources') or
               any(t['doc_id'] in available for t in q['expected_sources'])]
    if not queries:
        raise ValueError('입력 문서에 맞는 테스트 질문이 없습니다. --queries 파일을 준비하세요.')
    for q in queries:
        if token_count(tokenizer, formatted('e5', q['query'], True)) > 512:
            raise ValueError('질문이 E5 입력 제한을 초과합니다: ' + q['query_id'])
    report = {'version': VERSION, 'chunks': len(chunks), 'embedding_segments': len(segments),
              'questions': len(queries), 'review_chunks': sum(bool(c.get('review_required')) for c in chunks),
              'comparison': 'same E5-token-bounded segments, cosine, max segment score per original chunk',
              'scope': 'dense retrieval only; no PDF, OCR, VLM, LLM answer calls',
              'accuracy': 'unverified; page-level smoke questions are not an answer benchmark',
              'tokenizer_revision': revision, 'models': {}, 'errors': {}}
    write_json(output / 'comparison_report.json', report)
    if args.prepare_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    for alias in args.models:
        backend = None
        try:
            print('모델 준비:', alias, MODELS[alias], flush=True)
            started = time.perf_counter()
            backend = Backend(alias, args, revision)
            setup_seconds = time.perf_counter() - started
            documents = [formatted(alias, s['search_text']) for s in segments]
            docs, doc_stats = cached_encode(backend, documents, 'document', output, args.batch_size)
            qvectors, qstats = cached_encode(backend, [formatted(alias, q['query'], True) for q in queries],
                                             'query', output, args.batch_size)
            if docs.shape[1] != qvectors.shape[1]:
                raise ValueError('문서/질문 임베딩 차원 불일치')
            folder = output / alias
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / 'document_vectors.npy', docs, allow_pickle=False)
            np.save(folder / 'query_vectors.npy', qvectors, allow_pickle=False)
            write_json(folder / 'model.json', backend.identity)
            report['models'][alias] = {'identity': backend.identity, 'dimensions': docs.shape[1],
                'setup_seconds': round(setup_seconds, 4), 'document_embedding': doc_stats,
                'query_embedding': qstats, 'vector_bytes': docs.nbytes,
                'speed_note': 'includes inference/load on cache misses; downloads/setup separate; backend and quantization differ',
                **evaluate(alias, docs, qvectors, queries, chunks, segments, output, args.top_k)}
        except Exception as e:
            report['errors'][alias] = f'{type(e).__name__}: {e}'
            print(alias, report['errors'][alias], flush=True)
        finally:
            if backend is not None:
                backend.close()
            write_json(output / 'comparison_report.json', report)
    rows = [{'model': a, 'dimensions': d['dimensions'],
             'new_document_texts': d['document_embedding']['new_unique_texts'],
             'document_seconds': d['document_embedding']['seconds'],
             'query_seconds': d['query_embedding']['seconds'],
             **{k:v for k,v in d.items() if k.startswith('page_')}} for a,d in report['models'].items()]
    if rows:
        with (output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report['errors']:
        sys.exit(1)

if __name__ == '__main__':
    main()
