import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

// Share React with the Node renderer when importing the in-memory bundle.
const { outputFiles } = await build({
  stdin: {
    resolveDir: fileURLToPath(new URL('../src/', import.meta.url)),
    contents: `
      export { AnswerBubble, RegionImageDialog, TableDetails } from './AnswerBubble';
      export { Explorer } from './Explorer';
      export { DocumentInfo } from './Reader';
      export { api } from './api';
      export { ContinuousPdf } from './ContinuousPdf';
      export * as pdfZoom from './pdfZoom';
      export { afterFailure, decodeImage } from './PdfViewer';
    `,
  },
  jsx: 'automatic',
  bundle: true,
  write: false,
  format: 'esm',
  plugins: [{
    name: 'shared-react',
    setup(builder) {
      builder.onResolve({ filter: /^react(\/|$)/ }, ({ path }) => ({
        path: import.meta.resolve(path), external: true,
      }));
    },
  }],
});
const source = Buffer.from(outputFiles[0].contents).toString('base64');
const { AnswerBubble, RegionImageDialog, TableDetails, Explorer, DocumentInfo, api, ContinuousPdf, pdfZoom, afterFailure, decodeImage } =
  await import(`data:text/javascript;base64,${source}`);

function render(component, props) {
  return renderToStaticMarkup(createElement(component, props));
}

const document = { document_id: 'doc', title: '연간 보고서', active: true, page_count: 117 };
const citation = {
  n: 1, document_id: document.document_id, title: document.title, page: 3, chunk_id: 'table:2',
  highlight_block_ids: ['row:1', 'row:2'], region_image: true, quote: '운영비 135',
};

test('table details render the chunk labels in order and omit absent fields', () => {
  const table = {
    table_title: '연간 예산', row_headers: ['지출', '운영비'], column_headers: ['2024', '2025'], unit: '백만원',
  };
  assert.equal(render(TableDetails, { table }), '<dl class="table-context">' +
    '<dt>표</dt><dd>연간 예산</dd><dt>행</dt><dd>지출 · 운영비</dd>' +
    '<dt>열</dt><dd>2024 · 2025</dd><dt>단위</dt><dd>백만원</dd></dl>');
  assert.equal(render(TableDetails, { table: { row_headers: [], column_headers: ['2025'] } }),
    '<dl class="table-context"><dt>열</dt><dd>2025</dd></dl>');
  assert.equal(render(TableDetails, { table: null }), '');
  assert.equal(render(TableDetails, { table: {} }), '');
});

test('region previews announce zoom, keep four initial crops and preserve the fallback indicator', () => {
  const citations = Array.from({ length: 5 }, (_, index) => ({ ...citation, n: index + 1 }));
  const notices = [{ code: 'dense_fallback', text: '검색 방식 변경' }];
  const review = { thread_status: 'complete', answer: { blocks: [], citations, notices } };
  const html = render(AnswerBubble, { review, documents: [document] });
  assert.equal(html.match(/aria-haspopup="dialog"/g)?.length, 4);
  assert.match(html, /연간 보고서 p\.3 원본 영역 확대/);
  assert.match(html, /더 보기 \(1\)/);
  assert.match(html, /class="fallback-dot-tooltip" role="tooltip">검색 방식 변경/);
  assert.doesNotMatch(html, /<dialog|scale=4/);
});

test('zoom dialog requests the same highlighted blocks at high resolution and offers a page jump', () => {
  const url = api.regionImageUrl(citation.document_id, citation.page, citation.chunk_id, citation.highlight_block_ids);
  const html = render(RegionImageDialog, { citation, url });
  assert.match(html, /<dialog[^>]*aria-labelledby=/);
  assert.match(html, /연간 보고서 · p\.3/);
  assert.match(html, /block_id=row%3A1&amp;block_id=row%3A2&amp;scale=4/);
  assert.match(html, /원문 p\.3으로 이동/);
  assert.match(html, /aria-label="닫기"/);
});

test('explorer shows page counts and marks only documents with image readings', () => {
  const documents = [
    { ...document, ocr_pages: [] },
    { ...document, document_id: 'scan', title: '부록', page_count: 5, ocr_pages: [1, 2] },
  ];
  const html = render(Explorer, { documents, selected: new Set() });
  assert.match(html, /117쪽<\/span>/);
  assert.match(html, /5쪽<span class="image-reading-badge">이미지 판독/);
  assert.equal(html.match(/이미지 판독/g)?.length, 1);
});

test('document info shows optional extraction metadata with image page counts', () => {
  const item = { ...document, extractor: 'pymupdf', ocr_pages: [2, 7], ocr_unavailable_pages: [8] };
  const html = render(DocumentInfo, { item });
  assert.match(html, /<dt>추출기<\/dt><dd>pymupdf<\/dd>/);
  assert.match(html, /<dt>이미지 판독<\/dt><dd>2쪽<\/dd>/);
  assert.match(html, /<dt>판독 불가<\/dt><dd>1쪽<\/dd>/);
  assert.doesNotMatch(render(DocumentInfo, { item: document }), /판독|추출기/);
});

test('PDF zoom stays within 50-250% and steps by 10%', () => {
  const { clampZoom, stepZoom, ZOOM_MIN, ZOOM_MAX } = pdfZoom;
  assert.equal(clampZoom(0.1), ZOOM_MIN);
  assert.equal(clampZoom(9), ZOOM_MAX);
  assert.equal(clampZoom(Number.NaN), 1);
  assert.equal(stepZoom(1, 1), 1.1);
  assert.equal(stepZoom(1, -1), 0.9);
  assert.equal(stepZoom(1.04, 1), 1.1);
  assert.equal(stepZoom(1.04, -1), 1);
  assert.equal(stepZoom(ZOOM_MAX, 1), ZOOM_MAX);
  assert.equal(stepZoom(ZOOM_MIN, -1), ZOOM_MIN);
});

test('wheel and pinch zoom move smoothly in the right direction and clamp', () => {
  const { wheelZoom, ZOOM_MAX, ZOOM_MIN } = pdfZoom;
  assert.ok(wheelZoom(1, -100) > 1, 'wheel up zooms in');
  assert.ok(wheelZoom(1, 100) < 1, 'wheel down zooms out');
  const pinch = wheelZoom(1, -4);
  assert.ok(pinch > 1 && pinch < 1.05, 'small pinch deltas give small steps');
  assert.equal(wheelZoom(1, -3, 1), wheelZoom(1, -48), 'line mode is converted to pixels');
  assert.ok(wheelZoom(1, -100000) <= 1.36, 'one huge tick is limited');
  let zoom = 1;
  for (let i = 0; i < 100; i += 1) zoom = wheelZoom(zoom, -120);
  assert.equal(zoom, ZOOM_MAX);
  for (let i = 0; i < 100; i += 1) zoom = wheelZoom(zoom, 120);
  assert.equal(zoom, ZOOM_MIN);
});

test('many tiny pinch deltas accumulate instead of being rounded away', () => {
  const { wheelZoom, zoomPercent } = pdfZoom;
  let zoom = 1;
  for (let i = 0; i < 100; i += 1) zoom = wheelZoom(zoom, -1);
  assert.ok(zoom > 1.25, `100 one-pixel pinches should zoom in, got ${zoom}`);
  assert.equal(zoomPercent(zoom), `${Math.round(zoom * 100)}%`);
  assert.equal(pdfZoom.stepZoom(1.0025, 1), 1.1, 'buttons still snap to the 10% grid');
});

test('a failed sharper render keeps the page that is already shown', () => {
  const shown = { key: 'p1@1.5', baseKey: 'p1', url: 'blob:old' };
  assert.equal(afterFailure(shown, 'p1@3', 'p1'), shown);
  assert.deepEqual(afterFailure(shown, 'p2@1.5', 'p2'), { key: 'p2@1.5', baseKey: 'p2', url: null });
  assert.deepEqual(afterFailure(null, 'p1@1.5', 'p1'), { key: 'p1@1.5', baseKey: 'p1', url: null });
});

test('a replacement page that fails to decode is reported as a failure', async () => {
  const original = globalThis.Image;
  try {
    delete globalThis.Image;
    assert.equal(await decodeImage('blob:any'), true, 'no Image API means no pre-decoding');
    globalThis.Image = class { decode() { return Promise.reject(new Error('broken')); } };
    assert.equal(await decodeImage('blob:broken'), false);
    globalThis.Image = class { decode() { return Promise.resolve(); } };
    assert.equal(await decodeImage('blob:ok'), true);
  } finally {
    if (original) globalThis.Image = original;
    else delete globalThis.Image;
  }
});

test('render scale uses three tiers so wheel ticks do not refetch pages', () => {
  const { renderScale } = pdfZoom;
  const scales = new Set();
  for (let zoom = 0.5; zoom <= 2.5; zoom += 0.01) scales.add(renderScale(zoom));
  assert.deepEqual([...scales], [1.5, 2.25, 3]);
  assert.equal(renderScale(1), 1.5);
});

test('zoom anchor keeps the same page point under the cursor', () => {
  const anchor = { page: 4, fraction: 0.25, viewportY: 300, ratioX: 0.5, viewportX: 400 };
  assert.deepEqual(pdfZoom.anchoredScroll(anchor, 2000, 1000, 1600), { top: 1950, left: 400 });
  assert.deepEqual(pdfZoom.anchoredScroll(anchor, 0, 100, 100), { top: 0, left: 0 });
});

test('page requests carry the render scale', async () => {
  const original = globalThis.fetch;
  const urls = [];
  globalThis.fetch = async (url) => {
    urls.push(String(url));
    return new Response(new Blob([new Uint8Array([1])], { type: 'image/png' }), { headers: { 'Content-Type': 'image/png' } });
  };
  try {
    await api.page('doc', 3, undefined, false, new AbortController().signal, undefined, 2.25);
    await api.page('doc', 3, undefined, false, new AbortController().signal);
  } finally {
    globalThis.fetch = original;
  }
  assert.match(urls[0], /scale=2\.25/);
  assert.match(urls[1], /scale=1\.5/);
});

test('continuous PDF exposes the zoom to CSS and marks zoomed state', () => {
  const location = { documentId: 'doc', page: 1 };
  const plain = render(ContinuousPdf, { location, count: 2, highlight: false, onVisiblePage() {} });
  assert.match(plain, /--pdf-zoom:1/);
  assert.doesNotMatch(plain, /data-zoomed/);
  const zoomed = render(ContinuousPdf, { location, count: 2, highlight: false, onVisiblePage() {}, zoom: 1.5, renderScale: 2.25, onZoom() {} });
  assert.match(zoomed, /--pdf-zoom:1\.5/);
  assert.match(zoomed, /data-zoomed="true"/);
  assert.equal((zoomed.match(/data-pdf-page=/g) ?? []).length, 2);
});
