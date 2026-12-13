import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const { outputFiles } = await build({
  stdin: {
    resolveDir: fileURLToPath(new URL('../src/', import.meta.url)),
    contents: `
      export { api } from './api';
      export { renderScale } from './pdfZoom';
      export * from './pdfTextLayer';
      export { PdfPageFrame } from './PdfViewer';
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
const { api, renderScale, clampTextLine, textLineStyle, layoutTextLines, textScaleX, PdfPageFrame } =
  await import(`data:text/javascript;base64,${source}`);

const line = { text: '첫 번째 줄', x: 0.25, y: 0.5, w: 0.5, h: 0.025, angle: 0 };
const layer = { document_id: 'doc', page: 1, width: 500, height: 1000, lines: [line] };

test('settled zoom and display density select three bounded render scales', () => {
  const zooms = [0.5, 0.8, 1, 1.25, 1.5, 2, 2.5];
  for (const [dpr, expected] of [
    [1,    [2, 2, 2, 3, 3, 3, 4]],
    [1.25, [2, 2, 3, 3, 3, 4, 4]],
    [1.5,  [2, 3, 3, 3, 4, 4, 4]],
    [2,    [2, 3, 3, 4, 4, 4, 4]],
    [3,    [3, 3, 4, 4, 4, 4, 4]],
  ]) {
    assert.deepEqual(zooms.map(zoom => renderScale(zoom, dpr)), expected);
  }
  for (const invalid of [NaN, Infinity, -Infinity, 0, -1]) {
    assert.equal(renderScale(invalid), 2);
    assert.equal(renderScale(1, invalid), 2);
  }
});

test('clip both edges of a line and discard empty or invalid boxes', () => {
  assert.deepEqual(clampTextLine({ ...line, x: -0.25, y: 0.75, h: 0.5 }),
    { ...line, x: 0, y: 0.75, w: 0.25, h: 0.25 });
  for (const change of [{ x: 1 }, { y: -1 }, { w: 0 }, { h: NaN }, { text: '  ' }]) {
    assert.equal(clampTextLine({ ...line, ...change }), null);
  }
});

test('line height tracks page aspect and a vertical label rotates around its visual center', () => {
  assert.deepEqual(textLineStyle(line, layer), {
    left: '25%', top: '50%', width: '50%', height: '2.5%', fontSize: '5cqw', transform: undefined,
  });
  const rotated = textLineStyle({ ...line, w: 0.125, h: 0.25, angle: -90 }, layer);
  assert.deepEqual(rotated, {
    left: '6.25%', top: '59.375%', width: '50%', height: '6.25%', fontSize: '12.5cqw', transform: 'rotate(-90deg)',
  });
});

test('oblique lines fit their visual bounding box after rotation', () => {
  for (const angle of [30, 45, 135]) {
    const cos = Math.abs(Math.cos(angle * Math.PI / 180));
    const sin = Math.sin(angle * Math.PI / 180);
    const w = 0.4 * cos + 0.05 * sin;
    const h = (0.4 * sin + 0.05 * cos) / 2;
    const style = textLineStyle({ ...line, w, h, angle }, layer);
    assert.equal(style.transform, `rotate(${angle}deg)`);
    const width = parseFloat(style.width) / 100;
    const height = parseFloat(style.fontSize) / 100;
    assert.ok(Math.abs(width * cos + height * sin - w) < 0.0001);
    assert.ok(Math.abs(width * sin + height * cos - h * 2) < 0.0001);
  }
});

test('horizontal text fit uses natural width and clamps extreme or missing measurements', () => {
  assert.equal(textScaleX(80, 100), 1.25);
  assert.equal(textScaleX(500, 100), 0.5);
  assert.equal(textScaleX(10, 100), 2);
  assert.equal(textScaleX(0, 100), 1);
  assert.equal(textScaleX(50, NaN), 1);
});

test('the viewer frame keeps the PNG and separates selectable lines without extra blank lines', () => {
  const data = { ...layer, lines: [line, { ...line, text: '' }, { ...line, text: '두  번째 줄' }] };
  assert.equal(layoutTextLines(data).map(item => item.text).join(''), '첫 번째 줄\n두  번째 줄');
  function render(layer) {
    return renderToStaticMarkup(createElement(PdfPageFrame, { page: 1, url: 'blob:page', layer }));
  }
  const html = render(data);
  assert.match(html, /class="pdf-page-frame"/);
  assert.match(html, /class="pdf-text-layer" aria-hidden="true"/);
  assert.deepEqual([...html.matchAll(/<span class="pdf-text-line">([^<]*)<\/span>/g)].map(match => match[1]),
    ['첫 번째 줄\n', '두  번째 줄']);
  const image = /<img class="pdf-page" src="blob:page" alt="1쪽 PDF 지면" draggable="false"/;
  assert.match(html, image);
  for (const output of [render(undefined), render({ ...layer, lines: [] })]) {
    assert.match(output, image);
    assert.doesNotMatch(output, /pdf-text-layer/);
  }
});

test('both readers use display density and PageZoomDialog leaves dragging to the pan handler', async () => {
  const reader = await readFile(new URL('../src/Reader.tsx', import.meta.url), 'utf8');
  assert.match(reader, /<PdfViewer [^>]*scale=\{renderScale\(settled, dpr\)\} selectable=\{false\}/);
  assert.match(reader, /renderScale=\{renderScale\(settledZoom, dpr\)\}/);
});

test('concurrent requests share a fetch and subsequent calls use the validated result', async t => {
  const id = 'report/a';
  const fetch = t.mock.method(globalThis, 'fetch', async () => Response.json({
    ...layer, document_id: id, lines: [line, null, ...[
      { x: -0.1 }, { h: 2 }, { y: NaN }, { w: 0 }, { text: ' ' }, { angle: 0.5 }, { angle: 999 },
    ].map(change => ({ ...line, ...change }))],
  }));
  const [first, second] = await Promise.all([api.pageTextLayer(id, 1), api.pageTextLayer(id, 1)]);
  assert.equal(fetch.mock.calls[0].arguments[0], '/api/documents/report%2Fa/pages/1/text-layer');
  assert.deepEqual(first.lines, [line]);
  assert.equal(first, second);
  assert.equal(await api.pageTextLayer(id, 1), first);
  assert.equal(fetch.mock.callCount(), 1);
});

test('HTTP failures and mismatched or malformed layers do not poison the cache', async t => {
  const responses = [
    new Response(null, { status: 404 }), Response.json({ ...layer, page: 2 }),
    Response.json({ ...layer, width: 0 }), Response.json({ ...layer, lines: null }), Response.json(layer),
  ];
  t.mock.method(globalThis, 'fetch', async () => responses.shift());
  for (let i = 0; i < 4; i++) await assert.rejects(api.pageTextLayer('doc', 1));
  assert.deepEqual(await api.pageTextLayer('doc', 1), layer);
});

test('one reader aborting does not cancel another reader or invalidate its cached result', async t => {
  const result = Promise.withResolvers();
  const fetch = t.mock.method(globalThis, 'fetch', () => result.promise);
  const controller = new AbortController();
  const first = api.pageTextLayer('doc', 2, controller.signal);
  const second = api.pageTextLayer('doc', 2, new AbortController().signal);
  controller.abort();
  await assert.rejects(first, { name: 'AbortError' });
  assert.equal(fetch.mock.calls[0].arguments[1].signal.aborted, false);
  result.resolve(Response.json({ ...layer, page: 2 }));
  assert.equal(await second, await api.pageTextLayer('doc', 2));
  await assert.rejects(api.pageTextLayer('doc', 2, controller.signal), { name: 'AbortError' });
  assert.equal(fetch.mock.callCount(), 1);
});

test('aborting the last reader cancels transport and allows a fresh request', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', async () => Response.json({ ...layer, page: 3 }));
  fetch.mock.mockImplementationOnce((url, { signal }) => new Promise((resolve, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason));
  }));
  const controller = new AbortController();
  const pending = api.pageTextLayer('doc', 3, controller.signal);
  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal(fetch.mock.calls[0].arguments[1].signal.aborted, true);
  assert.equal((await api.pageTextLayer('doc', 3)).page, 3);
  assert.equal(fetch.mock.callCount(), 2);
});

test('the 64-page cache refreshes recently used entries and evicts old ones', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', async url => Response.json({
    ...layer, document_id: 'book', page: Number(url.split('/').at(-2)), lines: [],
  }));
  for (let page = 1; page <= 64; page++) await api.pageTextLayer('book', page);
  await api.pageTextLayer('book', 1);
  await api.pageTextLayer('book', 65);
  await api.pageTextLayer('book', 1);
  assert.equal(fetch.mock.callCount(), 65);
  await api.pageTextLayer('book', 2);
  assert.equal(fetch.mock.callCount(), 66);
});
