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
      export { AnswerBubble, RegionImageDialog, TableDetails, scrollOpenDisclosure } from './AnswerBubble';
      export { initialReaderLocation } from './App';
      export { Explorer } from './Explorer';
      export { DocumentInfo, Reader } from './Reader';
      export { ReviewPanel } from './ReviewPanel';
      export { CompactionDialog } from './WorkspaceDialogs';
      export { api } from './api';
      export { ContinuousPdf } from './ContinuousPdf';
      export * as pdfZoom from './pdfZoom';
      export { afterFailure, decodeImage } from './PdfViewer';
    `,
  },
  jsx: 'automatic',
  loader: { '.css': 'empty' },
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
  }, {
    // Server rendering cannot click the menu trigger. Render just this popup open.
    name: 'open-conversation-menu',
    setup(builder) {
      builder.onResolve({ filter: /^\.\/Controls$/ }, ({ importer, resolveDir }) => {
        if (importer.endsWith('ReviewPanel.tsx')) return { path: resolveDir, namespace: 'panel-controls' };
      });
      builder.onLoad({ filter: /.*/, namespace: 'panel-controls' }, ({ path }) => ({
        resolveDir: path,
        loader: 'jsx',
        contents: `
          export * from './Controls';
          import { Popup as ClosedPopup } from './Controls';
          export function Popup(props) {
            return props.label === '대화 메뉴' ? props.children(() => {}) : <ClosedPopup {...props} />;
          }
        `,
      }));
    },
  }],
});
const source = Buffer.from(outputFiles[0].contents).toString('base64');
const {
  AnswerBubble, RegionImageDialog, TableDetails, scrollOpenDisclosure, Explorer, DocumentInfo, Reader, initialReaderLocation,
  ReviewPanel, CompactionDialog, api, ContinuousPdf, pdfZoom, afterFailure, decodeImage,
} = await import(`data:text/javascript;base64,${source}`);

function render(component, props) {
  return renderToStaticMarkup(createElement(component, props));
}

const document = { document_id: 'doc', title: '연간 보고서', active: true, page_count: 117 };
const citation = {
  n: 1, document_id: document.document_id, title: document.title, page: 3, chunk_id: 'table:2',
  highlight_block_ids: ['row:1', 'row:2'], region_image: true, quote: '운영비 135',
};

function renderPanel(props) {
  return render(ReviewPanel, {
    turns: [], documents: [document], mode: 'qa', connectionReady: true, selectedCount: 1, ...props,
  });
}

test('both modes require a document for sending, examples and follow-up choices', () => {
  const review = {
    thread_status: 'complete',
    answer: { blocks: [], notices: [], citations: [], choices: [{ choice: 'doc', label: '운영비' }] },
  };
  for (const mode of ['qa', 'search']) {
    const html = renderPanel({ mode, selectedCount: 0 });
    assert.match(html, /선택 문서 0개/);
    assert.match(html, /질문할 문서를 왼쪽에서 선택해 주세요\./);
    assert.match(html, /<button[^>]*aria-label="전송"[^>]*disabled/);
    assert.match(html, /<button[^>]*disabled[^>]*>이 문서의 핵심 내용을 3줄로 정리해 줘/);
    const turns = [{ id: 'one', question: '비교해 줘', review }];
    assert.match(renderPanel({ mode, turns, selectedCount: 0 }), /<button[^>]*disabled[^>]*>운영비/);
    assert.doesNotMatch(renderPanel({ mode, turns }), /<button[^>]*disabled[^>]*>운영비/);
  }
});

test('composer describes the selection and gives editable examples in plain Korean', () => {
  const html = renderPanel({ selectedTitle: document.title });
  assert.match(html, /선택 문서 1개/);
  assert.match(html, /title="연간 보고서">연간 보고서/);
  assert.match(html, /주요 수치와 출처 쪽수를 알려줘/);
  assert.match(html, /지원 대상이나 조건 같은 기준을 확인해 줘/);
  assert.match(html, /다음 문장을 검증해 줘: \(확인할 문장\)/);
  assert.doesNotMatch(html, /예산|차액|\d{4}년|\d+\s*(억|만)?\s*원/);
  assert.doesNotMatch(html, /왼쪽에서 선택|\[지표\]|\[확인할 문장\]/);
  assert.match(renderPanel({ selectedCount: 3 }), /선택 문서 3개/);
});

test('new conversation appears in the header after a turn and empty conversations cannot be compacted', () => {
  const turns = [{ id: 'one', question: '요약해 줘', answerText: '답변입니다.' }];
  const compactButton = (props) => {
    const html = renderPanel({ onCompact() {}, ...props });
    return html.match(/<button\b.*?<\/button>/gs).find((button) => button.includes('이전 대화 압축'));
  };
  assert.doesNotMatch(renderPanel({}), /새 대화/);
  const header = renderPanel({ turns }).split('</header>')[0];
  assert.match(header, /class="review-actions"><button[^>]*class="text-button"[^>]*><svg.*?<\/svg>새 대화<\/button>/s);
  assert.equal(header.match(/새 대화/g)?.length, 1);
  assert.match(compactButton({}), /disabled="".*대화가 생기면 사용할 수 있어요\./s);
  assert.doesNotMatch(compactButton({ turns }), /disabled|대화가 생기면/);
  assert.match(compactButton({ turns, pending: true }), /disabled/);
  assert.match(compactButton({ turns, sessionBusy: true }), /disabled/);
});

test('answer disclosures scroll on the next frame only while open and respect reduced motion', (t) => {
  const original = globalThis.window;
  t.after(() => {
    if (original === undefined) delete globalThis.window;
    else globalThis.window = original;
  });
  const frames = [];
  let reducedMotion = false;
  globalThis.window = {
    requestAnimationFrame(callback) { frames.push(callback); },
    matchMedia(query) {
      assert.equal(query, '(prefers-reduced-motion: reduce)');
      return { matches: reducedMotion };
    },
  };
  const calls = [];
  const details = { open: false, scrollIntoView(options) { calls.push(options); } };
  scrollOpenDisclosure({ currentTarget: details });
  assert.equal(frames.length, 0);
  details.open = true;
  scrollOpenDisclosure({ currentTarget: details });
  assert.equal(calls.length, 0);
  frames.shift()();
  reducedMotion = true;
  scrollOpenDisclosure({ currentTarget: details });
  frames.shift()();
  scrollOpenDisclosure({ currentTarget: details });
  details.open = false;
  frames.shift()();
  assert.deepEqual(calls, [{ block: 'nearest', behavior: 'smooth' }, { block: 'nearest', behavior: 'auto' }]);
});

test('pending answers announce the stage separately from elapsed seconds', (t) => {
  const submittedAt = '2026-12-01T00:00:00Z';
  t.mock.method(Date, 'now', () => Date.parse(submittedAt) + 12900);
  const turn = { id: 'one', question: '확인해 줘', submittedAt, mode: 'qa' };
  for (const [stage, mode, expected] of [
    ['개별 주장과 원문을 대조하는 중', 'qa', '개별 주장과 원문을 대조하는 중…'],
    ['선택한 자료 검색 중…', 'search', '선택한 자료 검색 중…'],
    ['retrieving', 'qa', '근거 검색 중…'],
    ['   ', 'qa', '검토 중…'],
    [undefined, 'search', '검색 중…'],
  ]) {
    const html = renderPanel({ pending: true, turns: [{ ...turn, mode, stage }] });
    assert.ok(html.includes(`<span aria-live="polite">${expected}</span><small>12초</small>`));
  }
  const finished = renderPanel({ turns: [{ ...turn, answerText: '답변입니다.' }] });
  assert.doesNotMatch(finished, /pending-answer|12초/);
});

test('reader restores only an active PDF and a valid integer page in this tab', (t) => {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  t.after(() => {
    if (original) Object.defineProperty(globalThis, 'sessionStorage', original);
    else delete globalThis.sessionStorage;
  });
  const archived = { ...document, document_id: 'archived', active: false };
  const documents = [archived, document, { ...document, document_id: 'second', page_count: 7 }];
  const fallback = { documentId: 'doc', page: 1 };
  const storage = new Map();
  Object.defineProperty(globalThis, 'sessionStorage', {
    configurable: true, value: { getItem: (key) => storage.get(key) ?? null },
  });
  const key = 'reportanchor.readerLocation';
  assert.deepEqual(initialReaderLocation(documents), fallback);
  for (const page of [1, 7]) {
    const location = { documentId: 'second', page };
    storage.set(key, JSON.stringify({ ...location, chunkId: 'old' }));
    assert.deepEqual(initialReaderLocation(documents), location);
  }
  for (const page of [0, 8, 1.5, '3', null]) {
    storage.set(key, JSON.stringify({ documentId: 'second', page }));
    assert.deepEqual(initialReaderLocation(documents), fallback);
  }
  for (const documentId of ['missing', 'archived']) {
    storage.set(key, JSON.stringify({ documentId, page: 2 }));
    assert.deepEqual(initialReaderLocation(documents), fallback);
  }
  storage.set(key, '{');
  assert.deepEqual(initialReaderLocation(documents), fallback);
  assert.equal(initialReaderLocation([archived]), null);
});

test('settings, PDF tooltips and conversation details use distinct labels', () => {
  for (const collapsed of [true, false]) {
    const html = render(Explorer, { collapsed, documents: [document], selected: new Set() });
    assert.match(html, /aria-label="AI 모델 설정" title="AI 모델 설정"/);
  }
  assert.match(renderPanel({}), /aria-label="답변 표시 설정" title="답변 표시 설정"/);
  const reader = { document, location: { documentId: 'doc', page: 1 } };
  const html = render(Reader, { ...reader, pdfWide: false });
  assert.match(html, /title="대화창을 접고 PDF를 넓게 보기"/);
  assert.match(html, /title="현재 쪽을 큰 창에서 보기"/);
  assert.match(render(Reader, { ...reader, pdfWide: true }), /title="대화창을 다시 펼치기"/);
  assert.match(render(CompactionDialog, { content: { pending: '불러오는 중…' } }), /이전 대화 압축/);
  const review = {
    thread_status: 'complete', answer: { blocks: [], citations: [], notices: [] },
    evidence_audit: { candidates: [], citations: [], search_status: 'success' },
  };
  assert.match(render(AnswerBubble, { review, showEvidenceAudit: true }), /<summary>검색 근거 상세 보기<\/summary>/);
});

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
  assert.match(html, /원문 p\.3 이동/);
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
