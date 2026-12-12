import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const { outputFiles } = await build({
  stdin: {
    resolveDir: fileURLToPath(new URL('../src/', import.meta.url)),
    contents: `
      export { AnswerBubble } from './AnswerBubble';
      export * as summary from './answerSummary';
      export { reviewText } from './conversationExport';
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
const { AnswerBubble, summary, reviewText } = await import(`data:text/javascript;base64,${source}`);

const citation = {
  n: 1, document_id: 'h5', document_version: 'v1', title: 'H5 보고서', chunk_id: 'h5:b1:0:20', page: 2,
  quote: '사업 목적은 지역 일자리 확대이다.', highlight_block_ids: ['b1'], block_only: true,
};
const document = { document_id: 'h5', title: 'H5 보고서', active: true, page_count: 3 };

function render(review) {
  return renderToStaticMarkup(createElement(AnswerBubble, { review, documents: [document], onJump() {}, showEvidenceAudit: false }));
}

function summaryBlock(extra) {
  return {
    type: 'document_summary', title: 'H5 보고서', page_count: 3, examined_count: 3, unavailable_pages: [],
    pending_pages: [], sections: [{ heading: '1. 사업 개요', passages: [{ text: '사업 목적은 지역 일자리 확대이다.', cite: [1] }] }],
    ...extra,
  };
}

test('scope notice is a calm single line above the answer', () => {
  const html = render({
    thread_status: 'complete', route: 'T-05', scope_notice: '질문에 적힌 H5 문서만 대상으로 했습니다.',
    answer: { blocks: [summaryBlock({})], citations: [citation], notices: [] },
  });
  assert.match(html, /<p class="scope-notice" role="note">질문에 적힌 H5 문서만 대상으로 했습니다\.<\/p>/);
  assert.ok(html.indexOf('scope-notice') < html.indexOf('answer-bubble'));
});

test('general chat hides the scope notice', () => {
  const html = render({ thread_status: 'complete', route: 'general_chat', scope_notice: '질문에 적힌 H5 문서만 대상으로 했습니다.',
    answer: { blocks: [{ type: 'paragraph', segments: [{ text: '안녕하세요.', cite: [] }] }], citations: [], notices: [] } });
  assert.doesNotMatch(html, /scope-notice/);
});

test('verified summary sentences lead and source excerpts are folded', () => {
  const block = summaryBlock({ mode: 'mixed', form: 'sentences', sentences: [{ text: '이 문서는 지역 일자리 사업 계획서입니다.', cite: [1] }] });
  const html = render({ thread_status: 'complete', route: 'T-05', answer: { blocks: [block], citations: [citation], notices: [] } });
  assert.match(html, /이 문서는 지역 일자리 사업 계획서입니다\./);
  assert.match(html, /<details class="answer-disclosure summary-excerpts"><summary>원문 발췌 1건 보기<\/summary>/);
  assert.equal(summary.summaryBody(block).kind, 'sentences');
  assert.equal(summary.foldedExcerpts(block).length, 1);
});

test('extractive summary keeps excerpts as the body without a fold', () => {
  const block = summaryBlock({ mode: 'extractive', sentences: [] });
  const html = render({ thread_status: 'complete', route: 'T-05', answer: { blocks: [block], citations: [citation], notices: [] } });
  assert.match(html, /<h4>1\. 사업 개요<\/h4>/);
  assert.doesNotMatch(html, /summary-excerpts/);
  assert.deepEqual(summary.foldedExcerpts(block), []);
});

test('table and bullet forms render the same verified sentences', () => {
  const sentences = [{ text: '첫 문장입니다.', cite: [1] }, { text: '둘째 문장입니다.', cite: [] }];
  const table = render({ thread_status: 'complete', route: 'T-05',
    answer: { blocks: [summaryBlock({ form: 'table', sentences })], citations: [citation], notices: [] } });
  assert.match(table, /<table class="summary-table">/);
  assert.match(table, /<td>2<\/td><td>둘째 문장입니다\.<\/td>/);
  const bullets = render({ thread_status: 'complete', route: 'T-05',
    answer: { blocks: [summaryBlock({ form: 'bullets', sentences })], citations: [citation], notices: [] } });
  assert.match(bullets, /<li class="answer-text">첫 문장입니다\./);
});

test('by-page view shows one row per page with a reason for pages without text', () => {
  const block = summaryBlock({ view: 'by_page', unavailable_pages: [3], pages: [
    { page: 1, status: 'native', segments: [{ text: '표지와 사업명', cite: [] }] },
    { page: 2, status: 'native', segments: [{ text: '사업 목적은 지역 일자리 확대이다.', cite: [1] }] },
    { page: 3, status: 'no_extracted_text', segments: [] },
  ] });
  const html = render({ thread_status: 'partial', route: 'T-05', answer: { blocks: [block], citations: [citation], notices: [] } });
  assert.equal(html.match(/<tr><td>p\.\d<\/td>/g)?.length, 3);
  assert.match(html, /<td>p\.3<\/td><td><span class="evidence-notice">텍스트를 읽지 못한 쪽<\/span>/);
});

const singleOccurrenceNote = '교차 근거 없음 · 원문에 적힌 문장이지만 다른 곳에서 함께 확인되지는 않았습니다.';

test('a claim found only in the original text keeps its citation and explains the missing corroboration once', () => {
  const item = {
    statement: citation.quote, verdict: 'insufficient', note: 'single_occurrence_uncorroborated',
    detail: '원문 존재 확인, 교차 근거 없음', cite: [1],
  };
  const html = render({ thread_status: 'insufficient', route: 'T-04',
    answer: { blocks: [{ type: 'claim_verdicts', items: [item] }], citations: [citation], notices: [] } });
  assert.match(html, /class="checklist-verdict" data-single-occurrence="true">원문 기재 확인<\/span>/);
  assert.match(html, /aria-label="근거 1, p\.2"/);
  assert.equal(html.split(singleOccurrenceNote).length, 2);
  assert.doesNotMatch(html, /원문 존재 확인|근거 부족/);

  const unconfirmed = { ...item, note: null, cite: [], detail: '확인할 수 없습니다.' };
  const mixed = render({ thread_status: 'insufficient', route: 'T-04',
    answer: { blocks: [{ type: 'claim_verdicts', items: [item, unconfirmed] }], citations: [citation], notices: [] } });
  assert.match(mixed, /role="status">근거 부족<\/span>/);
});

test('ordinary insufficient verdicts and other notes retain their labels', () => {
  const items = [
    { statement: '첫 문장', verdict: 'insufficient', detail: '확인할 수 없습니다.', cite: [] },
    { statement: '둘째 문장', verdict: 'supported', note: 'same_document_consistency', detail: '', cite: [1] },
    { statement: '셋째 문장', verdict: 'error', note: 'single_occurrence_uncorroborated', detail: '', cite: [] },
  ];
  const html = render({ thread_status: 'partial', route: 'T-04',
    answer: { blocks: [{ type: 'claim_verdicts', items }], citations: [citation], notices: [] } });
  assert.match(html, /checklist-verdict">근거 부족<\/span>/);
  assert.match(html, /같은 문서 안의 다른 구간과 대조했습니다\./);
  assert.match(html, /checklist-verdict">검증 오류<\/span>/);
  assert.doesNotMatch(html, /원문 기재 확인|data-single-occurrence/);
});

test('claim verdict shows atom count, atom verdicts and the single-occurrence note', () => {
  const item = {
    statement: '2025년 매출은 12억 원이고 직원은 30명이다.', verdict: 'insufficient', detail: '근거만으로 주장을 확인할 수 없습니다.', cite: [1],
    confirmed_label: '2개 중 1개 확인',
    atoms: [
      { text: '2025년 매출은 12억 원이다.', verdict: 'supported', detail: '', cite: [1] },
      { text: '직원은 30명이다.', verdict: 'insufficient', detail: '', cite: [1], note: 'single_occurrence_uncorroborated' },
    ],
  };
  const html = render({ thread_status: 'partial', route: 'T-04',
    answer: { blocks: [{ type: 'claim_verdicts', items: [item] }], citations: [citation], notices: [] } });
  assert.match(html, /<span class="claim-count"> · 2개 중 1개 확인<\/span>/);
  assert.equal(html.match(/class="claim-atom-verdict/g)?.length, 2);
  assert.match(html, /class="checklist-verdict">근거 부족<\/span>/);
  assert.match(html, /class="claim-atom-verdict verdict-insufficient" data-single-occurrence="true">원문 기재 확인<\/span>/);
  assert.match(html, /직원은 30명이다\.<sup class="inline-citation">/);
  assert.ok(html.includes(singleOccurrenceNote));
  assert.equal(summary.visibleAtoms({ ...item, atoms: item.atoms.slice(0, 1) }).length, 0);
});

test('export text keeps verified summary sentences and by-page rows', async () => {

  const review = {
    summary_text: '요약',
    answer: { citations: [], notices: [], choices: [], blocks: [
      { type: 'document_summary', title: 'H5_성과보고.pdf', page_count: 2, examined_count: 2, unavailable_pages: [],
        pending_pages: [], sections: [], notice: null, view: 'overview',
        sentences: [{ text: '참여 기업 목표는 40개다.', cite: [1] }], pages: [] },
      { type: 'document_summary', title: 'H5_성과보고.pdf', page_count: 2, examined_count: 2, unavailable_pages: [],
        pending_pages: [], sections: [], notice: null, view: 'by_page', sentences: [],
        pages: [{ page: 1, status: 'native', segments: [{ text: '성과 목표', cite: [1] }] },
          { page: 2, status: 'no_extracted_text', segments: [] }] },
    ] },
  };
  const text = reviewText(review);
  assert.match(text, /참여 기업 목표는 40개다\./);
  assert.match(text, /1쪽: 성과 목표/);
  assert.match(text, /2쪽: 확인한 원문 없음/);
});

test('saved answer text uses the same single-occurrence label as the screen', () => {
  const review = {
    answer: { citations: [citation], notices: [], blocks: [{ type: 'claim_verdicts', items: [
      { statement: '직원은 30명이다.', verdict: 'insufficient', detail: '원문 기재 확인 (교차 근거 없음)', cite: [1],
        note: 'single_occurrence_uncorroborated', atoms: [] },
      { statement: '매출은 9억원이다.', verdict: 'insufficient', detail: '', cite: [], note: null, atoms: [] },
    ] }] },
  };
  const text = reviewText(review);
  assert.match(text, /직원은 30명이다\. \(원문 기재 확인\)/);
  assert.match(text, /매출은 9억원이다\. \(근거 부족\)/);
  assert.doesNotMatch(text, /insufficient/);
});
