import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const directory = fileURLToPath(new URL('../src/plugins/chunkGraph/', import.meta.url));
const { outputFiles } = await build({
  stdin: {
    contents: `
      export * from './index';
      export * from './api';
      export * from './layout';
      export * from './sphere';
      export * from './Inspector';
      export * from './GraphMap';
    `,
    resolveDir: directory,
  },
  bundle: true,
  write: false,
  platform: 'node',
  packages: 'external',
  format: 'cjs',
  jsx: 'automatic',
  loader: { '.css': 'empty' },
});
const compiled = { exports: {} };
new Function('module', 'require', outputFiles[0].text)(compiled, createRequire(import.meta.url));
const {
  fetchChunkGraphStatus, fetchChunkGraph, ChunkGraphOverlay, Inspector, GraphMap,
  layout, matches, filterGraph, zoomBy, zoomLevel, labelVisible, initialView, focusTarget, placeLabel,
  reverseDepth, selectionAfterToggle, visibleLabels,
  identity, dragRotation, rotate3D, project3D, faceForward, projectPath, sampleArc,
} = compiled.exports;

function chunk(id, doc, topic, x, value) {
  return {
    id, chunk_id: 'source-' + id, doc_id: doc, doc_title: '보고서 ' + doc, section: '비용',
    page: x + 1, label: '운영비', snippet: '운영비 ' + value + ' <img src=x onerror=alert(1)>',
    cluster_id: topic, x, y: 0, kind: 'text',
  };
}

const nodes = [
  chunk('a', 'one', 'cost', 0, '15억원'),
  chunk('b', 'two', 'cost', 150, '24억원'),
  chunk('c', 'one', 'cost', 300, '24억원'),
  chunk('d', 'two', 'profit', 800, '30억원'),
];
const comparison = {
  type: 'contrast', source: 'a', target: 'b', weight: 0.8, directed: false, reason: '운영비가 다릅니다.',
  contrast_details: { subject: '운영비', left: ['15억원'], right: ['24억원'] },
};
const graph = {
  nodes,
  clusters: [
    { id: 'cost', x: 0, y: 0, count: 3, label: '운영비' },
    { id: 'profit', x: 800, y: 0, count: 1, label: '수익' },
  ],
  edges: [
    comparison,
    { type: 'related', source: 'c', target: 'd', weight: 0.42, directed: false, reason: '공통 표현' },
    { type: 'influence', source: 'd', target: 'a', weight: 1, directed: true, reason: '표 3 참조' },
  ],
};

test('closed overlay and empty document selection make no requests', async t => {
  t.mock.method(globalThis, 'fetch', () => assert.fail('Unexpected fetch'));
  assert.equal(renderToStaticMarkup(createElement(ChunkGraphOverlay, { open: false })), '');
  assert.deepEqual(await fetchChunkGraph([], null), { nodes: [], edges: [], clusters: [] });
});

test('client reads status and encodes document and session filters', async t => {
  const signal = new AbortController().signal;
  const request = t.mock.method(globalThis, 'fetch', async path => Response.json(
    path.endsWith('/status') ? { enabled: true } : graph));
  assert.deepEqual(await fetchChunkGraphStatus(), { enabled: true });
  assert.equal(request.mock.calls[0].arguments[0], '/api/plugins/chunk-graph/status');
  assert.deepEqual(await fetchChunkGraph(['문서 1', 'b'], 's&1', signal), graph);
  const [url, options] = request.mock.calls[1].arguments;
  assert.equal(url, '/api/plugins/chunk-graph?doc_ids=%EB%AC%B8%EC%84%9C+1%2Cb&session_id=s%261');
  assert.equal(options.signal, signal);
});

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function assertClose(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-10, `${actual} differs from ${expected}`);
}

test('zoom levels collapse internal links and retain direction and parallel relations', () => {
  const levels = [1, 2, 4].map(zoomLevel);
  assert.deepEqual(levels, ['cluster', 'section', 'chunk']);
  const [overview, sections, chunks] = levels.map(level => layout(graph, level));
  assert.deepEqual([overview, sections, chunks].map(item => item.vertices.length), [2, 3, 4]);
  assert.equal(overview.links.length, 2);
  assert.equal(overview.links.find(link => link.edges[0].directed).from.title, '수익');
  const [first, second] = overview.links;
  assert.notDeepEqual(first.arc, second.arc.slice().reverse());
  const byId = new Map(chunks.vertices.map(vertex => [vertex.id, vertex]));
  assert.ok(distance(byId.get('a'), byId.get('b')) < distance(byId.get('a'), byId.get('d')));
  assert.equal(zoomBy(1, 2), 2);
  assert.equal(zoomBy(1, 0.2), 0.8);
  assert.equal(zoomBy(8, 2), 9);
});

test('all levels and sampled arcs are deterministic unit sphere layouts independent of API coordinates', () => {
  const relocated = { ...graph, nodes: nodes.map(node => ({ ...node, x: 4, y: 1 })) };
  const position = ({ x, y, z }) => [x, y, z];
  for (const level of ['cluster', 'section', 'chunk']) {
    const result = layout(graph, level);
    assert.deepEqual(layout(graph, level), result);
    assert.deepEqual(layout(relocated, level).vertices.map(position), result.vertices.map(position));
    for (const point of result.vertices) assertClose(Math.hypot(...position(point)), 1);
    for (const { from, to, arc } of result.links) {
      assertClose(distance(arc[0], from), 0);
      assertClose(distance(arc.at(-1), to), 0);
      assert.equal(arc.length % 2, 1);
      for (const point of arc) assert.ok(Math.hypot(...position(point)) <= 1.05);
      // Direct 3D chord stays close to the straight-line length instead of looping around the sphere rim.
      let total = 0;
      for (let i = 1; i < arc.length; i++) total += distance(arc[i - 1], arc[i]);
      assert.ok(total <= distance(from, to) * 1.15 + 1e-9);
    }
  }
});

test('contrast pairs are closer than the median pair even across clusters', () => {
  const edges = [comparison, { ...comparison, source: 'c', target: 'd' }];
  const { vertices } = layout({ ...graph, edges }, 'chunk');
  const distances = vertices.flatMap((a, index) => vertices.slice(index + 1).map(b => distance(a, b)));
  distances.sort((a, b) => a - b);
  const median = (distances[2] + distances[3]) / 2;
  const byId = new Map(vertices.map(vertex => [vertex.id, vertex]));
  for (const edge of edges) {
    const separation = distance(byId.get(edge.source), byId.get(edge.target));
    assert.ok(separation > 0 && separation < median);
  }
});

test('screen-space rotations preserve lengths and angles and can center either pole', () => {
  const north = { x: 0, y: 0, z: 1 };
  const south = { x: 0, y: 0, z: -1 };
  const [a, b] = layout(graph, 'chunk').vertices;
  const dot = (u, v) => u.x * v.x + u.y * v.y + u.z * v.z;
  let rotation = identity;
  for (let i = 0; i < 400; i++) {
    rotation = dragRotation(rotation, i % 2 ? 0 : 13, i % 2 ? -17 : 0, 200);
  }
  const left = rotate3D(a, rotation);
  const right = rotate3D(b, rotation);
  assertClose(dot(left, left), 1);
  assertClose(dot(right, right), 1);
  assertClose(dot(left, right), dot(a, b));
  assertClose(distance(rotate3D(a, faceForward(rotation, a)), north), 0);
  assertClose(distance(rotate3D(south, faceForward(identity, south)), north), 0);
  assertClose(rotate3D(south, faceForward(identity, south, 0.5)).z, 0);
  assert.ok(project3D({ x: 0.8, y: 0, z: 0.6 }, 200).x > project3D({ x: 0.8, y: 0, z: -0.6 }, 200).x);
  const path = projectPath(sampleArc(north, south, 0), rotation, 200);
  assert.match(path.front, /^M.+L/);
  assert.match(path.back, /^M.+L/);
  assert.doesNotMatch(path.front + path.back, /NaN|Infinity/);
});

test('depth slice includes the boundary and only permits front-facing exceptions', () => {
  const depth = initialView.labelSliceDepth;
  assert.equal(depth, 0.38);
  const normal = { selected: false, matched: false };
  assert.equal(labelVisible(1, depth, normal), true);
  assert.equal(labelVisible(depth, depth, normal), true);
  assert.equal(labelVisible(depth - 0.01, depth, normal), false);
  assert.equal(labelVisible(-1, depth, normal), false);
  for (const flag of ['selected', 'matched']) {
    const exception = { ...normal, [flag]: true };
    assert.equal(labelVisible(0.1, depth, exception), true);
    assert.equal(labelVisible(-0.1, depth, exception), false);
  }
});

test('moving the slider right reveals more labels and preserves the default threshold', () => {
  const normal = { selected: false, matched: false };
  const depths = Array.from({ length: 101 }, (_, index) => index / 100);
  assert.equal(reverseDepth(0.05), 0.80);
  assert.equal(reverseDepth(0.80), 0.05);
  assert.equal(reverseDepth(0.47), initialView.labelSliceDepth);
  let previous = 0;
  for (let step = 5; step <= 80; step++) {
    const threshold = reverseDepth(step / 100);
    const count = depths.filter(z => labelVisible(z, threshold, normal)).length;
    assert.ok(count >= previous);
    previous = count;
  }
});

test('only titles shown together lose shared prefixes and identical titles lead with pages', () => {
  const [first, second, third, fourth] = layout(graph, 'chunk').vertices;
  first.title = '분기 실적 보고서 매출';
  second.title = '분기 실적 보고서 비용';
  third.title = '요약';
  fourth.title = '요약';
  const titles = visibleLabels([first, second, third, fourth]);
  assert.equal(titles.get(first), '매출');
  assert.equal(titles.get(second), '비용');
  assert.equal(titles.get(third), 'p.' + third.members[0].page);
  assert.equal(titles.get(fourth), 'p.' + fourth.members[0].page);
  assert.equal(visibleLabels([first]).get(first), '분기 실적 보고…');
  assert.equal(visibleLabels([third]).get(third), '요약');
  first.title = '분기 실적 보고서 항목 11';
  second.title = '분기 실적 보고서 항목 12';
  assert.deepEqual([...visibleLabels([first, second]).values()], ['항목 11', '항목 12']);
  const samePage = { ...third, id: 'other' };
  assert.equal(new Set(visibleLabels([third, samePage]).values()).size, 2);
});

test('the SVG omits text for distant dots and counts the labels actually rendered', () => {
  const items = Array.from({ length: 6 }, (_, i) => chunk(String(i), 'one', String(i), i, '금액' + i));
  const groups = items.map(node => ({ id: node.id, label: '주제' + node.id, count: 1 }));
  const render = (selection, query) => renderToStaticMarkup(createElement(GraphMap, {
    graph: { nodes: items, clusters: groups, edges: [] }, selection, query,
  }));
  const markup = render(null, '');
  assert.equal(markup.match(/class="cg-dot"/g).length, 6);
  assert.equal(markup.match(/<text /g).length, 2);
  assert.match(markup, /보이는 이름 2 \/ 6/);
  assert.match(markup, /이름 표시 깊이/);
  assert.match(markup, /묶음/);
  assert.match(markup, /구간 1개/);
  assert.match(markup, /aria-valuetext="보이는 이름 2 \/ 6"/);
  assert.match(markup, /min="0.05" max="0.80" step="0.01" value="0.47"/);
  assert.doesNotMatch(markup, /cg-guides|radialGradient|stroke-dasharray/, 'no sphere backdrop, grid or slice ring');
  assert.equal(markup.match(/<circle /g).length, 12, 'only node hit areas and dots are drawn');
  const exceptions = render({ node: items[2] }, '금액5');
  assert.equal(exceptions.match(/<text /g).length, 3);
  assert.match(exceptions, /<text [^>]*>주제2/);
  assert.doesNotMatch(exceptions, /<text [^>]*>주제5/);
  assert.match(render(null, '금액2'), /<text [^>]*>주제2/);
});

test('crowded labels stay inside the map beside a 360px inspector and omit blocked positions', () => {
  const width = 960 - 48 - 360;
  const height = 500;
  const occupied = [];
  for (const x of [0, -width / 2, width / 2]) {
    for (const y of [0, -height / 2, height / 2]) {
      assert.ok(placeLabel({ x, y }, occupied, width, height));
    }
  }
  for (let i = 0; i < 3; i++) assert.ok(placeLabel({ x: 0, y: 0 }, occupied, width, height));
  assert.equal(placeLabel({ x: 0, y: 0 }, occupied, width, height), undefined);
  assert.equal(occupied.length, 12);
  for (const [index, point] of occupied.entries()) {
    assert.ok(Math.abs(point.x) + 64 + 8 <= width / 2);
    assert.ok(Math.abs(point.y) + 22 + 8 <= height / 2);
    for (const other of occupied.slice(index + 1)) {
      assert.ok(Math.abs(point.x - other.x) >= 136 || Math.abs(point.y - other.y) >= 52);
    }
  }
});

test('filters remove dangling links and search highlights a matching group', () => {
  assert.deepEqual(filterGraph(graph, '', ['contrast']).edges, [comparison]);
  const filtered = filterGraph(graph, 'one', ['related', 'contrast', 'influence']);
  assert.deepEqual(filtered.nodes.map(node => node.id), ['a', 'c']);
  assert.deepEqual(filtered.edges, []);
  assert.equal(matches(nodes[0], ' ONE '), true);
  const markup = renderToStaticMarkup(createElement(GraphMap, { graph, selection: null, query: '15억원' }));
  assert.match(markup, /cg-match/);
  assert.match(markup, /marker-end=/);
});

test('relation counts include disabled types but exclude connections outside the document', () => {
  const local = { ...comparison, target: 'c' };
  const scoped = filterGraph({ ...graph, edges: [...graph.edges, local] }, 'one', ['related']);
  assert.deepEqual(scoped.counts, { related: 0, contrast: 1, influence: 0 });
  assert.deepEqual(scoped.edges, []);
  assert.deepEqual(filterGraph(graph, '', []).counts, { related: 1, contrast: 1, influence: 1 });
  const render = (component, data) => renderToStaticMarkup(createElement(component, {
    graph: data, query: '', selection: null,
  }));
  assert.match(render(GraphMap, scoped), /role="status">선택한 관계에 해당하는 연결이 없습니다\./);
  assert.doesNotMatch(render(GraphMap, graph), /선택한 관계에 해당하는 연결/);
  assert.match(render(Inspector, scoped), /구간 2개 · 보이는 연결 0개/);
  assert.match(render(Inspector, graph), /구간 4개 · 보이는 연결 3개/);
});

test('relation toggles retain nodes and visible inspector edges and clear hidden edges', () => {
  const node = { node: nodes[0] };
  const edge = { edges: [comparison] };
  assert.equal(selectionAfterToggle(null, ['related']), null);
  assert.equal(selectionAfterToggle(node, []), node);
  assert.equal(selectionAfterToggle(edge, ['contrast']), edge);
  assert.equal(selectionAfterToggle(edge, ['related']), null);
  assert.deepEqual(selectionAfterToggle({ edges: graph.edges }, ['contrast']), edge);
});

test('inspector escapes chunk text and shows both highlighted excerpts and source links', () => {
  const render = selection => renderToStaticMarkup(createElement(Inspector, { graph, query: '', selection }));
  const markup = render({ edges: [comparison] });
  assert.match(markup, /cg-comparison/);
  assert.match(markup, /운영비가 다릅니다/);
  assert.match(markup, /<mark>15억원<\/mark>/);
  assert.match(markup, /<mark>24억원<\/mark>/);
  assert.match(markup, /원문 p.1 보기/);
  assert.match(markup, /원문 p.151 보기/);
  assert.doesNotMatch(markup, /<img/);
  assert.match(markup, /&lt;img/);
  const detail = render({ node: nodes[0] });
  assert.match(detail, /원문 p\.1 이동/);
  assert.match(detail, /연결된 근거 2개/);
});

test('comparison headers precede table rows and the region image opens from a named button', () => {
  const first = { ...nodes[0], kind: 'table', region_image_url: '/region?chunk_id=a',
    snippet: '단위 원\n| 항목 | 금액 |\n| --- | ---: |\n| 운영비 | 15억원 |\n출처 <script>' };
  const second = { ...nodes[1], kind: 'table', snippet: '항목    금액\n운영비  24억원' };
  const markup = renderToStaticMarkup(createElement(Inspector, {
    graph: { ...graph, nodes: [first, second] }, query: '', selection: { edges: [comparison] },
  }));
  const cards = markup.split('<article class="cg-source">').slice(1);
  assert.equal(cards.length, 2);
  for (const card of cards) assert.match(card, /^<header><button[^>]*>원문 p\.\d+ 보기.*<\/header><blockquote/);
  assert.match(cards[0], /단위 원.*<table>.*<th scope="col">금액<\/th>/);
  assert.match(cards[0], /<td>운영비<\/td><td><mark>15억원<\/mark><\/td>.*출처 &lt;script&gt;/);
  assert.match(cards[0], /<button[^>]*aria-label="보고서 one 1쪽 원문 영역 확대"[^>]*aria-haspopup="dialog"/);
  assert.match(cards[0], /원문 p\.1 이동/);
  assert.match(cards[1], /<blockquote class="cg-rows">항목    금액\n운영비  <mark>24억원<\/mark>/);
});

test('opening a cluster centers one of its own sections even after contrast pulls them apart', () => {
  const pair = {
    nodes: [chunk('x', 'one', 'cost', 0, '15억원'), chunk('y', 'two', 'profit', 800, '24억원')],
    clusters: graph.clusters,
    edges: [{ ...comparison, source: 'x', target: 'y' }],
  };
  const clusters = layout(pair, 'cluster').vertices;
  const sections = layout(pair, 'section').vertices;
  for (const cluster of clusters) {
    const target = focusTarget(cluster, sections);
    const own = sections.find(section => section.x === target.x && section.y === target.y && section.z === target.z);
    assert.ok(own, 'target is an actual section vertex');
    assert.ok(own.members.some(node => node.cluster_id === cluster.id), 'target belongs to the opened cluster');
    const centered = rotate3D(target, faceForward(identity, target));
    assert.ok(centered.z > 0.999, 'the target faces the camera after focusing');
    const point = project3D(centered, 300);
    assert.ok(Math.abs(point.x) < 1 && Math.abs(point.y) < 1, 'the target lands at the viewport center');
  }
});

test('fallback labels stay unique across different shared-prefix groups', () => {
  const vertices = layout(graph, 'chunk').vertices.slice(0, 4);
  const titles = ['분기 실적 보고서 매출', '분기 실적 보고서 비용', '연간 실적 보고서 매출', '연간 실적 보고서 비용'];
  vertices.forEach((vertex, index) => {
    vertex.title = titles[index];
    vertex.members = [{ ...vertex.members[0], page: 1 }];
  });
  const labels = [...visibleLabels(vertices).values()];
  assert.equal(new Set(labels).size, 4, labels.join(', '));
});
