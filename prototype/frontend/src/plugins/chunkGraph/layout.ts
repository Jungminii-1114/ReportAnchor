import { greatCircle, identity, sampleArc, tangentBasis, unit } from './sphere';
import type { Vector } from './sphere';
import type { Selection } from './Inspector';
import type { Chunk, Edge, Graph, Point, Relation } from './types';

export type Level = 'cluster' | 'section' | 'chunk';
export const levels = { cluster: '묶음', section: '절', chunk: '구간' };
export const initialView = { rotation: identity, zoom: 1, labelSliceDepth: 0.38 };

export function zoomLevel(zoom: number): Level {
  if (zoom >= 3.2) return 'chunk';
  if (zoom >= 1.65) return 'section';
  return 'cluster';
}

export function zoomBy(zoom: number, factor: number) {
  return Math.min(9, Math.max(0.8, zoom * factor));
}

// Reflect between the slider and the z threshold in hundredths to keep boundary labels visible.
export function reverseDepth(value: number) {
  return (5 + 80 - Math.round(value * 100)) / 100;
}

export function labelVisible(z: number, depth: number, { selected, matched }: {
  selected: boolean;
  matched: boolean;
}) {
  return z >= 0 && (z >= depth || selected || matched);
}

export function filterGraph(graph: Graph, documentId: string, enabled: Relation[]) {
  const nodes = graph.nodes.filter(node => !documentId || node.doc_id === documentId);
  const ids = new Set(nodes.map(node => node.id));
  const counts: Record<Relation, number> = { related: 0, contrast: 0, influence: 0 };
  const edges = graph.edges.filter(edge => {
    if (!ids.has(edge.source) || !ids.has(edge.target)) return false;
    counts[edge.type]++;
    return enabled.includes(edge.type);
  });
  return { nodes, edges, clusters: graph.clusters, counts };
}

export function selectionAfterToggle(selection: Selection, enabled: Relation[]): Selection {
  if (!selection || 'node' in selection) return selection;
  const edges = selection.edges.filter(edge => enabled.includes(edge.type));
  if (!edges.length) return null;
  return edges.length === selection.edges.length ? selection : { edges };
}

export function matches(node: Chunk, query: string) {
  return [node.doc_title, node.section, node.snippet].some(text => text.toLowerCase().includes(query.trim().toLowerCase()));
}

export interface Vertex extends Vector {
  id: string;
  title: string;
  detail: string;
  members: Chunk[];
}

export function shortLabel(text: string, limit: number) {
  return text.length > limit ? text.slice(0, limit - 1) + '…' : text;
}

export function visibleLabels(vertices: Vertex[]) {
  const labels = new Map<Vertex, string>();
  for (const [, group] of groupBy(vertices, vertex => vertex.title.slice(0, 5))) {
    if (group.length === 1) {
      labels.set(group[0], shortLabel(group[0].title, 9));
      continue;
    }
    let prefix = group[0].title;
    for (const vertex of group) {
      while (!vertex.title.startsWith(prefix)) prefix = prefix.slice(0, -1);
    }
    for (const vertex of group) {
      const suffix = vertex.title.slice(prefix.length).trim();
      // Keep the differing word intact, including its name for numbered topics.
      const shared = /[0-9]$/.test(prefix) || /^\d+$/.test(suffix)
        ? prefix.replace(/\d*$/, '').trimEnd() : prefix;
      const word = vertex.title.slice(shared.lastIndexOf(' ') + 1);
      const title = suffix && word.length <= 9 ? word : suffix;
      labels.set(vertex, shortLabel(title, 9));
    }
  }
  for (const [title, group] of groupBy(vertices, vertex => labels.get(vertex)!)) {
    if (title && group.length === 1) continue;
    for (const [page, matches] of groupBy(group, vertex => 'p.' + vertex.members[0].page)) {
      for (const vertex of matches) labels.set(vertex, page);
    }
  }
  // 대체 라벨끼리 다시 겹칠 수 있으므로 보이는 전체 라벨에서 한 번 더 유일하게 만든다.
  const used = new Set<string>();
  for (const vertex of vertices) {
    const base = labels.get(vertex)!;
    let label = base;
    for (let n = 2; used.has(label); n += 1) label = base + ' · ' + n;
    used.add(label);
    labels.set(vertex, label);
  }
  return labels;
}

export interface Link {
  from: Vertex;
  to: Vertex;
  edges: Edge[];
  weight: number;
  arc: Vector[];
}

const goldenAngle = Math.PI * (3 - Math.sqrt(5));

function fibonacciSphere(index: number, count: number): Vector {
  const z = count === 1 ? 1 : 1 - (2 * index + 1) / count;
  const radius = Math.sqrt(1 - z * z);
  return { x: radius * Math.cos(index * goldenAngle), y: radius * Math.sin(index * goldenAngle), z };
}

function diskOffset(index: number, count: number, radius: number): Point {
  const distance = count === 1 ? 0 : radius * Math.sqrt((index + 0.5) / count);
  return { x: distance * Math.cos(index * goldenAngle), y: distance * Math.sin(index * goldenAngle) };
}

function groupBy<T>(nodes: T[], key: (node: T) => string) {
  const groups = new Map<string, T[]>();
  for (const node of nodes) {
    const id = key(node);
    const group = groups.get(id) ?? [];
    group.push(node);
    groups.set(id, group);
  }
  return [...groups.entries()];
}

function placeVertices(graph: Graph, level: Level) {
  const topics = new Map(graph.clusters.map(topic => [topic.id, topic]));
  const clusters = groupBy(graph.nodes, node => node.cluster_id);
  const vertices: Vertex[] = [];
  clusters.forEach(([id, members], index) => {
    const center = fibonacciSphere(index, clusters.length);
    if (level === 'cluster') {
      vertices.push({ ...center, id, members, title: topics.get(id)!.label, detail: '구간 ' + members.length + '개' });
      return;
    }

    const { right, down } = tangentBasis(center);
    const onSphere = (x: number, y: number) => unit({
      x: center.x + right.x * x + down.x * y,
      y: center.y + right.y * x + down.y * y,
      z: center.z + right.z * x + down.z * y,
    });
    const spread = Math.min(0.52, 1.45 / Math.sqrt(clusters.length));
    const sections = groupBy(members, node => JSON.stringify([id, node.doc_id, node.section]));
    sections.forEach(([sectionId, chunks], sectionIndex) => {
      const offset = diskOffset(sectionIndex, sections.length, spread);
      if (level === 'section') {
        const first = chunks[0];
        vertices.push({
          ...onSphere(offset.x, offset.y), id: sectionId, members: chunks, title: first.section,
          detail: first.doc_title + ' · ' + chunks.length + '개',
        });
        return;
      }

      chunks.forEach((node, chunkIndex) => {
        const delta = diskOffset(chunkIndex, chunks.length, spread / Math.sqrt(sections.length));
        vertices.push({
          ...onSphere(offset.x + delta.x, offset.y + delta.y), id: node.id, members: [node],
          title: node.label, detail: node.doc_title + ' · p.' + node.page,
        });
      });
    });
  });
  return vertices;
}

// Shorten long comparisons symmetrically on the surface. Repeat for shared endpoints.
function positionComparisons(links: Link[]) {
  const comparisons = links.filter(link => link.edges[0].type === 'contrast');
  for (let pass = 0; pass < 6; pass++) {
    for (const { from, to } of comparisons) {
      const { angle, at } = greatCircle(from, to);
      if (angle <= 0.16) continue;
      const inset = (1 - 0.16 / angle) / 2;
      const left = at(inset);
      const right = at(1 - inset);
      Object.assign(from, left);
      Object.assign(to, right);
    }
  }
}

/**
 * 한 단계 아래로 들어갈 때 화면 가운데에 둘 지점. 비교 관계 보정으로 아래 단계의 점이 원래 중심에서
 * 밀려날 수 있으므로, 실제로 그 묶음에 속한 아래 단계 점 가운데 무게중심에 가장 가까운 점을 고른다.
 */
export function focusTarget(vertex: Vertex, children: Vertex[]): Vector {
  const ids = new Set(vertex.members.map(node => node.id));
  const own = children.filter(child => child.members.some(node => ids.has(node.id)));
  if (!own.length) return vertex;
  const sum = own.reduce((total, child) => ({ x: total.x + child.x, y: total.y + child.y, z: total.z + child.z }),
    { x: 0, y: 0, z: 0 });
  const length = Math.hypot(sum.x, sum.y, sum.z);
  const center = length > 1e-9 ? unit(sum) : vertex;
  let best = own[0];
  let bestDot = -Infinity;
  for (const child of own) {
    const dot = child.x * center.x + child.y * center.y + child.z * center.z;
    if (dot > bestDot) {
      best = child;
      bestDot = dot;
    }
  }
  return { x: best.x, y: best.y, z: best.z };
}

export function layout(graph: Graph, level: Level) {
  const vertices = placeVertices(graph, level);
  const lookup = new Map<string, Vertex>();
  for (const vertex of vertices) {
    vertex.members.forEach(node => lookup.set(node.id, vertex));
  }

  const grouped = new Map<string, Link>();
  const parallel = new Map<string, Link[]>();
  for (const edge of graph.edges) {
    const from = lookup.get(edge.source)!;
    const to = lookup.get(edge.target)!;
    if (from === to) continue;
    const pair = JSON.stringify([from.id, to.id].sort());
    const key = JSON.stringify([pair, edge.type, edge.directed && from.id]);
    let link = grouped.get(key);
    if (!link) {
      link = { from, to, edges: [], weight: 0, arc: [] };
      grouped.set(key, link);
      const siblings = parallel.get(pair) ?? [];
      siblings.push(link);
      parallel.set(pair, siblings);
    }
    link.edges.push(edge);
    link.weight = Math.max(link.weight, edge.weight);
  }

  const links = [...grouped.values()];
  if (level !== 'cluster') positionComparisons(links);
  for (const siblings of parallel.values()) {
    siblings.forEach((link, index) => {
      const direction = link.from === siblings[0].from ? 1 : -1;
      const bend = direction * 0.08 * (index - (siblings.length - 1) / 2);
      link.arc = sampleArc(link.from, link.to, bend);
    });
  }
  return { vertices, links };
}
