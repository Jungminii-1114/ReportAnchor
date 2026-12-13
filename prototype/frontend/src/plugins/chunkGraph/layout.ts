import { greatCircle, identity, sampleArc, tangentBasis, unit } from './sphere';
import type { Vector } from './sphere';
import type { Chunk, Edge, Graph, Point, Relation } from './types';

export type Level = 'cluster' | 'section' | 'chunk';
export const levels = { cluster: '덩어리', section: '섹션', chunk: '청크' };
export const initialView = { rotation: identity, zoom: 1, labelSliceDepth: 0.38 };

export function zoomLevel(zoom: number): Level {
  if (zoom >= 3.2) return 'chunk';
  if (zoom >= 1.65) return 'section';
  return 'cluster';
}

export function zoomBy(zoom: number, factor: number) {
  return Math.min(9, Math.max(0.8, zoom * factor));
}

export function labelVisible(z: number, depth: number, { selected, matched }: {
  selected: boolean;
  matched: boolean;
}) {
  return z >= 0 && (z >= depth || selected || matched);
}

export function filterGraph(graph: Graph, documentId: string, enabled: Relation[]): Graph {
  const nodes = graph.nodes.filter(node => !documentId || node.doc_id === documentId);
  const ids = new Set(nodes.map(node => node.id));
  const edges = graph.edges.filter(edge =>
    enabled.includes(edge.type) && ids.has(edge.source) && ids.has(edge.target));
  return { nodes, edges, clusters: graph.clusters };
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

function groupNodes(nodes: Chunk[], key: (node: Chunk) => string) {
  const groups = new Map<string, Chunk[]>();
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
  const clusters = groupNodes(graph.nodes, node => node.cluster_id);
  const vertices: Vertex[] = [];
  clusters.forEach(([id, members], index) => {
    const center = fibonacciSphere(index, clusters.length);
    if (level === 'cluster') {
      vertices.push({ ...center, id, members, title: topics.get(id)!.label, detail: '청크 ' + members.length + '개' });
      return;
    }

    const { right, down } = tangentBasis(center);
    const onSphere = (x: number, y: number) => unit({
      x: center.x + right.x * x + down.x * y,
      y: center.y + right.y * x + down.y * y,
      z: center.z + right.z * x + down.z * y,
    });
    const spread = Math.min(0.52, 1.45 / Math.sqrt(clusters.length));
    const sections = groupNodes(members, node => JSON.stringify([id, node.doc_id, node.section]));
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
