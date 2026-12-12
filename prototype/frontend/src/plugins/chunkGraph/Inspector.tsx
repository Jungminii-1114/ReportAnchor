import { useState } from 'react';
import { ArrowUpRight, ChevronLeft } from 'lucide-react';
import { relations } from './types';
import type { Chunk, ChunkGraphProps, Edge, Graph } from './types';
import { matches } from './layout';

export type Selection = { node: Chunk } | { edges: Edge[] } | null;

interface InspectorProps {
  graph: Graph;
  query: string;
  selection: Selection;
  onSelect: (selection: Selection) => void;
  onJump: ChunkGraphProps['onJumpToSource'];
}

function excerpt(text: string, values: string[]) {
  if (!values.length) return text;
  const parts = [];
  const longestFirst = [...values].sort((a, b) => b.length - a.length);
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const value = longestFirst.find(item => item && text.startsWith(item, i)
      && !(i > 0 && /[\d,.]/.test(text[i - 1]) && /^\d/.test(item))
      && !(/\d$/.test(item) && /\d/.test(text[i + item.length] ?? '')));
    if (!value) continue;
    parts.push(text.slice(start, i), <mark key={i}>{value}</mark>);
    start = i + value.length;
    i = start - 1;
  }
  parts.push(text.slice(start));
  return parts;
}

function Source({ node, values = [], compare = false, onJump }: {
  node: Chunk;
  values?: string[];
  compare?: boolean;
  onJump: InspectorProps['onJump'];
}) {
  const [failed, setFailed] = useState(false);
  return <article className="cg-source">
    <h3>{node.doc_title}</h3>
    <p className="cg-meta">{node.section} · p.{node.page}</p>
    <blockquote>{excerpt(node.snippet, values)}</blockquote>
    {node.region_image_url && (failed
      ? <p className="cg-meta">영역 이미지를 불러오지 못했습니다.</p>
      : <img src={node.region_image_url} alt={node.doc_title + ' ' + node.page + '쪽 원문 영역'}
        onError={() => setFailed(true)} />)}
    <button className="cg-jump" onClick={() => onJump(node.doc_id, node.page, node.chunk_id)}>
      원문 p.{node.page}{compare ? ' 보기' : '으로 이동'} <ArrowUpRight size={16} />
    </button>
  </article>;
}

export function Inspector({ graph, query, selection, onSelect, onJump }: InspectorProps) {
  const byId = new Map(graph.nodes.map(node => [node.id, node]));
  const node = selection && 'node' in selection ? selection.node : null;
  const edges = selection && 'edges' in selection ? selection.edges :
    graph.edges.filter(edge => edge.source === node?.id || edge.target === node?.id);
  const edge = !node && edges.length === 1 ? edges[0] : null;
  const results = graph.nodes.filter(item => matches(item, query));
  const previous = edge && byId.get(edge.source);
  const next = edge && byId.get(edge.target);

  return <aside aria-label="원문과 연결 근거" className="cg-inspector">
    {selection && <button className="cg-back" onClick={() => onSelect(null)}>
      <ChevronLeft size={18} /> {query ? '검색 결과' : '청크 목록'}
    </button>}
    {node && <Source key={node.id} node={node} onJump={onJump} />}
    {edge && previous && next && <>
      <h3 className={'cg-' + edge.type}>{relations[edge.type]}</h3>
      <p>{edge.reason}</p>
      <div className={edge.type === 'contrast' ? 'cg-comparison' : 'cg-sources'}>
        <Source key={previous.id} node={previous} values={edge.contrast_details?.left}
          compare={edge.type === 'contrast'} onJump={onJump} />
        <Source key={next.id} node={next} values={edge.contrast_details?.right}
          compare={edge.type === 'contrast'} onJump={onJump} />
      </div>
    </>}
    {selection && !edge && <>
      <h3>연결된 근거 {edges.length}개</h3>
      {edges.map((item, index) => {
        const from = byId.get(item.source)!;
        const to = byId.get(item.target)!;
        const other = node === from ? to : from;
        return <button key={index} className="cg-entry" onClick={() => onSelect({ edges: [item] })}>
          <strong className={'cg-' + item.type}>{relations[item.type]}</strong>
          {node ? other.label : from.label + (item.directed ? ' → ' : ' · ') + to.label}
          <span className="cg-meta">{other.doc_title} · p.{other.page}</span>
        </button>;
      })}
    </>}
    {!selection && <>
      <h3 aria-live="polite">{query ? '검색 결과' : '청크'} {results.length}개</h3>
      {results.map(item => <button className="cg-entry" key={item.id} onClick={() => onSelect({ node: item })}>
        <span>{item.label}</span>
        <span className="cg-meta">{item.doc_title} · {item.section} · p.{item.page}</span>
      </button>)}
    </>}
  </aside>;
}
