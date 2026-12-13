import { useRef, useState } from 'react';
import { ArrowUpRight, ChevronLeft, X } from 'lucide-react';
import { IconButton } from '../../Controls';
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

function cells(line: string) {
  return line.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(cell => cell.trim().replaceAll('\\|', '|'));
}

function Excerpt({ node, values }: { node: Chunk; values: string[] }) {
  const lines = node.snippet.split(/\r?\n/);
  const divider = lines.findIndex((line, index) => index > 0 && line.includes('|')
    && lines[index - 1].includes('|') && cells(line).every(cell => /^:?-+:?$/.test(cell)));
  if (divider < 0) {
    const rows = node.kind.includes('table') || /[|\t]|(?:\d[.,\d]* +){2}\d/.test(node.snippet);
    return <blockquote className={rows ? 'cg-rows' : undefined}>{excerpt(node.snippet, values)}</blockquote>;
  }

  const header = cells(lines[divider - 1]);
  let end = divider + 1;
  while (end < lines.length && lines[end].includes('|')) end++;
  return <blockquote>
    {excerpt(lines.slice(0, divider - 1).join('\n'), values)}
    <div className="cg-rows">
      <table>
        <thead><tr>{header.map((cell, i) => <th key={i} scope="col">{excerpt(cell, values)}</th>)}</tr></thead>
        <tbody>{lines.slice(divider + 1, end).map((line, row) => <tr key={row}>
          {cells(line).map((cell, i) => <td key={i}>{excerpt(cell, values)}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
    {excerpt(lines.slice(end).join('\n'), values)}
  </blockquote>;
}

function RegionImage({ node, url, onJump }: { node: Chunk; url: string; onJump: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, setOpen] = useState(false);
  const [failed, setFailed] = useState(false);
  const [usePreview, setUsePreview] = useState(false);
  const description = node.doc_title + ' ' + node.page + '쪽 원문 영역';
  if (failed) return <p className="cg-meta">영역 이미지를 불러오지 못했습니다.</p>;
  return <>
    <button type="button" className="cg-preview" aria-label={description + ' 확대'}
      aria-haspopup="dialog" onClick={() => {
        setOpen(true);
        dialog.current?.showModal();
      }}>
      <img src={url} alt={description} onError={() => setFailed(true)} />
    </button>
    {/* React propagates cancel to the map dialog unless the inner dialog stops it. */}
    <dialog ref={dialog} className="dialog-wide" aria-label={description}
      onCancel={event => event.stopPropagation()} onClose={() => setOpen(false)}
      onClick={event => { if (event.target === event.currentTarget) event.currentTarget.close(); }}>
      <div className="dialog-panel">
        <header className="dialog-header">
          <h2>{node.doc_title} · p.{node.page}</h2>
          <IconButton label="닫기" onClick={() => dialog.current?.close()}><X size={19} /></IconButton>
        </header>
        <div className="region-zoom">
          {open && <img src={usePreview ? url : url + '&scale=4'} alt={description} onError={() => setUsePreview(true)} />}
        </div>
        <div className="dialog-actions region-zoom-actions">
          <button type="button" className="primary-button" onClick={onJump}>원문 p.{node.page} 이동</button>
        </div>
      </div>
    </dialog>
  </>;
}

function Source({ node, values = [], compare = false, onJump }: {
  node: Chunk;
  values?: string[];
  compare?: boolean;
  onJump: InspectorProps['onJump'];
}) {
  const jump = () => onJump(node.doc_id, node.page, node.chunk_id);
  const button = <button type="button" className="cg-jump" onClick={jump}>
    원문 p.{node.page}{compare ? ' 보기' : ' 이동'} <ArrowUpRight size={16} />
  </button>;
  return <article className="cg-source">
    <header>
      {compare && button}
      <h3>{node.doc_title}</h3>
      <p className="cg-meta">{node.section} · p.{node.page}</p>
    </header>
    <Excerpt node={node} values={values} />
    {node.region_image_url && <RegionImage node={node} url={node.region_image_url} onJump={jump} />}
    {!compare && button}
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
      <ChevronLeft size={18} /> {query ? '검색 결과' : '구간 목록'}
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
      <h3 aria-live="polite">{query ? '검색 결과' : '구간'} {results.length}개 · 보이는 연결 {graph.edges.length}개</h3>
      {results.map(item => <button className="cg-entry" key={item.id} onClick={() => onSelect({ node: item })}>
        <span>{item.label}</span>
        <span className="cg-meta">{item.doc_title} · {item.section} · p.{item.page}</span>
      </button>)}
    </>}
  </aside>;
}
