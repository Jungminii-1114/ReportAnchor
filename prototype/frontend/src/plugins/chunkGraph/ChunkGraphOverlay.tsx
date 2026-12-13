import { useEffect, useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import { Dialog } from '../../Controls';
import { fetchChunkGraph } from './api';
import { GraphMap } from './GraphMap';
import { Inspector } from './Inspector';
import type { Selection } from './Inspector';
import { filterGraph, selectionAfterToggle } from './layout';
import { relations } from './types';
import type { ChunkGraphProps, Graph, Relation } from './types';
import './chunkGraph.css';

const allRelations = Object.keys(relations) as Relation[];

function Explorer({ graph, onJump }: { graph: Graph; onJump: ChunkGraphProps['onJumpToSource'] }) {
  const [query, setQuery] = useState('');
  const [documentId, setDocumentId] = useState('');
  const [enabled, setEnabled] = useState(allRelations);
  const [selection, setSelection] = useState<Selection>(null);
  const documents = new Map(graph.nodes.map(node => [node.doc_id, node.doc_title]));
  const visible = useMemo(() => filterGraph(graph, documentId, enabled), [graph, documentId, enabled]);
  const noInfluence = enabled.includes('influence') && visible.counts.influence === 0;
  const inspectorKey = selection && ('node' in selection ? selection.node.id :
    selection.edges.map(edge => [edge.source, edge.target, edge.type].join(':')).join(','));

  function toggle(type: Relation) {
    const next = enabled.includes(type) ? enabled.filter(item => item !== type) : [...enabled, type];
    setEnabled(next);
    setSelection(current => selectionAfterToggle(current, next));
  }

  return <>
    <div className="cg-tools">
      <label className="cg-search">
        <Search size={18} />
        <input type="search" aria-label="구간 검색" placeholder="키워드 검색" value={query}
          onChange={event => { setQuery(event.target.value); setSelection(null); }} />
      </label>
      <select aria-label="문서 필터" value={documentId}
        onChange={event => { setDocumentId(event.target.value); setSelection(null); }}>
        <option value="">모든 문서</option>
        {[...documents].map(([id, title]) => <option value={id} key={id}>{title}</option>)}
      </select>
      <div role="group" aria-label="관계 유형" className="cg-filters">
        {allRelations.map(type => <button key={type} className={'cg-' + type}
          aria-pressed={enabled.includes(type)} onClick={() => toggle(type)}>
          <svg width="24" height="12" viewBox="0 0 24 12" aria-hidden="true">
            <path d="M1 6 H23" stroke="currentColor" strokeDasharray={type === 'contrast' ? '5 3' : undefined} />
            {type === 'influence' && <path d="M16 1 L23 6 L16 11" fill="none" stroke="currentColor" />}
          </svg>
          {relations[type]} ({visible.counts[type]})
        </button>)}
      </div>
    </div>
    <div className="cg-intro">
      <p>문서 구간 사이의 관련·대조·영향 관계를 보여 줍니다. 점을 눌러 구간을 선택하면 원문을 볼 수 있어요.</p>
      {noInfluence && <p>원문에서 확인된 교차 참조가 없습니다.</p>}
    </div>
    <div className="cg-content">
      <div className="cg-stage">
        <GraphMap key={documentId} graph={visible} query={query} selection={selection} onSelect={setSelection} />
      </div>
      <Inspector key={inspectorKey} graph={visible} query={query} selection={selection}
        onSelect={setSelection} onJump={onJump} />
    </div>
  </>;
}

function GraphContent({ documentIds, sessionId, onJumpToSource, onClose }: ChunkGraphProps) {
  const [graph, setGraph] = useState<Graph>();
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const ids = documentIds.join(',');

  useEffect(() => {
    const controller = new AbortController();
    fetchChunkGraph(ids ? ids.split(',') : [], sessionId, controller.signal)
      .then(data => { if (!controller.signal.aborted) setGraph(data); })
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [ids, sessionId, attempt]);

  if (failed) return <div className="cg-message" role="alert">
    관계 지도를 불러오지 못했습니다.
    <button className="cg-jump" onClick={() => { setFailed(false); setAttempt(attempt + 1); }}>다시 시도</button>
  </div>;
  if (!graph) return <p className="cg-message" role="status">관계 지도를 불러오는 중입니다.</p>;
  if (!graph.nodes.length) return <p className="cg-message">표시할 문서가 없습니다.</p>;
  return <Explorer graph={graph} onJump={(docId, page, chunkId) => {
    onClose();
    onJumpToSource(docId, page, chunkId);
  }} />;
}

export function ChunkGraphOverlay(props: ChunkGraphProps) {
  if (!props.open) return null;
  return <Dialog title="관계 지도" wide onClose={props.onClose}>
    <div className="cg-root">
      <GraphContent key={JSON.stringify([props.documentIds, props.sessionId])} {...props} />
    </div>
  </Dialog>;
}
