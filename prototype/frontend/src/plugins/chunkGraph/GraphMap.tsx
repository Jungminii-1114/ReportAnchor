import { useEffect, useEffectEvent, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { KeyboardEvent } from 'react';
import { Minus, Plus, RotateCcw } from 'lucide-react';
import { IconButton } from '../../Controls';
import {
  focusTarget, initialView, labelVisible, layout, levels, matches, reverseDepth, shortLabel, visibleLabels, zoomBy, zoomLevel,
} from './layout';
import type { Vertex } from './layout';
import { dragRotation, faceForward, project3D, projectPath, rotate3D } from './sphere';
import type { Vector } from './sphere';
import type { Selection } from './Inspector';
import { relations } from './types';
import type { Graph, Point } from './types';

interface MapProps {
  graph: Graph;
  query: string;
  selection: Selection;
  onSelect: (selection: Selection) => void;
}

function activate(event: KeyboardEvent, action: () => void) {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    action();
  }
}

const labelWidth = 128;
const labelHeight = 44;
const gap = 8;

// Reserve space in screen coordinates, including the selected label's thicker outline.
export function placeLabel(point: Point, occupied: Point[], width: number, height: number) {
  const maxX = (width - labelWidth) / 2 - gap;
  const maxY = (height - labelHeight) / 2 - gap;
  if (maxX < 0 || maxY < 0) return;
  const x = Math.max(-maxX, Math.min(maxX, point.x));
  const near = labelHeight / 2 + 12;
  const far = near + labelHeight + gap;
  for (const offset of [-near, near, -far, far]) {
    const y = Math.max(-maxY, Math.min(maxY, point.y + offset));
    if (Math.abs(y - point.y) < labelHeight / 2 + 10) continue;
    if (occupied.some(other => Math.abs(other.x - x) < labelWidth + gap
      && Math.abs(other.y - y) < labelHeight + gap)) continue;
    occupied.push({ x, y });
    return { x: x - point.x, y: y - point.y };
  }
}

export function GraphMap({ graph, query, selection, onSelect }: MapProps) {
  const arrow = useId();
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<(Point & { pointerId: number }) | null>(null);
  const moved = useRef(false);
  const animation = useRef(0);
  const [size, setSize] = useState({ width: 800, height: 600 });
  const [view, setView] = useState(initialView);
  const { zoom, rotation, labelSliceDepth } = view;
  const level = zoomLevel(zoom);
  const maps = useMemo(() => ({
    cluster: layout(graph, 'cluster'),
    section: layout(graph, 'section'),
    chunk: layout(graph, 'chunk'),
  }), [graph]);
  const { links, vertices } = maps[level];
  const radius = Math.max(1, Math.min(size.width, size.height) * 0.45 * zoom);
  const paths = useMemo(() => links.map(link => projectPath(link.arc, rotation, radius)), [links, rotation, radius]);
  const hits = useMemo(() => new Set(query.trim() ? graph.nodes.filter(node => matches(node, query)) : []),
    [graph, query]);

  useLayoutEffect(() => {
    const element = svg.current!;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (width && height) setSize({ width, height });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  function focusOn(point: Vector, targetZoom = zoom) {
    cancelAnimationFrame(animation.current);
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setView(current => ({ ...current, rotation: faceForward(rotation, point), zoom: targetZoom }));
      return;
    }
    const start = performance.now();
    function frame(now: number) {
      const fraction = Math.min(1, Math.max(0, (now - start) / 420));
      const progress = fraction * fraction * (3 - 2 * fraction);
      const next = faceForward(rotation, point, progress);
      setView(current => ({ ...current, rotation: next, zoom: zoom + (targetZoom - zoom) * progress }));
      if (fraction < 1) animation.current = requestAnimationFrame(frame);
    }
    animation.current = requestAnimationFrame(frame);
  }

  const focusSelection = useEffectEvent(() => {
    if (!selection) {
      const match = vertices.find(vertex => vertex.members.some(node => hits.has(node)));
      if (match) focusOn(match);
    } else if ('node' in selection) {
      const target = maps.chunk.vertices.find(vertex => vertex.id === selection.node.id);
      if (target) focusOn(target, Math.max(zoom, 3.5));
    } else if (selection.edges.length === 1) {
      const link = links.find(item => item.edges.includes(selection.edges[0]));
      if (link) focusOn(link.arc[(link.arc.length - 1) / 2]);
    }
  });

  useEffect(() => {
    focusSelection();
    return () => cancelAnimationFrame(animation.current);
  }, [selection, maps, hits]);

  function changeZoom(factor: number) {
    cancelAnimationFrame(animation.current);
    const nextZoom = zoomBy(zoom, factor);
    const nextLevel = zoomLevel(nextZoom);
    // A sparse sphere can otherwise zoom into empty space between groups.
    if (nextZoom > zoom && nextLevel !== level) {
      const nextRadius = radius * nextZoom / zoom;
      let nearest: Vector | undefined;
      let depth = -Infinity;
      for (const vertex of maps[nextLevel].vertices) {
        const point = project3D(rotate3D(vertex, rotation), nextRadius);
        if (point.z > depth) {
          nearest = vertex;
          depth = point.z;
        }
        if (point.z >= 0 && Math.abs(point.x) < size.width / 2 && Math.abs(point.y) < size.height / 2) {
          nearest = undefined;
          break;
        }
      }
      if (nearest) {
        focusOn(nearest, nextZoom);
        return;
      }
    }
    setView(current => ({ ...current, zoom: zoomBy(current.zoom, factor) }));
  }

  const wheelZoom = useEffectEvent(changeZoom);
  useEffect(() => {
    const element = svg.current!;
    function wheel(event: WheelEvent) {
      event.preventDefault();
      wheelZoom(Math.exp(-Math.sign(event.deltaY) * 0.16));
    }
    element.addEventListener('wheel', wheel, { passive: false });
    return () => element.removeEventListener('wheel', wheel);
  }, []);

  function openVertex(vertex: Vertex) {
    if (level === 'chunk') onSelect({ node: vertex.members[0] });
    else focusOn(focusTarget(vertex, maps[level === 'cluster' ? 'section' : 'chunk'].vertices), level === 'cluster' ? 2 : 4);
  }

  const selectedIds = useMemo(() => {
    if (!selection) return new Set<string>();
    if ('node' in selection) return new Set([selection.node.id]);
    return new Set(selection.edges.flatMap(edge => [edge.source, edge.target]));
  }, [selection]);
  const nodes = vertices.map(vertex => {
    const point = project3D(rotate3D(vertex, rotation), radius);
    const selected = vertex.members.some(node => selectedIds.has(node.id));
    const matched = vertex.members.some(node => hits.has(node));
    const inBounds = Math.abs(point.x) <= size.width / 2 && Math.abs(point.y) <= size.height / 2;
    const labeled = inBounds && labelVisible(point.z, labelSliceDepth, { selected, matched });
    return { vertex, point, selected, matched, labeled };
  });
  const labels = new Map<Vertex, Point>();
  const occupied: Point[] = [];
  const priority = (node: typeof nodes[number]) => Number(node.selected) * 2 + Number(node.matched);
  const labeled = nodes.filter(node => node.labeled).sort((a, b) => priority(b) - priority(a) || b.point.z - a.point.z);
  for (const { vertex, point } of labeled) {
    const offset = placeLabel(point, occupied, size.width, size.height);
    if (offset) labels.set(vertex, offset);
  }
  const titles = visibleLabels([...labels.keys()]);
  const labelCount = `보이는 이름 ${labels.size} / ${vertices.length}`;
  // Paint priority labels last without changing tab order as the sphere rotates.
  if (selectedIds.size || hits.size) nodes.sort((a, b) => priority(a) - priority(b));

  return <div className="cg-canvas">
    {!graph.edges.length && <p className="cg-empty" role="status">선택한 관계에 해당하는 연결이 없습니다.</p>}
    <svg ref={svg} aria-label="구간 관계 지도" role="group"
      onPointerDown={event => {
        if (!event.isPrimary || event.button !== 0) return;
        cancelAnimationFrame(animation.current);
        moved.current = false;
        drag.current = { pointerId: event.pointerId, x: event.clientX, y: event.clientY };
      }}
      onPointerMove={event => {
        if (drag.current?.pointerId !== event.pointerId || !event.buttons) return;
        const dx = event.clientX - drag.current.x;
        const dy = event.clientY - drag.current.y;
        if (!moved.current) {
          if (Math.hypot(dx, dy) < 4) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          moved.current = true;
        }
        drag.current = { pointerId: event.pointerId, x: event.clientX, y: event.clientY };
        setView(current => ({ ...current, rotation: dragRotation(current.rotation, dx, dy, radius) }));
      }}
      onPointerUp={event => { if (drag.current?.pointerId === event.pointerId) drag.current = null; }}
      onPointerCancel={() => { drag.current = null; }}
      onClickCapture={event => { if (moved.current && event.detail > 0) event.stopPropagation(); }}>
      <defs>
        <marker id={arrow} viewBox="0 0 10 10" refX="17" refY="5" markerWidth="10" markerHeight="10"
          markerUnits="userSpaceOnUse" orient="auto">
          <path d="M0 0 L10 5 L0 10 Z" fill="var(--on-container)" />
        </marker>
      </defs>
      <g transform={`translate(${size.width / 2} ${size.height / 2})`}>
        {links.map((link, index) => {
          const first = link.edges[0];
          const { front, back, endsInFront } = paths[index];
          const selected = selection && ('node' in selection
            ? link.from.members.includes(selection.node) || link.to.members.includes(selection.node)
            : selection.edges.some(edge => link.edges.includes(edge)));
          const label = relations[first.type] + ' · ' + link.from.title + ' · ' + link.to.title;
          const select = () => onSelect({ edges: link.edges });
          const marker = first.directed ? `url(#${arrow})` : undefined;
          return <g key={index} role="button" tabIndex={0} className={'cg-link cg-' + first.type}
            aria-label={label} aria-pressed={!!selected} onClick={select} onKeyDown={event => activate(event, select)}
            onFocus={event => {
              if (event.currentTarget.matches(':focus-visible')) focusOn(link.arc[(link.arc.length - 1) / 2]);
            }}>
            <title>{label}</title>
            <path d={front || back} fill="none" stroke="transparent" strokeWidth={front ? 14 : 5} />
            <g fill="none" stroke="currentColor" strokeWidth={first.type === 'related' ? 1 + link.weight * 3 : 2.5}
              strokeDasharray={first.type === 'contrast' ? '7 4' : undefined}>
              {back && <path className="cg-far" d={back} markerEnd={endsInFront ? undefined : marker} />}
              {front && <path className="cg-near" d={front} markerEnd={endsInFront ? marker : undefined} />}
            </g>
          </g>;
        })}
        {nodes.map(({ vertex, point, selected, matched }) => {
          const label = vertex.title + ' · ' + vertex.detail;
          const offset = labels.get(vertex);
          const depth = (point.z + 1) / 2;
          return <g key={vertex.id} role="button" tabIndex={0} aria-pressed={selected} aria-label={label}
            className={'cg-vertex cg-' + level + (matched ? ' cg-match' : '')}
            transform={`translate(${point.x} ${point.y})`}
            onFocus={event => { if (event.currentTarget.matches(':focus-visible')) focusOn(vertex); }}
            onClick={() => openVertex(vertex)} onKeyDown={event => activate(event, () => openVertex(vertex))}>
            <title>{label}</title>
            <circle r="11" fill="transparent" />
            <circle className="cg-dot" r={2 + depth * (level === 'cluster' ? 6 : 4)}
              opacity={0.14 + 0.86 * depth ** 2} />
            {offset && <>
              <line x2={offset.x} y2={offset.y} />
              <g transform={`translate(${offset.x} ${offset.y})`}>
                <rect x={-labelWidth / 2} y={-labelHeight / 2} width={labelWidth} height={labelHeight}
                  rx={level === 'cluster' ? labelHeight / 2 : 10} />
                <text y="-2">{titles.get(vertex)}
                  <tspan x="0" y="13" className="cg-caption">{level === 'chunk'
                    ? shortLabel(vertex.members[0].doc_title, 6) + ' · p.' + vertex.members[0].page
                    : shortLabel(vertex.detail, 11)}</tspan>
                </text>
              </g>
            </>}
          </g>;
        })}
      </g>
    </svg>
    <div className="cg-toolbar">
      <div className="cg-zoom">
        <IconButton label="축소" disabled={zoom <= 0.8}
          onClick={() => changeZoom(1 / 1.45)}><Minus size={18} /></IconButton>
        <span aria-live="polite">{levels[level]}</span>
        <IconButton label="확대" disabled={zoom >= 9}
          onClick={() => changeZoom(1.45)}><Plus size={18} /></IconButton>
        <IconButton label="보기 초기화" onClick={() => {
          cancelAnimationFrame(animation.current);
          setView(initialView);
        }}><RotateCcw size={17} /></IconButton>
      </div>
      <div className="cg-depth">
        <label>이름 표시 깊이
          <input type="range" aria-valuetext={labelCount} min="0.05" max="0.80" step="0.01" value={reverseDepth(labelSliceDepth)}
            onChange={event => {
              const depth = reverseDepth(event.target.valueAsNumber);
              setView(current => ({ ...current, labelSliceDepth: depth }));
            }} />
        </label>
        <span>{labelCount}</span>
      </div>
    </div>
  </div>;
}
