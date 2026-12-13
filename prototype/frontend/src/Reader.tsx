import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent } from 'react';
import { ChevronLeft, ChevronRight, FileText, Focus, Info, Maximize2, Plus, ZoomIn, ZoomOut } from 'lucide-react';
import { api, isAbort } from './api';
import { Dialog, IconButton, Popup } from './Controls';
import { ContinuousPdf } from './ContinuousPdf';
import type { DocumentDetail, DocumentItem } from './contracts';
import { PdfViewer } from './PdfViewer';
import type { PdfViewerProps } from './PdfViewer';
import { RENDER_DEBOUNCE_MS, ZOOM_DEFAULT, ZOOM_MAX, ZOOM_MIN, renderScale, stepZoom, wheelZoom, zoomPercent } from './pdfZoom';

export interface ReaderLocation {
  documentId: string;
  page: number;
  chunkId?: string;
  highlightAvailable?: boolean;
  highlightBlockIds?: string[];
}

interface ReaderProps {
  document: DocumentItem | undefined;
  location: ReaderLocation | null;
  highlight: boolean;
  uploading: boolean;
  pdfWide: boolean;
  onTogglePdfWide: () => void;
  onHighlight: () => void;
  onPick: () => void;
  onPage: (page: number) => void;
  onVisiblePage: (documentId: string, page: number) => void;
}

type ReaderDialog = 'text' | 'info' | 'zoom';
const pageZoomTitle = '현재 쪽을 큰 창에서 보기';

/** 값이 잠시 멈춘 뒤에만 따라간다. 휠을 돌리는 동안 지면을 매번 다시 요청하지 않기 위해 쓴다. */
function useSettled<T>(value: T, delay: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(value), delay);
    return () => window.clearTimeout(timer);
  }, [value, delay]);
  return settled;
}

function ZoomControls({ zoom, onZoom }: { zoom: number; onZoom: (zoom: number) => void }) {
  return <div className="zoom-controls" role="group" aria-label="지면 배율">
    <IconButton label="축소" disabled={zoom <= ZOOM_MIN} onClick={() => onZoom(stepZoom(zoom, -1))}><ZoomOut size={17} /></IconButton>
    <button type="button" className="zoom-percent" aria-label={`현재 배율 ${zoomPercent(zoom)}, 누르면 100%로 되돌리기`}
      title="100%로 되돌리기" onClick={() => onZoom(ZOOM_DEFAULT)}>{zoomPercent(zoom)}</button>
    <IconButton label="확대" disabled={zoom >= ZOOM_MAX} onClick={() => onZoom(stepZoom(zoom, 1))}><ZoomIn size={17} /></IconButton>
  </div>;
}

/** 크게 보기: 이 창 안에서는 일반 휠과 Ctrl+휠 모두 확대·축소로 쓰고, 확대한 지면은 끌어서 옮긴다. */
function PageZoomDialog({ viewer, onClose }: { viewer: PdfViewerProps; onClose: () => void }) {
  const [zoom, setZoom] = useState(ZOOM_DEFAULT);
  const settled = useSettled(zoom, RENDER_DEBOUNCE_MS);
  const dpr = typeof window !== 'undefined' ? window.devicePixelRatio : 1;
  const stage = useRef<HTMLDivElement>(null);
  const zoomRef = useRef(zoom);
  const anchor = useRef<{ x: number; y: number; ratioX: number; ratioY: number } | null>(null);
  const drag = useRef<{ id: number; x: number; y: number; left: number; top: number } | null>(null);
  zoomRef.current = zoom;

  const capture = useCallback((x?: number, y?: number) => {
    const root = stage.current;
    if (!root) return;
    const px = x ?? root.clientWidth / 2;
    const py = y ?? root.clientHeight / 2;
    anchor.current = { x: px, y: py, ratioX: (root.scrollLeft + px) / Math.max(1, root.scrollWidth),
      ratioY: (root.scrollTop + py) / Math.max(1, root.scrollHeight) };
  }, []);

  const change = useCallback((next: number, x?: number, y?: number) => {
    capture(x, y);
    setZoom(next);
  }, [capture]);

  useEffect(() => {
    const root = stage.current;
    if (!root) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const box = root.getBoundingClientRect();
      const next = wheelZoom(zoomRef.current, event.deltaY, event.deltaMode);
      if (next !== zoomRef.current) change(next, event.clientX - box.left, event.clientY - box.top);
    };
    root.addEventListener('wheel', onWheel, { passive: false });
    return () => root.removeEventListener('wheel', onWheel);
  }, [change]);

  useLayoutEffect(() => {
    const root = stage.current;
    const point = anchor.current;
    if (!root || !point) return;
    root.scrollLeft = Math.max(0, point.ratioX * root.scrollWidth - point.x);
    root.scrollTop = Math.max(0, point.ratioY * root.scrollHeight - point.y);
    anchor.current = null;
  }, [zoom]);

  function startDrag(event: ReactPointerEvent<HTMLDivElement>) {
    const root = stage.current;
    if (!root || event.button !== 0 || (event.target as HTMLElement).closest('button')) return;
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, left: root.scrollLeft, top: root.scrollTop };
    root.setPointerCapture(event.pointerId);
  }

  function moveDrag(event: ReactPointerEvent<HTMLDivElement>) {
    const root = stage.current;
    const start = drag.current;
    if (!root || !start || start.id !== event.pointerId) return;
    root.scrollLeft = start.left - (event.clientX - start.x);
    root.scrollTop = start.top - (event.clientY - start.y);
  }

  function endDrag(event: ReactPointerEvent<HTMLDivElement>) {
    if (drag.current?.id !== event.pointerId) return;
    drag.current = null;
    stage.current?.releasePointerCapture(event.pointerId);
  }

  return <Dialog title="크게 보기" wide onClose={onClose}>
    <div className="zoom-toolbar">
      <span className="zoom-hint">휠로 확대·축소, 끌어서 이동</span>
      <ZoomControls zoom={zoom} onZoom={(next) => change(next)} />
    </div>
    <div ref={stage} className="zoom-stage" data-zoomed={zoom > ZOOM_DEFAULT || undefined} tabIndex={0}
      aria-label={`${viewer.page}쪽 크게 보기, 배율 ${zoomPercent(zoom)}`}
      onPointerDown={startDrag} onPointerMove={moveDrag} onPointerUp={endDrag} onPointerCancel={endDrag}
      onKeyDown={(event) => {
        if (event.key === '+' || event.key === '=') { event.preventDefault(); change(stepZoom(zoom, 1)); }
        else if (event.key === '-') { event.preventDefault(); change(stepZoom(zoom, -1)); }
        else if (event.key === '0') { event.preventDefault(); change(ZOOM_DEFAULT); }
      }}>
      <div className="zoom-page" style={{ width: `${zoom * 100}%` }}>
        <PdfViewer {...viewer} scale={renderScale(settled, dpr)} selectable={false} />
      </div>
    </div>
  </Dialog>;
}

function PageField({ page, count, onPage }: { page: number; count: number; onPage: (page: number) => void }) {
  const [draft, setDraft] = useState<{ page: number; value: string } | null>(null);
  const input = draft?.page === page ? draft.value : String(page);
  function commit() {
    setDraft(null);
    const value = Number(input);
    if (/^\d+$/.test(input) && value >= 1 && value <= count && value !== page) onPage(value);
  }

  return <form className="page-field" onSubmit={(event) => { event.preventDefault(); commit(); }}>
    <span aria-hidden="true">p.</span>
    <input aria-label={`페이지 번호, 총 ${count}쪽`} type="text" inputMode="numeric" value={input}
      maxLength={String(count).length} style={{ width: `${Math.max(2, String(count).length)}ch` }}
      onChange={(event) => setDraft({ page, value: event.target.value })}
      onFocus={(event) => event.target.select()} onBlur={commit} />
    <span aria-hidden="true">/ {count}</span>
  </form>;
}

export function DocumentInfo({ item }: { item: DocumentDetail }) {
  return <dl className="document-info">
    <dt>이름</dt><dd>{item.title}</dd>
    <dt>페이지</dt><dd>{item.page_count}쪽</dd>
    {item.extractor && <><dt>추출기</dt><dd>{item.extractor}</dd></>}
    {item.extraction_notice && <><dt>추출 상태</dt><dd>{item.extraction_notice}</dd></>}
    {item.ocr_pages?.length ? <><dt>이미지 판독</dt><dd>{item.ocr_pages.length}쪽</dd></> : null}
    {item.ocr_unavailable_pages?.length ? <><dt>판독 불가</dt><dd>{item.ocr_unavailable_pages.length}쪽</dd></> : null}
    {item.filename && <><dt>파일</dt><dd>{item.filename}</dd></>}
    {item.document_version && <><dt>버전</dt><dd className="meta">{item.document_version}</dd></>}
  </dl>;
}

function DocumentDialog({ kind, item, viewer, onClose }: {
  kind: 'text' | 'info';
  item: DocumentItem;
  viewer: PdfViewerProps;
  onClose: () => void;
}) {
  const [result, setResult] = useState<Partial<DocumentDetail>>();
  const [failed, setFailed] = useState(false);
  const { documentId, page, chunkId } = viewer;

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function load() {
      if (kind === 'text' && chunkId) {
        const chunk = await api.chunk(documentId, chunkId, signal);
        if (!signal.aborted) setResult({ text: chunk.context_text ?? chunk.raw_content ?? chunk.text ?? chunk.quote });
      } else if (kind === 'text') {
        const pageText = await api.pageText(documentId, page, signal);
        if (!signal.aborted) setResult({ text: pageText.text });
      } else {
        const detail = await api.document(documentId, signal);
        if (!signal.aborted) setResult(detail);
      }
    }
    load().catch((error: unknown) => { if (!isAbort(error) && !signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [kind, documentId, page, chunkId]);

  return <Dialog title={kind === 'text' ? '원문 텍스트' : '문서 정보'} wide={kind === 'text'} onClose={onClose}>
    <div className="dialog-body">
      {failed ? <p role="alert">문서 정보를 불러오지 못했습니다.</p> : !result ? <p role="status">불러오는 중…</p> :
        kind === 'text' ? <div className="original-text">{result.text?.trim() || (chunkId ?
          '표시할 원문 텍스트가 없습니다.' : '대화에서 근거를 선택하면 원문 구간을 볼 수 있습니다.')}</div> :
          <DocumentInfo item={{ ...item, ...result }} />}
    </div>
  </Dialog>;
}

export function Reader({ document: item, location, highlight, uploading, pdfWide, onTogglePdfWide, onHighlight, onPick, onPage,
  onVisiblePage }: ReaderProps) {
  const [dialog, setDialog] = useState<ReaderDialog | null>(null);
  const [visible, setVisible] = useState<{ id: string; page: number }>();
  // 문서를 바꿔도 배율은 유지한다. 지면 폭은 문서마다 aspectRatio로 다시 계산된다.
  const [zoom, setZoom] = useState(ZOOM_DEFAULT);
  const settledZoom = useSettled(zoom, RENDER_DEBOUNCE_MS);
  const dpr = typeof window !== 'undefined' ? window.devicePixelRatio : 1;
  const documentId = location?.documentId;
  const reportPage = useCallback((page: number) => {
    if (!documentId) return;
    setVisible((current) => current?.id === documentId && current.page === page ? current : { id: documentId, page });
    onVisiblePage(documentId, page);
  }, [documentId, onVisiblePage]);
  const page = visible && visible.id === documentId ? visible.page : location?.page;
  const viewer = item && location && page ? {
    ...location, page,
    chunkId: page === location.page ? location.chunkId : undefined,
    highlight: highlight && page === location.page && location.highlightAvailable !== false,
  } : null;

  return <main className="reader" aria-label="문서 지면">
    <header className="pane-header reader-header">
      {item && <div className="document-tab" title={item.title}><span>{item.title}</span></div>}
      <div className="reader-actions">
        <button type="button" className="text-button pdf-wide-toggle" aria-pressed={pdfWide} aria-controls="review-panel"
          title={pdfWide ? '대화창을 다시 펼치기' : '대화창을 접고 PDF를 넓게 보기'}
          onClick={onTogglePdfWide}>PDF 넓게 보기</button>
        {viewer && <Popup label="문서 메뉴">{(close) => <>
          <button onClick={() => { close(); setDialog('text'); }}><FileText size={17} />원문 텍스트 보기</button>
          <button onClick={() => { close(); onHighlight(); }}><Focus size={17} />근거 하이라이트 {highlight ? '끄기' : '켜기'}</button>
          <button title={pageZoomTitle} onClick={() => { close(); setDialog('zoom'); }}><Maximize2 size={17} />크게 보기</button>
          <button onClick={() => { close(); setDialog('info'); }}><Info size={17} />문서 정보</button>
        </>}</Popup>}
      </div>
    </header>
    {item && location ? <ContinuousPdf key={`${item.document_id}:${item.document_version}`} location={location}
      count={item.page_count} highlight={highlight} onVisiblePage={reportPage}
      zoom={zoom} renderScale={renderScale(settledZoom, dpr)} onZoom={setZoom} /> :
      <div className="desk desk-empty"><div className="reader-empty">
        <button className="primary-button" disabled={uploading} onClick={onPick}><Plus size={18} />자료 추가</button>
        <p>PDF를 추가하거나 탐색기에서 자료를 여세요.</p>
      </div></div>}
    {item && viewer && <div className="reader-bar" role="group" aria-label="페이지 이동">
      <IconButton label="이전 페이지" disabled={viewer.page <= 1} onClick={() => onPage(viewer.page - 1)}>
        <ChevronLeft size={18} />
      </IconButton>
      <PageField key={viewer.documentId} page={viewer.page} count={item.page_count} onPage={onPage} />
      <IconButton label="다음 페이지" disabled={viewer.page >= item.page_count} onClick={() => onPage(viewer.page + 1)}>
        <ChevronRight size={18} />
      </IconButton>
      <ZoomControls zoom={zoom} onZoom={setZoom} />
      <IconButton className="reader-zoom" label="페이지 크게 보기" title={pageZoomTitle} onClick={() => setDialog('zoom')}>
        <Maximize2 size={17} />
      </IconButton>
    </div>}
    {item && viewer && dialog === 'zoom' && <PageZoomDialog viewer={viewer} onClose={() => setDialog(null)} />}
    {item && viewer && dialog && dialog !== 'zoom' &&
      <DocumentDialog key={`${viewer.documentId}:${viewer.page}:${viewer.chunkId ?? ''}:${dialog}`} kind={dialog}
        item={item} viewer={viewer} onClose={() => setDialog(null)} />}
  </main>;
}
