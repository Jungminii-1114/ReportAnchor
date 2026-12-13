import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { CSSProperties } from 'react';
import { api } from './api';
import type { PageLayout } from './contracts';
import type { ReaderLocation } from './Reader';
import { PdfViewer } from './PdfViewer';
import { anchoredScroll, wheelZoom, ZOOM_DEFAULT } from './pdfZoom';
import type { ZoomAnchor } from './pdfZoom';

interface ContinuousPdfProps {
  location: ReaderLocation;
  count: number;
  highlight: boolean;
  onVisiblePage: (page: number) => void;
  /** 화면 배율(0.5-2.5) */
  zoom?: number;
  /** 서버에 요청할 렌더 배율. 배율이 멈춘 뒤 단계로만 바뀐다. */
  renderScale?: number;
  onZoom?: (zoom: number) => void;
}

export function ContinuousPdf({ location, count, highlight, onVisiblePage, zoom = ZOOM_DEFAULT, renderScale,
  onZoom }: ContinuousPdfProps) {
  const scroller = useRef<HTMLDivElement>(null);
  const sheets = useRef(new Map<number, HTMLDivElement>());
  const activePage = useRef(location.page);
  const lastNavigation = useRef<ReaderLocation | null>(null);
  const focusedRegion = useRef<{ target: ReaderLocation; fraction: number } | undefined>(undefined);
  const navigationTop = useRef<number>(0);
  const zoomAnchor = useRef<ZoomAnchor | null>(null);
  const appliedZoom = useRef(zoom);
  const zoomRef = useRef(zoom);
  const onZoomRef = useRef(onZoom);
  const [layouts, setLayouts] = useState<PageLayout[]>([]);
  const [nearby, setNearby] = useState(() => new Set([location.page]));

  zoomRef.current = zoom;
  onZoomRef.current = onZoom;

  /** 화면 안의 한 점(기본은 가운데)이 어느 지면의 어느 높이에 있는지 기억한다. */
  const captureAnchor = useCallback((viewportX?: number, viewportY?: number) => {
    const root = scroller.current;
    if (!root || !count) return;
    const x = viewportX ?? root.clientWidth / 2;
    const y = viewportY ?? root.clientHeight / 2;
    const reference = root.scrollTop + y;
    let left = 1, right = count;
    while (left < right) {
      const mid = Math.ceil((left + right) / 2);
      if ((sheets.current.get(mid)?.offsetTop ?? Infinity) <= reference) left = mid;
      else right = mid - 1;
    }
    const sheet = sheets.current.get(left);
    if (!sheet || sheet.offsetHeight <= 0) return;
    zoomAnchor.current = {
      page: left,
      fraction: Math.min(1, Math.max(0, (reference - sheet.offsetTop) / sheet.offsetHeight)),
      viewportY: y,
      ratioX: root.scrollWidth > 0 ? (root.scrollLeft + x) / root.scrollWidth : 0.5,
      viewportX: x,
    };
  }, [count]);

  // 브라우저 전체 배율 대신 PDF 지면만 확대한다. React의 onWheel은 passive라 preventDefault가 듣지 않는다.
  useEffect(() => {
    const root = scroller.current;
    if (!root) return;
    const onWheel = (event: WheelEvent) => {
      if (!(event.ctrlKey || event.metaKey) || !onZoomRef.current) return;
      event.preventDefault();
      const box = root.getBoundingClientRect();
      captureAnchor(event.clientX - box.left, event.clientY - box.top);
      const next = wheelZoom(zoomRef.current, event.deltaY, event.deltaMode);
      if (next !== zoomRef.current) onZoomRef.current(next);
    };
    root.addEventListener('wheel', onWheel, { passive: false });
    return () => root.removeEventListener('wheel', onWheel);
  }, [captureAnchor]);

  // 배율이 바뀌면 기준점이 같은 화면 위치에 남도록 스크롤을 보정한다.
  useLayoutEffect(() => {
    if (appliedZoom.current === zoom) return;
    appliedZoom.current = zoom;
    const root = scroller.current;
    const anchor = zoomAnchor.current;
    const sheet = anchor ? sheets.current.get(anchor.page) : undefined;
    if (!root || !anchor || !sheet) return;
    const next = anchoredScroll(anchor, sheet.offsetTop, sheet.offsetHeight, root.scrollWidth);
    root.scrollTop = next.top;
    root.scrollLeft = next.left;
    navigationTop.current = root.scrollTop;
  }, [zoom]);

  useEffect(() => {
    const controller = new AbortController();
    api.pageLayouts(location.documentId, controller.signal).then((data) => {
      if (!controller.signal.aborted) setLayouts(data);
    }).catch(() => { /* Standard-sized placeholders still allow PDF viewing. */ });
    return () => controller.abort();
  }, [location.documentId]);

  useLayoutEffect(() => {
    const root = scroller.current;
    if (!root || !('IntersectionObserver' in window)) return;
    const observer = new IntersectionObserver((entries) => {
      setNearby((current) => {
        const next = new Set(current);
        for (const entry of entries) {
          const page = Number((entry.target as HTMLElement).dataset.pdfPage);
          if (entry.isIntersecting) next.add(page);
          else next.delete(page);
        }
        return next;
      });
    }, { root, rootMargin: '420px 0px' });
    for (const sheet of sheets.current.values()) observer.observe(sheet);
    return () => observer.disconnect();
  }, [count]);

  useLayoutEffect(() => {
    const root = scroller.current;
    const page = lastNavigation.current === location ? activePage.current : location.page;
    lastNavigation.current = location;
    const sheet = sheets.current.get(page);
    if (!root || !sheet) return;
    activePage.current = page;
    const focus = focusedRegion.current;
    root.scrollTop = focus?.target === location && page === location.page
      ? Math.max(sheet.offsetTop - 12, sheet.offsetTop + sheet.offsetHeight * focus.fraction - root.clientHeight * 0.25)
      : page === 1 ? 0 : Math.max(0, sheet.offsetTop - 12);
    navigationTop.current = root.scrollTop;
    captureAnchor();
    onVisiblePage(page);
  }, [location, layouts, onVisiblePage, captureAnchor]);

  const revealRegion = useCallback((fraction: number) => {
    const root = scroller.current;
    const sheet = sheets.current.get(location.page);
    // 강조 위치로는 이동 요청마다 한 번만 옮긴다. 확대 뒤 선명한 지면이 다시 와도 사용자가 보던 곳을 유지한다.
    if (focusedRegion.current?.target === location) return;
    if (!root || !sheet || activePage.current !== location.page || Math.abs(root.scrollTop - navigationTop.current) > 2) return;
    focusedRegion.current = { target: location, fraction };
    root.scrollTop = Math.max(sheet.offsetTop - 12, sheet.offsetTop + sheet.offsetHeight * fraction - root.clientHeight * 0.25);
    navigationTop.current = root.scrollTop;
  }, [location]);

  function trackPage() {
    const root = scroller.current;
    if (!root) return;
    captureAnchor();
    const reference = root.scrollTop + Math.min(100, root.clientHeight / 4);
    let left = 1, right = count;
    while (left < right) {
      const mid = Math.ceil((left + right) / 2);
      if ((sheets.current.get(mid)?.offsetTop ?? Infinity) <= reference) left = mid;
      else right = mid - 1;
    }
    const page = root.scrollTop > 0 && root.scrollTop + root.clientHeight >= root.scrollHeight - 2 ? count : left;
    if (page !== activePage.current) {
      activePage.current = page;
      onVisiblePage(page);
      if (!('IntersectionObserver' in window)) setNearby(new Set([page - 1, page, page + 1]));
    }
  }

  return <div className="desk continuous-desk" ref={scroller} onScroll={trackPage} data-zoomed={zoom !== ZOOM_DEFAULT || undefined}
    style={{ '--pdf-zoom': String(zoom) } as CSSProperties}>
    {Array.from({ length: count }, (_, index) => {
      const page = index + 1;
      const layout = layouts[index];
      const focused = page === location.page && location.highlightAvailable !== false;
      const style = layout?.width > 0 && layout?.height > 0 ? { aspectRatio: `${layout.width} / ${layout.height}` } : undefined;
      return <div key={page} className="paper continuous-paper" data-pdf-page={page} style={style}
        ref={(sheet) => { if (sheet) sheets.current.set(page, sheet); else sheets.current.delete(page); }}>
        {(nearby.has(page) || page === location.page) && <PdfViewer documentId={location.documentId} page={page}
          chunkId={focused && highlight ? location.chunkId : undefined}
          highlight={focused && highlight && Boolean(location.chunkId || location.highlightBlockIds?.length)}
          highlightBlockIds={focused && highlight ? location.highlightBlockIds : undefined} scale={renderScale}
          onFocusRegion={focused && highlight && location.highlightBlockIds?.length ? revealRegion : undefined} />}
      </div>;
    })}
  </div>;
}
