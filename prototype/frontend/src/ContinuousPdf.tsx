import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { api } from './api';
import type { PageLayout } from './contracts';
import type { ReaderLocation } from './Reader';
import { PdfViewer } from './PdfViewer';

interface ContinuousPdfProps {
  location: ReaderLocation;
  count: number;
  highlight: boolean;
  onVisiblePage: (page: number) => void;
}

export function ContinuousPdf({ location, count, highlight, onVisiblePage }: ContinuousPdfProps) {
  const scroller = useRef<HTMLDivElement>(null);
  const sheets = useRef(new Map<number, HTMLDivElement>());
  const activePage = useRef(location.page);
  const lastNavigation = useRef<ReaderLocation | null>(null);
  const focusedRegion = useRef<{ target: ReaderLocation; fraction: number } | undefined>(undefined);
  const navigationTop = useRef<number>(0);
  const [layouts, setLayouts] = useState<PageLayout[]>([]);
  const [nearby, setNearby] = useState(() => new Set([location.page]));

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
    onVisiblePage(page);
  }, [location, layouts, onVisiblePage]);

  const revealRegion = useCallback((fraction: number) => {
    const root = scroller.current;
    const sheet = sheets.current.get(location.page);
    if (!root || !sheet || activePage.current !== location.page || Math.abs(root.scrollTop - navigationTop.current) > 2) return;
    focusedRegion.current = { target: location, fraction };
    root.scrollTop = Math.max(sheet.offsetTop - 12, sheet.offsetTop + sheet.offsetHeight * fraction - root.clientHeight * 0.25);
    navigationTop.current = root.scrollTop;
  }, [location]);

  function trackPage() {
    const root = scroller.current;
    if (!root) return;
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

  return <div className="desk continuous-desk" ref={scroller} onScroll={trackPage}>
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
          highlightBlockIds={focused && highlight ? location.highlightBlockIds : undefined}
          onFocusRegion={focused && highlight && location.highlightBlockIds?.length ? revealRegion : undefined} />}
      </div>;
    })}
  </div>;
}
