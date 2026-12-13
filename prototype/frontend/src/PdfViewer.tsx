import { memo, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { api, isAbort } from './api';
import type { PageTextLayer } from './contracts';
import { layoutTextLines, textScaleX } from './pdfTextLayer';

export interface PdfViewerProps {
  documentId: string;
  page: number;
  chunkId?: string;
  highlightBlockIds?: string[];
  highlight: boolean;
  /** 서버 렌더 배율. 생략하면 기존 1.5 */
  scale?: number;
  selectable?: boolean;
  onFocusRegion?: (fraction: number) => void;
}

export interface PageResult {
  key: string;
  /** 렌더 배율을 뺀 키. 배율만 바뀌면 새 지면이 올 때까지 이전 지면을 그대로 보여 준다. */
  baseKey: string;
  url: string | null;
}

/** 요청이 실패했을 때의 상태. 같은 지면의 해상도만 올리다 실패하면 보이던 지면을 그대로 둔다. */
export function afterFailure(current: PageResult | null, key: string, baseKey: string): PageResult {
  return current?.baseKey === baseKey && current.url ? current : { key, baseKey, url: null };
}

/** 이미지를 미리 디코딩한다. 디코딩 기능이 없는 환경은 성공으로 본다. 깨진 이미지는 false. */
export async function decodeImage(url: string): Promise<boolean> {
  if (typeof Image === 'undefined') return true;
  const image = new Image();
  image.src = url;
  if (typeof image.decode !== 'function') return true;
  try {
    await image.decode();
    return true;
  } catch {
    return false;
  }
}

const TextLayer = memo(function TextLayer({ layer }: { layer: PageTextLayer }) {
  const root = useRef<HTMLDivElement>(null);
  const lines = layoutTextLines(layer);

  useLayoutEffect(() => {
    const element = root.current;
    if (!element) return;
    const spans = Array.from(element.querySelectorAll<HTMLSpanElement>('.pdf-text-line'));
    function fit() {
      // 회전과 scaleX가 반영되기 전의 CSS 너비를 모두 읽은 뒤 한꺼번에 적용한다.
      const scales = spans.map(span => textScaleX(
        parseFloat(getComputedStyle(span).width),
        parseFloat(getComputedStyle(span.parentElement!).width),
      ));
      spans.forEach((span, index) => {
        span.style.transform = `scaleX(${scales[index]})`;
      });
    }
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(fit);
    if (observer) observer.observe(element);
    else fit();
    document.fonts?.addEventListener('loadingdone', fit);
    return () => {
      observer?.disconnect();
      document.fonts?.removeEventListener('loadingdone', fit);
    };
  }, [layer]);

  if (!lines.length) return null;
  // 스크린 리더에는 지면 대체 텍스트와 기존 원문 텍스트 보기를 제공한다.
  return <div ref={root} className="pdf-text-layer" aria-hidden="true"
    style={{ aspectRatio: `${layer.width} / ${layer.height}` }}>
    {lines.map(({ style, text }, index) => <div className="pdf-text-box" style={style} key={index}>
      <span className="pdf-text-line">{text}</span>
    </div>)}
  </div>;
});

export function PdfPageFrame({ url, page, layer }: { url: string; page: number; layer?: PageTextLayer }) {
  return <div className="pdf-page-frame">
    <img className="pdf-page" src={url} alt={`${page}쪽 PDF 지면`} draggable={false} />
    {layer && <TextLayer layer={layer} />}
  </div>;
}

export function PdfViewer({ documentId, page, chunkId, highlight, highlightBlockIds, scale = 1.5,
  selectable = true, onFocusRegion }: PdfViewerProps) {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<PageResult | null>(null);
  const [textLayer, setTextLayer] = useState<PageTextLayer>();
  const shown = useRef<string | null>(null);
  const baseKey = JSON.stringify([documentId, page, chunkId, highlight, highlightBlockIds, attempt]);
  const key = `${baseKey}@${scale}`;

  useEffect(() => {
    if (!selectable) return;
    const controller = new AbortController();
    api.pageTextLayer(documentId, page, controller.signal).then(layer => {
      if (!controller.signal.aborted) setTextLayer(layer);
    }).catch(() => { /* 텍스트를 가져오지 못해도 지면 이미지는 그대로 표시한다. */ });
    return () => controller.abort();
  }, [documentId, page, selectable]);

  useEffect(() => {
    const controller = new AbortController();
    let pending: string | null = null;
    api.page(documentId, page, chunkId, highlight, controller.signal, highlightBlockIds, scale).then(async ({ image, focus }) => {
      if (controller.signal.aborted) return;
      const url = URL.createObjectURL(image);
      pending = url;
      // 새 지면을 디코딩까지 마친 뒤에 바꿔 끼운다. 확대 중 빈 화면이 깜빡이지 않게 하기 위해서다.
      const decoded = await decodeImage(url);
      if (controller.signal.aborted) return;
      pending = null;
      if (!decoded) {
        // 깨진 지면은 버리고, 같은 지면이 이미 보이고 있으면 그대로 둔다.
        URL.revokeObjectURL(url);
        setResult((current) => afterFailure(current, key, baseKey));
        return;
      }
      const previous = shown.current;
      shown.current = url;
      setResult({ key, baseKey, url });
      if (previous) URL.revokeObjectURL(previous);
      if (focus !== null && Number.isFinite(focus) && focus >= 0 && focus <= 1) onFocusRegion?.(focus);
    }).catch((error: unknown) => {
      if (isAbort(error) || controller.signal.aborted) return;
      // 같은 지면의 해상도만 올리다 실패하면 보이던 지면을 그대로 둔다.
      setResult((current) => afterFailure(current, key, baseKey));
    });
    return () => {
      controller.abort();
      if (pending) URL.revokeObjectURL(pending);
      pending = null;
    };
  }, [documentId, page, chunkId, highlight, highlightBlockIds, scale, key, baseKey, onFocusRegion]);

  useEffect(() => () => {
    if (shown.current) URL.revokeObjectURL(shown.current);
    shown.current = null;
  }, []);

  const current = result?.key === key ? result : result?.baseKey === baseKey && result.url ? result : null;
  if (!current) return <div className="paper-placeholder" role="status">지면 불러오는 중…</div>;
  if (!current.url) return <div className="paper-placeholder">
    <p role="status">지면을 불러오지 못했습니다.</p>
    <button className="tonal-button" onClick={() => setAttempt(attempt + 1)}>다시 시도</button>
  </div>;
  const layer = selectable && textLayer?.document_id === documentId && textLayer.page === page ? textLayer : undefined;
  return <PdfPageFrame url={current.url} page={page} layer={layer} />;
}
