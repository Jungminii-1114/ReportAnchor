// PDF 지면 확대·축소 계산. 화면 요소와 분리해 테스트할 수 있게 순수 함수로 둔다.

export const ZOOM_MIN = 0.5;
export const ZOOM_MAX = 2.5;
export const ZOOM_DEFAULT = 1;
/** 버튼 한 번에 바뀌는 배율 */
export const ZOOM_STEP = 0.1;
/** 배율이 멈춘 뒤 선명한 지면을 다시 요청하기까지 기다리는 시간(ms) */
export const RENDER_DEBOUNCE_MS = 240;
/** 서버가 지원하는 최대 배율은 4다. */
export const RENDER_TIERS = [2, 3, 4] as const;

export function clampZoom(zoom: number): number {
  if (!Number.isFinite(zoom)) return ZOOM_DEFAULT;
  return Math.round(Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, zoom)) * 100) / 100;
}

/** 버튼 확대·축소. 10% 단위 눈금에 맞춘다. */
export function stepZoom(zoom: number, direction: 1 | -1): number {
  const snapped = Math.round(zoom / ZOOM_STEP) * ZOOM_STEP;
  const next = Math.abs(snapped - zoom) < 0.001 ? snapped + direction * ZOOM_STEP
    : direction > 0 ? Math.ceil(zoom / ZOOM_STEP) * ZOOM_STEP : Math.floor(zoom / ZOOM_STEP) * ZOOM_STEP;
  return clampZoom(next);
}

/** 휠·핀치 한 번의 배율 변화. 줄 단위(deltaMode 1)와 페이지 단위(2) 휠도 픽셀로 맞춘다. */
export function wheelZoom(zoom: number, deltaY: number, deltaMode = 0): number {
  const pixels = deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * 400 : deltaY;
  const limited = Math.max(-120, Math.min(120, pixels));
  const base = Number.isFinite(zoom) ? zoom : ZOOM_DEFAULT;
  // 반올림하지 않는다. 터치패드 핀치는 한 번에 1px 안팎이라, 매번 1% 단위로 자르면 배율이 움직이지 않는다.
  return Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, base * Math.exp(-limited * 0.0025)));
}

export function zoomPercent(zoom: number): string {
  return `${Math.round(zoom * 100)}%`;
}

/** 화면 배율에 맞는 서버 렌더 배율. 단계로 묶어 휠마다 새 요청이 나가지 않게 한다. */
export function renderScale(zoom: number, dpr = 1): number {
  const density = Number.isFinite(dpr) ? Math.min(2.5, Math.max(1, dpr)) : 1;
  const target = (Number.isFinite(zoom) && zoom > 0 ? zoom : ZOOM_DEFAULT) * density;
  // 화면 픽셀보다 한 단계 높게 렌더링해 작은 글자도 선명하게 유지한다.
  if (target <= 1) return RENDER_TIERS[0];
  if (target <= 2) return RENDER_TIERS[1];
  return RENDER_TIERS[2];
}

/** 확대 기준점. 기준점이 있는 지면과 그 지면 안의 세로 비율, 화면 안의 위치를 기억한다. */
export interface ZoomAnchor {
  page: number;
  fraction: number;
  viewportY: number;
  ratioX: number;
  viewportX: number;
}

/** 지면이 다시 그려진 뒤 기준점이 같은 화면 위치에 오도록 스크롤 값을 계산한다. */
export function anchoredScroll(anchor: ZoomAnchor, sheetTop: number, sheetHeight: number, scrollWidth: number) {
  return {
    top: Math.max(0, sheetTop + sheetHeight * anchor.fraction - anchor.viewportY),
    left: Math.max(0, scrollWidth * anchor.ratioX - anchor.viewportX),
  };
}
