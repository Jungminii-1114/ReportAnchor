import type { PageLayout, PageTextLayer, PageTextLine } from './contracts';

export function clampTextLine(line: PageTextLine): PageTextLine | null {
  if (!line.text.trim() || ![line.x, line.y, line.w, line.h, line.angle].every(Number.isFinite)) return null;
  const x = Math.max(0, line.x);
  const y = Math.max(0, line.y);
  const w = Math.min(line.w, 1 - x, line.x + line.w);
  const h = Math.min(line.h, 1 - y, line.y + line.h);
  return w > 0 && h > 0 ? { ...line, x, y, w, h } : null;
}

// 서버가 준 외접 사각형에서 회전 전의 글줄 크기를 구한다. 두 축 모두 지면 너비를 기준으로 계산한다.
function unrotatedSize(line: PageTextLine, ratio: number) {
  const w = line.w;
  const h = line.h * ratio;
  const angle = Math.abs(line.angle % 180);
  if (angle === 0) return { width: w, height: h };
  if (angle === 90) return { width: h, height: w };

  const radians = angle * Math.PI / 180;
  const cos = Math.abs(Math.cos(radians));
  const sin = Math.sin(radians);
  // w = width * cos + height * sin, h = width * sin + height * cos
  if (angle !== 45 && angle !== 135) {
    const determinant = cos * cos - sin * sin;
    const width = (w * cos - h * sin) / determinant;
    const height = (h * cos - w * sin) / determinant;
    if (width > 0 && height > 0) return { width, height };
  }
  // 대각선이거나 반올림된 좌표로 복원이 어려우면 글자 수로 비율을 추정해 상자 안에 맞춘다.
  const characters = Array.from(line.text).length;
  const height = Math.min(w / (characters * cos + sin), h / (characters * sin + cos));
  return { width: height * characters, height };
}

export function textLineStyle(line: PageTextLine, page: PageLayout) {
  const ratio = page.height / page.width;
  const size = unrotatedSize(line, ratio);
  const width = size.width;
  const height = size.height / ratio;
  return {
    left: `${(line.x + (line.w - width) / 2) * 100}%`,
    top: `${(line.y + (line.h - height) / 2) * 100}%`,
    width: `${width * 100}%`,
    height: `${height * 100}%`,
    fontSize: `${size.height * 100}cqw`,
    transform: line.angle ? `rotate(${line.angle}deg)` : undefined,
  };
}

export function layoutTextLines(layer: PageTextLayer) {
  const lines = layer.lines.map(clampTextLine).filter(line => line !== null);
  return lines.map((line, index) => ({
    style: textLineStyle(line, layer),
    text: index === lines.length - 1 ? line.text : line.text + '\n',
  }));
}

export function textScaleX(naturalWidth: number, targetWidth: number): number {
  if (!Number.isFinite(naturalWidth) || naturalWidth <= 0 || !Number.isFinite(targetWidth) || targetWidth <= 0) return 1;
  return Math.min(2, Math.max(0.5, targetWidth / naturalWidth));
}
