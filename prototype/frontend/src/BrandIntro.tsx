import { useCallback, useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { ArrowRight } from 'lucide-react';
import { BrandMark } from './Controls';
import './brand-intro.css';

const storageKey = 'reportanchor:brand-intro-seen';
const durationMs = 2250;

function shouldPlayIntro() {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return false;
  if (new URLSearchParams(window.location.search).get('intro') === '1') return true;
  try {
    return sessionStorage.getItem(storageKey) !== 'true';
  } catch {
    return true;
  }
}

export function BrandIntro({ children }: { children: ReactNode }) {
  const [playing, setPlaying] = useState(shouldPlayIntro);
  const intro = useRef<HTMLDivElement>(null);
  const workspace = useRef<HTMLDivElement>(null);

  const finish = useCallback(() => {
    setPlaying(false);
    window.requestAnimationFrame(() => workspace.current?.focus({ preventScroll: true }));
  }, []);

  useEffect(() => {
    if (!playing) return;
    intro.current?.focus({ preventScroll: true });
    try { sessionStorage.setItem(storageKey, 'true'); } catch { /* The intro can run without storage. */ }
    const timeout = window.setTimeout(finish, durationMs + 150);
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const handleMotion = (event: MediaQueryListEvent) => { if (event.matches) finish(); };
    motion.addEventListener('change', handleMotion);
    return () => {
      window.clearTimeout(timeout);
      motion.removeEventListener('change', handleMotion);
    };
  }, [playing, finish]);

  return <>
    <div ref={workspace} inert={playing} tabIndex={-1}>{children}</div>
    {playing && <div ref={intro} className="brand-intro" role="dialog" aria-modal="true"
      aria-label="ReportAnchor 시작 화면" tabIndex={-1}
      style={{ '--brand-intro-duration': `${durationMs}ms` } as CSSProperties}
      onAnimationEnd={(event) => {
        if (event.target === event.currentTarget && event.animationName === 'brand-intro-exit') finish();
      }}
      onKeyDown={(event) => {
        if (event.key === 'Escape') {
          event.preventDefault();
          finish();
        }
      }}>
      <div className="brand-intro-atmosphere" aria-hidden="true" />
      <div className="brand-intro-signature">
        <div className="brand-intro-mark" aria-hidden="true">
          <BrandMark />
        </div>
        <h1 className="brand-intro-name"><strong>Report</strong>Anchor</h1>
        <p className="brand-intro-tagline">원문에 닻을 내린 답변.</p>
      </div>
      <button type="button" className="brand-intro-skip" onClick={finish}>
        건너뛰기 <ArrowRight size={16} aria-hidden="true" />
      </button>
    </div>}
  </>;
}
