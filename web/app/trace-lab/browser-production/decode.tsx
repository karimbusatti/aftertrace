"use client";

import { useEffect, useRef } from "react";
import { MEDIA_RAMP, TRACE_RAMP } from "@/lib/tracefield/ramp";

/**
 * A name that arrives the way the field does.
 *
 * On a cut the perception's name resolves out of the same density ramps the
 * field is drawn in, one character at a time, left to right. It says that the
 * word and the image come from one machine. Under reduced motion it is simply
 * the word.
 *
 * Drives its own text node in a frame loop rather than through React state, so
 * a cut costs one render, not thirty.
 */

const GLYPHS = Array.from(
  new Set([...TRACE_RAMP.glyphs, ...MEDIA_RAMP.glyphs].filter((g) => g && g.trim()))
);

function hash(a: number, b: number): number {
  let h = (a * 374761393 + b * 668265263) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

interface Props {
  text: string;
  style?: React.CSSProperties;
  /** Milliseconds between one character starting and the next. */
  step?: number;
  /** Milliseconds a character scrambles before it locks. */
  lock?: number;
  reducedMotion?: boolean;
}

export function Decode({ text, style, step = 38, lock = 220, reducedMotion = false }: Props) {
  const ref = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (reducedMotion) { el.textContent = text; return; }
    const start = performance.now();
    const total = text.length * step + lock;
    let raf = 0;
    const frame = (now: number) => {
      const t = now - start;
      let s = "";
      for (let i = 0; i < text.length; i++) {
        const t0 = i * step;
        if (t >= t0 + lock || text[i] === " ") s += text[i];
        else if (t < t0) s += " ";
        else s += GLYPHS[hash(i, Math.floor(t / 40)) % GLYPHS.length];
      }
      el.textContent = s;
      if (t < total) raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [text, step, lock, reducedMotion]);

  // The final word is what assistive tech reads, whatever the glyphs are doing.
  return <span ref={ref} style={{ whiteSpace: "pre", ...style }} aria-label={text}>{text}</span>;
}
