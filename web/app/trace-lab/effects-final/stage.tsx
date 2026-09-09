"use client";

import { useEffect, useRef } from "react";
import { Compositor, type CompositorOptions } from "@/lib/tracefield/compositor";

/**
 * A field host that the bench drives itself.
 *
 * Deliberately not the shipped `TraceField` component. That one pauses on
 * `visibilitychange` and the compositor's own loop skips work while
 * `document.hidden` is true, which is correct for a page a person is looking
 * at and wrong for a bench being driven by an automated browser, where the
 * document reports hidden and every field renders black.
 *
 * `Compositor.step()` is public for exactly this reason, so the loop lives
 * here: one rAF, with an interval fallback for the case where the host
 * throttles animation frames to nothing. Nothing in `web/lib/tracefield` is
 * modified to make this work.
 */

export interface LabStageProps extends CompositorOptions {
  setup: (c: Compositor) => void;
  onComp?: (c: Compositor | null) => void;
  style?: React.CSSProperties;
  /** Frames to advance immediately on mount, for deterministic capture. */
  prime?: number;
}

export function LabStage({ setup, onComp, style, prime = 0, ...options }: LabStageProps) {
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const comp = new Compositor(host, options);
    setup(comp);
    onComp?.(comp);

    let raf = 0;
    let timer = 0;
    let last = performance.now();
    let ticks = 0;

    const tick = (now: number) => {
      comp.step(now);
      ticks++;
      last = now;
    };

    for (let i = 0; i < prime; i++) tick(performance.now());

    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      tick(now);
    };
    raf = requestAnimationFrame(loop);

    // If rAF is being starved the field would silently freeze, which on a
    // bench looks exactly like an effect that renders nothing. Fall back to a
    // timer rather than reporting a false negative.
    const watchdog = window.setInterval(() => {
      const before = ticks;
      window.setTimeout(() => {
        if (ticks !== before || timer) return;
        cancelAnimationFrame(raf);
        raf = 0;
        timer = window.setInterval(() => tick(performance.now()), 16);
      }, 250);
    }, 1200);

    const ro = new ResizeObserver(() => comp.resize());
    ro.observe(host);

    return () => {
      window.clearInterval(watchdog);
      if (raf) cancelAnimationFrame(raf);
      if (timer) window.clearInterval(timer);
      ro.disconnect();
      comp.destroy();
      onComp?.(null);
      void last;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return <div ref={hostRef} aria-hidden="true" style={{ overflow: "hidden", ...style }} />;
}
