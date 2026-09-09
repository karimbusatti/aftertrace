"use client";

import { useEffect, useRef } from "react";
import { Compositor } from "@/lib/tracefield/compositor";
import type { Engine } from "@/lib/tracefield/browser/engines";

/**
 * One engine's stack of fields, driven by a single frame loop.
 *
 * Each layer is its own Compositor over its own host element, because a
 * Compositor owns one grid and one colour and the whole point of the stack is
 * that those differ per layer. They are stepped in one requestAnimationFrame
 * rather than one each: N loops would let layers drift a frame apart, and on a
 * treatment where the layers are four ages of the same body, drift reads as
 * jitter in the composition.
 *
 * The shipped TraceField component is not used here for the same reason the
 * bench does not use it — it pauses on `visibilitychange`, and the compositor's
 * own loop skips work while `document.hidden`, which is right for a page a
 * person is reading and wrong for an automated browser, where every field
 * renders black.
 */

export interface LayerStackProps {
  engine: Engine;
  video: () => HTMLVideoElement | null;
  /** The engine's one variable. Applied live, without rebuilding the fields. */
  value: number;
  onStats?: (s: { fps: number; ms: number; cells: number; layers: number }) => void;
}

export function LayerStack({ engine, video, value, onStats }: LayerStackProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const applyRef = useRef<((v: number) => void)[]>([]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    host.textContent = "";

    const comps: Compositor[] = [];
    const applies: ((v: number) => void)[] = [];

    for (const layer of engine.layers) {
      const el = document.createElement("div");
      el.setAttribute("aria-hidden", "true");
      el.style.cssText = "position:absolute;inset:0;overflow:hidden";
      el.style.color = layer.color;
      host.appendChild(el);

      const comp = new Compositor(el, {
        grid: {
          fontSize: layer.cell,
          lineHeight: Math.max(5, Math.round(layer.cell * 1.22)),
          letterSpacing: 0,
          maxCells: 12000,
        },
        ramp: layer.ramp,
        gamma: layer.gamma ?? 1,
        historyMs: layer.historyMs ?? 0,
        historyDiffusion: layer.historyDiffusion ?? 0,
        historyFloor: layer.historyFloor ?? 0,
      });
      applies.push(layer.setup(comp, video));
      comps.push(comp);
    }
    applyRef.current = applies;
    for (const a of applies) a(value);

    let raf = 0;
    let timer = 0;
    let ticks = 0;
    const step = (now: number) => {
      for (const c of comps) c.step(now);
      ticks++;
    };
    const loop = (now: number) => { raf = requestAnimationFrame(loop); step(now); };
    raf = requestAnimationFrame(loop);

    // rAF is starved in a hidden document; without a fallback the whole stack
    // freezes, which looks exactly like six broken effects.
    const watchdog = window.setInterval(() => {
      const before = ticks;
      window.setTimeout(() => {
        if (ticks !== before || timer) return;
        cancelAnimationFrame(raf);
        raf = 0;
        timer = window.setInterval(() => step(performance.now()), 16);
      }, 250);
    }, 1200);

    const statTimer = onStats
      ? window.setInterval(() => {
          let ms = 0, cells = 0, fps = 0;
          for (const c of comps) { ms += c.stats.frameMs; cells += c.stats.cells; fps = Math.max(fps, c.stats.fps); }
          onStats({ fps: Math.round(fps), ms: +ms.toFixed(2), cells, layers: comps.length });
        }, 500)
      : 0;

    const ro = new ResizeObserver(() => { for (const c of comps) c.resize(); });
    ro.observe(host);

    (window as unknown as { __browser?: unknown }).__browser = { comps, engine: engine.id };

    return () => {
      window.clearInterval(watchdog);
      if (statTimer) window.clearInterval(statTimer);
      if (raf) cancelAnimationFrame(raf);
      if (timer) window.clearInterval(timer);
      ro.disconnect();
      for (const c of comps) c.destroy();
      host.textContent = "";
      applyRef.current = [];
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engine.id]);

  useEffect(() => {
    for (const a of applyRef.current) a(value);
  }, [value]);

  return <div ref={hostRef} aria-hidden="true" style={{ position: "absolute", inset: 0, overflow: "hidden" }} />;
}
