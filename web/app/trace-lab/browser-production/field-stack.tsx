"use client";

import { useEffect, useImperativeHandle, useRef, forwardRef } from "react";
import { Compositor } from "@/lib/tracefield/compositor";
import type { EngineLayer } from "@/lib/registry";

/**
 * One trace-field effect: its stack of fields, driven by a single frame loop.
 *
 * Stepping every layer in one requestAnimationFrame rather than one each keeps
 * the layers of a composition from drifting a frame apart, which on an effect
 * made of four ages of the same body reads as jitter.
 *
 * RESIDUE
 * `release()` is what makes a cut between two trace fields different from a
 * cut between two unrelated renderers. It detaches the sources and gives the
 * compositor a memory half-life, so the field stops receiving evidence and
 * starts decaying in place — the outgoing reading dying as the incoming one
 * writes through the same cells. It is not a fade: nothing is being made
 * transparent, the machine is simply no longer being told anything.
 *
 * Effects with no history of their own get one for the duration of the
 * release, because the alternative is a hard cut and the whole point of the
 * transition is that a field which remembers leaves something behind.
 */

export interface FieldStackHandle {
  /** Detach sources and let the field decay. Returns the ms it will take. */
  release(): number;
  stats(): { cells: number; ms: number; layers: number };
}

interface Props {
  layers: EngineLayer[];
  video: () => HTMLVideoElement | null;
  alter: number;
  /** Milliseconds of decay when released. */
  residueMs?: number;
  /**
   * Multiplier on every layer's glyph size.
   *
   * The grid has a fixed grain and a capped cell count, and the cap TRUNCATES
   * rows rather than coarsening the grain — so a field mounted full-bleed on a
   * desktop monitor at phone grain would simply stop two thirds of the way
   * down. Scaling the glyphs with the screen keeps the cell count, and so the
   * composition, the same on every device: a laptop sees the same field a
   * phone does, drawn larger.
   */
  cellScale?: number;
  /** Cell budget per layer; see `maxCellsFor`. Must match the exporter's. */
  maxCells?: number;
  /** How the glyphs reach the screen. Both are pixel-identical. */
  renderer?: "row" | "canvas";
  /**
   * Keep stepping while the document is hidden. Only automated review needs
   * this; for a visitor it is a battery drain on a page nobody can see.
   */
  runHidden?: boolean;
}

/** One rounding rule for the browser and the exporter, or their grids differ. */
export function cellSize(cell: number, scale: number): number {
  return Math.round(cell * scale * 2) / 2;
}

const PHONE_AREA = 430 * 932;
const PHONE_CELLS = 14000;

/**
 * How much larger to draw the glyphs on this screen.
 *
 * Every phone draws at the authored grain. A bigger screen gets a little
 * larger type — enough that a glyph is still legible at desk distance — but
 * spends most of its extra area on MORE cells, not bigger ones: scaling the
 * glyphs all the way turned a monitor into a field of fat blocks with less
 * detail than the phone had.
 */
export function cellScaleFor(w: number, h: number): number {
  const s = Math.sqrt((w * h) / PHONE_AREA);
  return Math.min(1.45, Math.max(1, 1 + (s - 1) * 0.3));
}

/**
 * The cell budget for this screen at that scale.
 *
 * The grid TRUNCATES rows past its budget rather than coarsening, so the
 * budget has to cover the screen. A desktop processor can afford it; the cap
 * keeps a 5K display from asking for a quarter of a million cells.
 */
export function maxCellsFor(w: number, h: number): number {
  const sc = cellScaleFor(w, h);
  const want = (PHONE_CELLS * (w * h)) / PHONE_AREA / (sc * sc);
  return Math.round(Math.min(40000, Math.max(PHONE_CELLS, want * 1.15)));
}

export const FieldStack = forwardRef<FieldStackHandle, Props>(function FieldStack(
  { layers, video, alter, residueMs = 620, cellScale = 1, maxCells = PHONE_CELLS, renderer = "row", runHidden = false },
  ref
) {
  const hostRef = useRef<HTMLDivElement>(null);
  const compsRef = useRef<Compositor[]>([]);
  const applyRef = useRef<((v: number) => void)[]>([]);

  useImperativeHandle(ref, () => ({
    release() {
      for (const c of compsRef.current) {
        for (const id of ["read", "trace", "flow", "id", "core", "rind", "s0", "s1", "s2",
                          "ec0", "ec1", "ec2", "ec3", "m"]) {
          const s = c.get(id);
          if (s) s.enabled = false;
        }
        c.historyMs = residueMs;
        c.historyDiffusion = 0.16;
      }
      return residueMs;
    },
    stats() {
      const comps = compsRef.current;
      let cells = 0, ms = 0;
      for (const c of comps) { cells += c.stats.cells; ms += c.stats.frameMs; }
      return { cells, ms: +ms.toFixed(2), layers: comps.length };
    },
  }));

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    host.textContent = "";

    const comps: Compositor[] = [];
    const applies: ((v: number) => void)[] = [];

    for (const layer of layers) {
      const el = document.createElement("div");
      el.setAttribute("aria-hidden", "true");
      el.style.cssText = "position:absolute;inset:0;overflow:hidden";
      el.style.color = layer.color;
      host.appendChild(el);

      const cell = cellSize(layer.cell, cellScale);
      const comp = new Compositor(el, {
        grid: {
          fontSize: cell,
          lineHeight: Math.max(5, Math.round(cell * 1.22)),
          letterSpacing: 0,
          maxCells,
        },
        ramp: layer.ramp,
        gamma: layer.gamma ?? 1,
        historyMs: layer.historyMs ?? 0,
        historyDiffusion: layer.historyDiffusion ?? 0,
        historyFloor: layer.historyFloor ?? 0,
        renderer,
      });
      applies.push(layer.setup(comp, video));
      comps.push(comp);
    }
    compsRef.current = comps;
    applyRef.current = applies;
    for (const a of applies) a(alter);

    let raf = 0;
    let timer = 0;
    let ticks = 0;
    const step = (now: number) => {
      if (!runHidden && document.hidden) return;
      for (const c of comps) c.step(now);
      ticks++;
    };
    const loop = (now: number) => { raf = requestAnimationFrame(loop); step(now); };
    raf = requestAnimationFrame(loop);

    // rAF is starved in a hidden document; without this the field freezes and
    // looks like a broken effect rather than a paused one.
    const watchdog = window.setInterval(() => {
      const before = ticks;
      window.setTimeout(() => {
        // A hidden page is meant to be idle, not starved; leave rAF alone.
        if (ticks !== before || timer || (!runHidden && document.hidden)) return;
        cancelAnimationFrame(raf); raf = 0;
        timer = window.setInterval(() => step(performance.now()), 16);
      }, 250);
    }, 1200);

    const ro = new ResizeObserver(() => { for (const c of comps) c.resize(); });
    ro.observe(host);

    return () => {
      window.clearInterval(watchdog);
      if (raf) cancelAnimationFrame(raf);
      if (timer) window.clearInterval(timer);
      ro.disconnect();
      for (const c of comps) c.destroy();
      compsRef.current = [];
      applyRef.current = [];
      host.textContent = "";
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    for (const a of applyRef.current) a(alter);
  }, [alter]);

  return <div ref={hostRef} aria-hidden="true" style={{ position: "absolute", inset: 0, overflow: "hidden" }} />;
});
