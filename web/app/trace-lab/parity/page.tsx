"use client";

import { useEffect, useRef, useState } from "react";
import { Compositor } from "@/lib/tracefield/compositor";
import { CanvasTraceRenderer } from "@/lib/tracefield/renderer-canvas";
import { effectById } from "@/lib/registry";

/**
 * DOM against canvas, on one field.
 *
 * The point of the spike is that no effect may change simply because it was
 * exported, so this does not run two pipelines and compare the results. It
 * runs ONE compositor and hands the SAME `Field` to both renderers: identical
 * source, identical grid, identical ramp, identical frame. Anything that
 * differs between the two panels is the renderer and nothing else.
 *
 * The clip plays to a fixed time and then pauses, so the field is rich — a
 * frozen first frame would leave the temporal effects empty and prove nothing —
 * and then holds still, so a screenshot of one panel is comparable with a
 * screenshot of the other taken a moment later.
 *
 *   /trace-lab/parity?effect=trace&src=cctv&cell=9&w=390&h=844&t=2.6
 */

const CLIPS: Record<string, string> = {
  cctv: "/lab/cctv.mp4",
  portrait: "/lab/portrait.mp4",
  subject: "/lab/subject.mp4",
};

export default function Parity() {
  const domRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [info, setInfo] = useState("starting…");
  const [cfg, setCfg] = useState({
    effect: "trace", src: "cctv", cell: 9, w: 390, h: 844, t: 2.6, live: false,
  });
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const n = (k: string, d: number) => {
      const v = Number(q.get(k));
      return Number.isFinite(v) && v > 0 ? v : d;
    };
    setCfg({
      effect: q.get("effect") || "trace",
      src: q.get("src") || "cctv",
      cell: n("cell", 9),
      w: n("w", 390),
      h: n("h", 844),
      t: n("t", 2.6),
      live: q.get("live") === "1",
    });
    setReady(true);
  }, []);

  useEffect(() => {
    if (!ready) return;
    const domHost = domRef.current;
    const canvasHost = canvasRef.current;
    const video = videoRef.current;
    if (!domHost || !canvasHost || !video) return;

    const def = effectById(cfg.effect);
    if (!def || def.preview.kind !== "tracefield") {
      setInfo(`"${cfg.effect}" is not a trace-field effect`);
      return;
    }
    // One layer is enough to compare renderers, and the top layer is the one
    // carrying the finest grain and any glyph overrides.
    const layer = def.preview.layers[def.preview.layers.length - 1];

    const grid = {
      fontSize: cfg.cell,
      lineHeight: Math.max(5, Math.round(cfg.cell * 1.22)),
      letterSpacing: 0,
      maxCells: 80000,
    };

    domHost.style.color = layer.color;
    canvasHost.style.color = layer.color;

    const comp = new Compositor(domHost, {
      grid,
      ramp: layer.ramp,
      gamma: layer.gamma ?? 1,
      historyMs: layer.historyMs ?? 0,
      historyDiffusion: layer.historyDiffusion ?? 0,
      historyFloor: layer.historyFloor ?? 0,
    });
    const apply = layer.setup(comp, () => videoRef.current);
    apply(def.alter?.value ?? 0);

    const canvas = new CanvasTraceRenderer(2);
    canvas.mount(canvasHost, comp.getGrid());

    let raf = 0;
    let paused = false;
    let settle = 0;
    let frozen = false;
    const domMs: number[] = [];
    const canMs: number[] = [];

    const loop = () => {
      raf = requestAnimationFrame(loop);
      const v = videoRef.current;
      if (v && !paused && v.currentTime >= cfg.t && !cfg.live) {
        v.pause();
        paused = true;
      }
      // Once the clip is held, let the field settle and then stop driving it
      // ENTIRELY. The two panels are screenshotted one after the other, and a
      // field that is still decaying between the two captures shows up as a
      // renderer difference that is really a timing difference. Freezing makes
      // the comparison a comparison.
      if (paused && !frozen) {
        settle++;
        if (settle > 40) frozen = true;
      }
      if (frozen) return;
      const t0 = performance.now();
      comp.step(performance.now());
      const t1 = performance.now();
      canvas.render(comp.getField(), layer.ramp, layer.gamma ?? 1);
      const t2 = performance.now();
      domMs.push(t1 - t0);
      canMs.push(t2 - t1);
      if (domMs.length > 400) { domMs.shift(); canMs.shift(); }
    };
    raf = requestAnimationFrame(loop);

    const stats = setInterval(() => {
      const q = (a: number[], p: number) => {
        if (!a.length) return 0;
        const s = [...a].sort((x, y) => x - y);
        return +s[Math.min(s.length - 1, Math.floor(s.length * p))].toFixed(2);
      };
      const g = comp.getGrid();
      setInfo(
        `${cfg.effect} · ${cfg.src} · ${g.cols}x${g.rows} = ${g.cols * g.rows} cells · ` +
        `cell ${cfg.cell}px · dom ${q(domMs, 0.5)}/${q(domMs, 0.95)}ms · ` +
        `canvas ${q(canMs, 0.5)}/${q(canMs, 0.95)}ms · glyphs ${canvas.writes}` +
        (frozen ? " · FROZEN" : paused ? " · HELD" : "")
      );
      (window as unknown as Record<string, unknown>).__parity = {
        cols: g.cols, rows: g.rows, cells: g.cols * g.rows,
        domP50: q(domMs, 0.5), domP95: q(domMs, 0.95),
        canP50: q(canMs, 0.5), canP95: q(canMs, 0.95),
        glyphs: canvas.writes, held: paused, frozen,
      };
    }, 400);

    const play = setInterval(() => {
      const v = videoRef.current;
      if (v && v.readyState >= 2 && v.paused && !paused) v.play().catch(() => {});
    }, 300);

    return () => {
      cancelAnimationFrame(raf);
      clearInterval(stats);
      clearInterval(play);
      canvas.destroy();
      comp.destroy();
    };
  }, [ready, cfg]);

  const panel: React.CSSProperties = {
    width: cfg.w, height: cfg.h, background: "#000", overflow: "hidden", flex: "0 0 auto",
  };

  return (
    <main style={{ background: "#000", color: "#f0f0ec", minHeight: "100dvh", padding: 12 }}>
      <p style={{ font: "400 10px/1.6 var(--font-mono), monospace", letterSpacing: ".14em", margin: "0 0 10px", color: "#8d8d86" }}>
        {info}
      </p>
      <div style={{ display: "flex", gap: 12, alignItems: "flex-start" }}>
        <div>
          <p style={lbl}>DOM</p>
          <div id="panel-dom" ref={domRef} style={panel} />
        </div>
        <div>
          <p style={lbl}>CANVAS</p>
          <div id="panel-canvas" ref={canvasRef} style={panel} />
        </div>
      </div>
      <video
        ref={videoRef}
        src={CLIPS[cfg.src] ?? CLIPS.cctv}
        muted
        playsInline
        preload="auto"
        aria-hidden="true"
        style={{ position: "fixed", left: 0, top: 0, width: 1, height: 1, opacity: 0, pointerEvents: "none" }}
      />
    </main>
  );
}

const lbl: React.CSSProperties = {
  font: "400 9px/1 var(--font-mono), monospace",
  letterSpacing: ".24em", color: "#6d6d67", margin: "0 0 6px",
};
