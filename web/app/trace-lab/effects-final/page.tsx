"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { LabStage } from "./stage";
import type { Compositor } from "@/lib/tracefield/compositor";
import {
  STUDIES, LAB_SOURCES, type LabSource,
} from "@/lib/tracefield/lab/catalogue";

/**
 * The curation bench.
 *
 * Developer only. Nothing here is production UI and nothing here is wired to
 * the effect picker — the brief was explicit that curation happens before
 * integration, and mixing the two is how a lab turns into a filter website.
 *
 * The rules this page follows, in order of how often they get broken:
 *
 *   ONE EFFECT AT A TIME. No grid, no thumbnails, no 21 buttons. A treatment
 *   that has to compete with twenty others on screen is being judged as a
 *   swatch, and swatches are exactly how the old preset list happened.
 *
 *   THE EFFECT OWNS THE SCREEN. The stage is a full 390x844 and the chrome is
 *   an index, a name, a sentence. Everything else is one line of monospace at
 *   the bottom.
 *
 *   JUDGED IN MOTION. The clip runs, always. There is no still mode, because
 *   half of these treatments are about time and a still would flatter the
 *   other half unfairly.
 *
 *   HOLD TO SEE SOURCE. Press and hold anywhere and the untreated footage
 *   appears in exactly the same frame. Release and the machine's version comes
 *   back. That is the whole comparison apparatus.
 */

const STAGE = { w: 390, h: 844 };

/**
 * Cell geometry. The grain is FIXED — 9px glyphs on an 11px line, whatever the
 * stage is. A larger stage holds more characters; it does not hold bigger ones.
 * That is the same rule `grid.ts` states for the shipped engine, and it is what
 * makes a desktop measurement comparable to a phone one: the per-cell cost is
 * identical and only the count moves.
 */
const GRID = { fontSize: 9, lineHeight: 11, letterSpacing: 0, maxCells: 9000 };

export default function EffectsFinal() {
  const [i, setI] = useState(0);
  const [srcIdx, setSrcIdx] = useState(0);
  const [holding, setHolding] = useState(false);
  const [index, setIndex] = useState(false);
  const [stats, setStats] = useState({ fps: 0, ms: 0, cells: 0 });

  const study = STUDIES[i];
  const src: LabSource = LAB_SOURCES[srcIdx];

  const videoRef = useRef<HTMLVideoElement>(null);
  const compRef = useRef<Compositor | null>(null);

  const go = useCallback((d: number) => {
    setI((v) => (v + d + STUDIES.length) % STUDIES.length);
  }, []);

  // Deep-linkable so a treatment can be captured, and compared, at a known
  // study and a known source without clicking through the rail.
  const [bare, setBare] = useState(false);
  const [stage, setStage] = useState(STAGE);
  const [cell, setCell] = useState(GRID.fontSize);
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const qi = Number(q.get("i"));
    if (Number.isFinite(qi) && qi >= 1 && qi <= STUDIES.length) setI(qi - 1);
    const qs = q.get("src");
    const k = LAB_SOURCES.findIndex((s) => s.id === qs);
    if (k >= 0) setSrcIdx(k);
    setBare(q.get("bare") === "1");
    const w = Number(q.get("w"));
    const h = Number(q.get("h"));
    // Stage size is overridable so the same treatment can be measured at phone,
    // large-phone and desktop cell counts without three copies of the bench.
    if (w > 100 && h > 100) setStage({ w, h });
    const cell = Number(q.get("cell"));
    // Export renders at a finer grain than the live preview. The treatment is
    // identical; only the cell count changes, which is the one axis where a
    // render budget and a display budget legitimately differ.
    if (cell >= 5 && cell <= 24) setCell(cell);
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") go(1);
      else if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "ArrowDown") setSrcIdx((v) => (v + 1) % LAB_SOURCES.length);
      else if (e.key === "ArrowUp") setSrcIdx((v) => (v + LAB_SOURCES.length - 1) % LAB_SOURCES.length);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [go]);

  // Autoplay does not fire in a document that reports itself hidden, and a
  // paused decoder renders every field black — which on a bench is
  // indistinguishable from an effect that does not work. Keep it playing.
  useEffect(() => {
    const t = setInterval(() => {
      const v = videoRef.current;
      if (v && v.readyState >= 2 && v.paused) v.play().catch(() => {});
    }, 400);
    return () => clearInterval(t);
  }, []);

  // Stats are read on an interval, never per frame: putting the reconciler on
  // the render path is exactly what the field engine exists to avoid.
  useEffect(() => {
    const t = setInterval(() => {
      const c = compRef.current;
      if (!c) return;
      setStats({
        fps: Math.round(c.stats.fps),
        ms: +c.stats.frameMs.toFixed(2),
        cells: c.stats.cells,
      });
    }, 500);
    return () => clearInterval(t);
  }, []);

  // --- gesture: hold reveals the source, drag moves the rail ---------------
  const gesture = useRef({ x: 0, y: 0, id: -1, timer: 0, moved: false, held: false });

  const onDown = (e: React.PointerEvent) => {
    const g = gesture.current;
    g.x = e.clientX; g.y = e.clientY; g.id = e.pointerId;
    g.moved = false; g.held = false;
    window.clearTimeout(g.timer);
    // A short delay so a swipe never flashes the source on its way past.
    g.timer = window.setTimeout(() => {
      if (!g.moved) { g.held = true; setHolding(true); }
    }, 140);
  };

  const onMove = (e: React.PointerEvent) => {
    const g = gesture.current;
    if (g.id !== e.pointerId) return;
    if (Math.abs(e.clientX - g.x) > 12 || Math.abs(e.clientY - g.y) > 12) {
      g.moved = true;
      window.clearTimeout(g.timer);
    }
  };

  const onUp = (e: React.PointerEvent) => {
    const g = gesture.current;
    if (g.id !== e.pointerId) return;
    window.clearTimeout(g.timer);
    const dx = e.clientX - g.x;
    const dy = e.clientY - g.y;
    if (g.held) setHolding(false);
    else if (Math.abs(dx) > 46 && Math.abs(dx) > Math.abs(dy)) go(dx < 0 ? 1 : -1);
    g.id = -1; g.held = false;
  };

  const setup = useCallback((c: Compositor) => {
    study.setup(c, () => videoRef.current, src);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [study.key, src.id]);

  const n = STUDIES.length;
  const label = useMemo(
    () => `${String(i + 1).padStart(2, "0")} / ${String(n).padStart(2, "0")}`,
    [i, n]
  );

  return (
    <main
      style={{
        minHeight: "100dvh", background: "#000", display: "flex",
        alignItems: "flex-start", justifyContent: "center",
      }}
    >
      <div
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
        onContextMenu={(e) => e.preventDefault()}
        style={{
          position: "relative", width: stage.w, height: stage.h,
          background: "#000", overflow: "hidden", touchAction: "pan-y",
          userSelect: "none", WebkitUserSelect: "none",
        }}
      >
        {/*
          The source video is a real element in the layout rather than a 1px
          decoy: a detached <video> is not reliably decoded, and this one has to
          be both the field's frame provider and the thing shown on hold.
        */}
        <video
          key={src.id}
          ref={videoRef}
          src={src.video}
          muted
          loop
          playsInline
          autoPlay
          preload="auto"
          aria-hidden="true"
          style={{
            position: "absolute", inset: 0, width: "100%", height: "100%",
            // Matched to the field's own placement so the comparison is
            // between treatments, not between two different crops.
            objectFit: src.fit,
            objectPosition: `50% ${(src.fy * 100).toFixed(0)}%`,
            transform: src.zoom !== 1 ? `scale(${src.zoom})` : undefined,
            opacity: holding ? 1 : 0,
            transition: "opacity 90ms linear",
            pointerEvents: "none",
          }}
        />

        <LabStage
          // Stage and grain are part of the identity of a field: the grid is
          // measured once at construction, so changing either without a
          // remount leaves the old cell budget in place and silently renders
          // at the wrong resolution.
          key={`${study.key}:${src.id}:${stage.w}x${stage.h}:${cell}`}
          grid={{
            fontSize: cell,
            lineHeight: Math.max(5, Math.round(cell * (GRID.lineHeight / GRID.fontSize))),
            letterSpacing: 0,
            maxCells: Math.min(
              80000,
              Math.max(9000, Math.ceil((stage.w * stage.h) / (cell * 0.605 * cell * 1.22)))
            ),
          }}
          ramp={study.ramp}
          gamma={study.gamma ?? 1}
          historyMs={study.historyMs ?? 0}
          historyDiffusion={study.historyDiffusion ?? 0}
          historyFloor={study.historyFloor ?? 0}
          maxFps={study.maxFps ?? 0}
          setup={setup}
          onComp={(c) => {
            compRef.current = c;
            // Bench hook. The lab is developer-only and reads its own numbers
            // out of the running field rather than guessing at them.
            (window as unknown as { __lab?: unknown }).__lab = c;
          }}
          style={{
            position: "absolute", inset: 0,
            color: "#f0f0ec",
            opacity: holding ? 0 : 1,
            transition: "opacity 90ms linear",
          }}
        />

        {/* --- chrome ---------------------------------------------------- */}
        <div
          style={{
            position: "absolute", inset: 0, pointerEvents: "none",
            display: "flex", flexDirection: "column", justifyContent: "space-between",
            padding: "18px 18px 20px",
            font: "400 10px/1.5 var(--font-mono), ui-monospace, monospace",
            letterSpacing: "0.18em", color: "#8a8a84",
            opacity: bare ? 0 : holding ? 0.35 : 1, transition: "opacity 90ms linear",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <span style={{ color: "#f0f0ec" }}>{label}</span>
            <span>
              {study.tier === "ARCHIVE" ? "ARCHIVED" : `${study.tier} TIER`}
              {"  ·  "}{stats.fps} FPS · {stats.ms}MS · {stats.cells}
            </span>
          </div>

          <div>
            <p style={{ margin: 0, color: "#54544e" }}>{study.family}</p>
            <h1
              style={{
                margin: "6px 0 0",
                font: "500 26px/1.1 var(--font-grotesk), system-ui, sans-serif",
                letterSpacing: "-0.02em", color: "#f0f0ec",
              }}
            >
              {study.study}
            </h1>
            <p
              style={{
                margin: "10px 0 0", maxWidth: 320,
                font: "400 13px/1.5 var(--font-grotesk), system-ui, sans-serif",
                letterSpacing: 0, color: "#a8a8a2",
              }}
            >
              {study.concept}
            </p>
            <p style={{ margin: "16px 0 0", color: "#54544e" }}>
              {src.label.toUpperCase()} · HOLD TO SEE SOURCE
            </p>
          </div>
        </div>
      </div>

      {/* --- dev rail, outside the stage ---------------------------------- */}
      {!bare && <aside
        style={{
          position: "fixed", left: 0, right: 0, bottom: 0,
          display: "flex", gap: 14, alignItems: "center", flexWrap: "wrap",
          padding: "8px 12px", background: "#000",
          borderTop: "1px solid #1a1a18",
          font: "400 9px/1 var(--font-mono), ui-monospace, monospace",
          letterSpacing: "0.2em", color: "#54544e",
        }}
      >
        <button onClick={() => go(-1)} style={btn}>PREV</button>
        <button onClick={() => go(1)} style={btn}>NEXT</button>
        <span style={{ color: "#2a2a28" }}>|</span>
        {LAB_SOURCES.map((s, k) => (
          <button
            key={s.id}
            onClick={() => setSrcIdx(k)}
            style={{ ...btn, color: k === srcIdx ? "#f0f0ec" : "#54544e" }}
          >
            {s.label.toUpperCase()}
          </button>
        ))}
        <span style={{ color: "#2a2a28" }}>|</span>
        <button onClick={() => setIndex((v) => !v)} style={btn}>
          {index ? "HIDE INDEX" : "INDEX"}
        </button>
        <span style={{ marginLeft: "auto", color: "#3a3a38" }}>{study.structure.slice(0, 92)}…</span>
      </aside>}

      {index && !bare && (
        <div
          style={{
            position: "fixed", left: 0, bottom: 30, maxHeight: "70dvh", overflow: "auto",
            background: "#000", borderTop: "1px solid #1a1a18", borderRight: "1px solid #1a1a18",
            padding: "10px 14px 14px", minWidth: 260,
            font: "400 10px/1.9 var(--font-mono), ui-monospace, monospace",
            letterSpacing: "0.14em",
          }}
        >
          {STUDIES.map((s, k) => (
            <button
              key={s.key}
              onClick={() => { setI(k); setIndex(false); }}
              style={{ ...btn, display: "block", color: k === i ? "#f0f0ec" : "#54544e" }}
            >
              {String(k + 1).padStart(2, "0")} &nbsp; {s.tier === "ARCHIVE" ? "—" : s.tier} &nbsp;
              {s.family} / {s.study}
            </button>
          ))}
        </div>
      )}
    </main>
  );
}

const btn: React.CSSProperties = {
  background: "none", border: "none", padding: 0, margin: 0,
  cursor: "pointer", font: "inherit", letterSpacing: "inherit",
  color: "inherit", textAlign: "left",
};
