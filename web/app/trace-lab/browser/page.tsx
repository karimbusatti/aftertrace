"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ENGINES, ECHO_VARIANTS } from "@/lib/tracefield/browser/engines";
import { LayerStack } from "./stack";

/**
 * The production effect browser, as a study.
 *
 * Nothing here is wired to the shipped picker. It exists to answer one
 * question: does choosing between six machine perceptions of the same footage
 * feel like an instrument, or like six filter buttons?
 *
 * The rules it holds to, and why each one is a rule rather than a preference:
 *
 *   ONE PERCEPTION AT A TIME. No grid, no thumbnails, no carousel. A treatment
 *   shown beside five others is being compared as a swatch; shown alone it has
 *   to hold the screen on its own, which is the only test that matters.
 *
 *   THE OUTPUT IS THE PAGE. The field runs edge to edge from below the title
 *   block to the bottom of the frame. Type sits above it, on black, never over
 *   it — the machine's picture is never something to read through.
 *
 *   HARD CUTS. Changing perception is a cut, not a transition. Sliding one
 *   treatment over another invites you to compare them as images; cutting makes
 *   you notice that the same street has been re-perceived.
 *
 *   HOLD IS INSTANT. No fade on the source swap, deliberately. A cross-fade
 *   turns a comparison into an effect, and the whole value of the gesture is
 *   that the two states are seen as alternatives rather than as a blend.
 *
 *   ONE VARIABLE, HIDDEN. Each engine has exactly one native quantity and its
 *   default is already the strongest output. `alter` is a word, not a panel.
 */

const HOLD_MS = 130;
const SWIPE_PX = 44;

export default function Browser() {
  const [i, setI] = useState(0);
  const [holding, setHolding] = useState(false);
  const [alter, setAlter] = useState(false);
  const [values, setValues] = useState<number[]>(() => ENGINES.map((e) => e.variable.value));
  const [stats, setStats] = useState({ fps: 0, ms: 0, cells: 0, layers: 0 });
  const [chrome, setChrome] = useState(true);

  // ECHO rescue candidates are swapped in by URL for the bench only. The rail
  // stays six long; nothing about the navigation changes.
  const [echoVariant, setEchoVariant] = useState<string | null>(null);
  const [clip, setClip] = useState("/lab/cctv.mp4");
  const base = ENGINES[i];
  const engine = echoVariant && base.id === "echo" && ECHO_VARIANTS[echoVariant]
    ? { ...base, id: `echo-${echoVariant}`, layers: ECHO_VARIANTS[echoVariant] }
    : base;
  const videoRef = useRef<HTMLVideoElement>(null);

  const go = useCallback((d: number) => {
    setI((v) => (v + d + ENGINES.length) % ENGINES.length);
    setAlter(false);
  }, []);

  const nudge = useCallback((d: number) => {
    setValues((vs) => {
      const next = [...vs];
      const v = ENGINES[i].variable;
      next[i] = Math.min(v.max, Math.max(v.min, +(next[i] + d * v.step).toFixed(4)));
      return next;
    });
  }, [i]);

  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const n = Number(q.get("e"));
    if (n >= 1 && n <= ENGINES.length) setI(n - 1);
    if (q.get("bare") === "1") setChrome(false);
    if (q.get("hold") === "1") setHolding(true);
    const ev = q.get("echo");
    if (ev && ECHO_VARIANTS[ev]) setEchoVariant(ev);
    // Bench only. The production clip is the street; this exists to test
    // whether a treatment's weakness is its own or the footage's.
    const clip = q.get("clip");
    if (clip && /^[a-z-]+$/.test(clip)) setClip(`/lab/${clip}.mp4`);
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") go(1);
      else if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "ArrowUp") { e.preventDefault(); nudge(1); }
      else if (e.key === "ArrowDown") { e.preventDefault(); nudge(-1); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [go, nudge]);

  // Autoplay does not start in a document that reports itself hidden, and a
  // paused decoder renders every field black.
  useEffect(() => {
    const t = setInterval(() => {
      const v = videoRef.current;
      if (v && v.readyState >= 2 && v.paused) v.play().catch(() => {});
    }, 400);
    return () => clearInterval(t);
  }, []);

  const g = useRef({ x: 0, y: 0, id: -1, timer: 0, moved: false, held: false });

  const onDown = (e: React.PointerEvent) => {
    const s = g.current;
    s.x = e.clientX; s.y = e.clientY; s.id = e.pointerId; s.moved = false; s.held = false;
    window.clearTimeout(s.timer);
    s.timer = window.setTimeout(() => { if (!s.moved) { s.held = true; setHolding(true); } }, HOLD_MS);
  };
  const onMove = (e: React.PointerEvent) => {
    const s = g.current;
    if (s.id !== e.pointerId) return;
    if (Math.abs(e.clientX - s.x) > 10 || Math.abs(e.clientY - s.y) > 10) {
      s.moved = true;
      window.clearTimeout(s.timer);
    }
  };
  const onUp = (e: React.PointerEvent) => {
    const s = g.current;
    if (s.id !== e.pointerId) return;
    window.clearTimeout(s.timer);
    const dx = e.clientX - s.x;
    const dy = e.clientY - s.y;
    if (s.held) setHolding(false);
    else if (Math.abs(dx) > SWIPE_PX && Math.abs(dx) > Math.abs(dy)) go(dx < 0 ? 1 : -1);
    s.id = -1; s.held = false;
  };

  const v = engine.variable;
  const value = values[i];

  return (
    <main style={S.page}>
      <div style={S.stage}>
        <header style={{ ...S.header, opacity: chrome ? 1 : 0 }}>
          <div style={S.topRow}>
            <span style={S.index}>
              {String(i + 1).padStart(2, "0")} <span style={{ color: "#3a3a37" }}>/</span> {String(ENGINES.length).padStart(2, "0")}
            </span>
            <div style={S.actions}>
              <span style={S.hint}>hold for original</span>
              <button
                onClick={() => setAlter((a) => !a)}
                style={{ ...S.action, color: alter ? "#f0f0ec" : "#6d6d67" }}
                aria-pressed={alter}
              >
                alter
              </button>
            </div>
          </div>

          <h1 style={S.name}>{engine.name}</h1>
          <p style={S.line}>{engine.line}</p>

          {alter && (
            <div style={S.alter}>
              <label htmlFor="alter-range" style={S.alterLabel}>
                {v.label}
              </label>
              <input
                id="alter-range"
                type="range"
                min={v.min}
                max={v.max}
                step={v.step}
                value={value}
                onChange={(e) => {
                  const nv = Number(e.target.value);
                  setValues((vs) => { const n = [...vs]; n[i] = nv; return n; });
                }}
                style={S.range}
              />
              <span style={S.alterValue}>{v.unit(value)}</span>
            </div>
          )}
        </header>

        <div
          style={S.frame}
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={onUp}
          onPointerCancel={onUp}
          onContextMenu={(e) => e.preventDefault()}
        >
          {/*
            The source lives in the layout rather than in a 1px decoy: a
            detached <video> is not reliably decoded, and this element is both
            the fields' frame provider and the thing revealed on hold.
          */}
          <video
            key={clip}
            ref={videoRef}
            src={clip}
            muted
            loop
            playsInline
            autoPlay
            preload="auto"
            aria-hidden="true"
            style={{ ...S.video, opacity: holding ? 1 : 0 }}
          />
          <div style={{ position: "absolute", inset: 0, opacity: holding ? 0 : 1 }}>
            {/* Keyed on the engine so a change is a cut, not a cross-fade. */}
            <LayerStack
              key={engine.id}
              engine={engine}
              video={() => videoRef.current}
              value={value}
              onStats={setStats}
            />
          </div>
        </div>

        {chrome && (
          <p style={S.stats}>
            {stats.layers} layers &middot; {stats.cells} cells &middot; {stats.ms}ms &middot; {stats.fps}fps
          </p>
        )}
      </div>
    </main>
  );
}

const MONO = '"IBM Plex Mono", ui-monospace, monospace';
const SANS = 'var(--font-grotesk), system-ui, sans-serif';

const S: Record<string, React.CSSProperties> = {
  page: {
    minHeight: "100dvh", background: "#000", display: "flex",
    alignItems: "flex-start", justifyContent: "center",
  },
  stage: {
    position: "relative", width: "min(100vw, 430px)", height: "100dvh", maxHeight: 932,
    background: "#000", overflow: "hidden", display: "flex", flexDirection: "column",
    paddingTop: "env(safe-area-inset-top)",
    userSelect: "none", WebkitUserSelect: "none",
  },
  header: { padding: "20px 22px 16px", flex: "0 0 auto" },
  topRow: { display: "flex", justifyContent: "space-between", alignItems: "baseline" },
  index: { font: `400 10px/1 ${MONO}`, letterSpacing: "0.24em", color: "#f0f0ec" },
  actions: { display: "flex", gap: 16, alignItems: "baseline" },
  hint: { font: `400 11px/1 ${SANS}`, color: "#4e4e4a" },
  action: {
    background: "none", border: 0, padding: 0, cursor: "pointer",
    font: `400 11px/1 ${SANS}`, textDecoration: "underline", textUnderlineOffset: 3,
  },
  name: {
    margin: "18px 0 0", font: `500 30px/1 ${MONO}`,
    letterSpacing: "0.02em", color: "#f0f0ec",
  },
  line: {
    margin: "9px 0 0", font: `400 15px/1.4 ${SANS}`,
    color: "#8d8d86", maxWidth: "30ch",
  },
  alter: { display: "flex", alignItems: "center", gap: 12, marginTop: 16 },
  alterLabel: { font: `400 10px/1 ${MONO}`, letterSpacing: "0.2em", textTransform: "uppercase", color: "#6d6d67", flex: "0 0 auto" },
  range: { flex: "1 1 auto", accentColor: "#f0f0ec", height: 2, minWidth: 0 },
  alterValue: { font: `400 11px/1 ${MONO}`, color: "#f0f0ec", flex: "0 0 auto", fontVariantNumeric: "tabular-nums" },
  frame: { position: "relative", flex: "1 1 auto", background: "#000", overflow: "hidden", touchAction: "pan-y" },
  video: {
    position: "absolute", inset: 0, width: "100%", height: "100%",
    objectFit: "cover", pointerEvents: "none",
  },
  stats: {
    position: "absolute", left: 22, bottom: 10, margin: 0,
    font: `400 9px/1 ${MONO}`, letterSpacing: "0.2em", color: "#2e2e2c",
  },
};
