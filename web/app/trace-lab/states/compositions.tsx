"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { Compositor } from "@/lib/tracefield/compositor";
import type { MediaSource, PortraitSource } from "@/lib/tracefield";
import {
  MEDIA_RAMP, MEDIA_RAMP_SHORT, TRACE_RAMP, TRACE_RAMP_EDGE, RESIDUE_RAMP,
} from "@/lib/tracefield";
import { Field } from "./field";

/**
 * The seven signature states, transcribed from Claude Design TURN 4.
 *
 * Every number here is the design's number. The compositions are authored
 * individually and share nothing but the field primitive, because their
 * disagreement in scale, position and density IS the art direction — a generic
 * layout component would average exactly the quality being aimed for.
 *
 * Geometry is in design pixels on a 390x844 stage.
 */

/* --------------------------------------------------------------- shared --- */

const MONO = "var(--font-mono), ui-monospace, monospace";
const HUMAN = "var(--font-human), Georgia, serif";

/** Machine marks. Mono, wide tracking, never a badge. */
function Mark({
  left, top, size = 7, tracking = "0.34em", color = "#54544e", children, rotate,
}: {
  left: number; top: number; size?: number; tracking?: string;
  color?: string; children: React.ReactNode; rotate?: boolean;
}) {
  return (
    <div
      style={{
        position: "absolute", left, top,
        font: `400 ${size}px/1 ${MONO}`,
        letterSpacing: tracking, color,
        ...(rotate
          ? { transform: "rotate(90deg)", transformOrigin: "left top", whiteSpace: "nowrap" as const }
          : null),
      }}
    >
      {children}
    </div>
  );
}

/** The human voice. Newsreader, sparing. */
function Human({
  left, top, size, children,
}: { left: number; top: number; size: number; children: React.ReactNode }) {
  return (
    <div
      style={{
        position: "absolute", left, top,
        font: `400 ${size}px/1.06 ${HUMAN}`,
        color: "#f0f0ec",
      }}
    >
      {children}
    </div>
  );
}

/* ------------------------------------------------------ 02 · OBSERVED ----- */
/** 4B AFTER — "you have to find him". */
export function Observed() {
  return (
    <>
      <Field
        clip="crossing-wide" ramp="residue" cell={6} freeze={1000}
        zoom={1.35} fx={0.42} fy={0.46} floor={0.28} gamma={1.95} edge={0.44}
        rect={{ left: 30, top: 92, width: 126, height: 74 }} color="#7a7a75"
      />
      <Field
        clip="cctv" ramp="media" cell={7} freeze={1000}
        zoom={2.8} fx={0.52} fy={0.24} floor={0.125} gamma={1.42} edge={0.24}
        rect={{ left: 202, top: 552, width: 236, height: 340 }}
      />
      <Mark left={30} top={326}>ACQUIRING</Mark>
      <Mark left={30} top={348} color="#3f3f3a">T+00.4</Mark>
    </>
  );
}

/* ---------------------------------------------------- 04 · AFTERIMAGE ----- */
/** 4C AFTER — memory occupies the space he left. Three ages, three scales. */
export function Afterimage() {
  return (
    <>
      <Field
        clip="cctv" ramp="residue" cell={6} freeze={1000}
        zoom={1.25} fx={0.5} fy={0.34} floor={0.335} gamma={2.05} edge={0.5}
        rect={{ left: 262, top: 648, width: 196, height: 268 }} color="#63635f"
      />
      <Field
        clip="cctv" ramp="trace" cell={7} freeze={1000}
        zoom={1.55} fx={0.5} fy={0.28} floor={0.195} gamma={1.75} edge={0.34}
        rect={{ left: 204, top: 104, width: 216, height: 358 }} color="#a8a8a3"
      />
      <Field
        clip="cctv" ramp="media" cell={7} freeze={1000}
        zoom={1.95} fx={0.5} fy={0.3} floor={0.085} gamma={1.4} edge={0.24}
        rect={{ left: -54, top: 290, width: 334, height: 554 }}
      />
      <Mark left={24} top={120} color="#3f3f3a">T+02.4</Mark>
    </>
  );
}

/* -------------------------------------------------- 06 · EMPTY CAMERA ----- */
/** 4H — no human text. The distance between the two fragments is the image. */
export function EmptyCamera() {
  return (
    <>
      <Field
        clip="street-far" ramp="residue" cell={6} freeze={1000}
        zoom={1.5} fx={0.56} fy={0.48} floor={0.37} gamma={2.3} edge={0.55}
        rect={{ left: 334, top: 112, width: 56, height: 212 }} color="#4a4a46"
      />
      <Field
        clip="cctv" ramp="residue" cell={6} freeze={1000}
        zoom={1.5} fx={0.5} fy={0.32} floor={0.325} gamma={2.05} edge={0.5}
        rect={{ left: 18, top: 686, width: 88, height: 118 }} color="#6b6b67"
      />
      <Mark left={376} top={344} color="#3f3f3a" rotate>CAM 12 · T+05.2</Mark>
    </>
  );
}

/* --------------------------------------------- 08 · TEMPORAL COMPOSITION -- */
/**
 * 4D AFTER — three scales that do not agree.
 *
 * `bodyFreeze` exists only so the source time of the dominant body can be
 * swept without touching geometry, crop, tone or the other two fragments. The
 * design authored 1000ms, which on this clip lands mid-crowd and fills the
 * dominant field with an unreadable slab. The intent is one readable body, so
 * the moment was chosen by looking rather than by trusting the number: swept
 * across 1800/2100/2400/5600/5900/6200ms with everything else held constant.
 *
 * 1800ms is the only frame in which a single upright figure reads immediately —
 * legs and torso intact, descending through the field, with the negative space
 * that lets the small past head and the old residue stay legible against it.
 * 2100 and 2400 flatten into horizontal bands; 5600 and 5900 are crowd slabs at
 * 4.7k and 4.1k ink; 6200 is an abstract mass. Locked at 1800.
 */
export const LOCKED_BODY_FREEZE = 1800;

export function Temporal({ bodyFreeze = LOCKED_BODY_FREEZE }: { bodyFreeze?: number } = {}) {
  return (
    <>
      <Field
        clip="crossing-high" ramp="media-short" cell={6} freeze={1000}
        zoom={2.4} fx={0.46} fy={0.32} floor={0.2} gamma={1.7} edge={0.34}
        rect={{ left: 24, top: 84, width: 82, height: 104 }} color="#cfcfca"
      />
      <Field
        clip="cctv" ramp="media" cell={7} freeze={bodyFreeze}
        zoom={2.35} fx={0.5} fy={0.3} floor={0.075} gamma={1.4} edge={0.22}
        rect={{ left: 116, top: 258, width: 366, height: 600 }}
      />
      <Field
        clip="cctv" ramp="residue" cell={6} freeze={1000}
        zoom={1.6} fx={0.5} fy={0.36} floor={0.24} gamma={1.9} edge={0.5}
        rect={{ left: 12, top: 772, width: 48, height: 56 }} color="#4e4e4a"
      />
      <Mark left={12} top={700} color="#3f3f3a">2.4S</Mark>
    </>
  );
}

/* ----------------------------------------------------------- 09 · FACE --- */
/** 4E AFTER — 114% viewport width, nothing else. */
export function Face() {
  return (
    <Field
      clip="portrait" src="media" ramp="media" cell={7} freeze={1200}
      fit="contain" zoom={1.62} fx={0.43} fy={0.33}
      floor={0.315} gamma={1.35} edge={0.24}
      rect={{ left: -28, top: 128, width: 446, height: 566 }}
    />
  );
}

/* -------------------------------------------------- 11 · HUMAN / MACHINE -- */
/**
 * 4F — registered by construction.
 *
 * Both halves are the SAME 390x502 plate. The left shows it optically, the
 * right shows the derived field, and the right's inner box is pushed left by
 * exactly the divider position so the two describe the same pixels. Nothing is
 * positioned independently, so nothing can drift: moving the divider changes
 * two widths and one offset, never a registration.
 */
const PLATE = { top: 150, width: 390, height: 502, clipHeight: 504 };

export function HumanMachine() {
  const [x, setX] = useState(195);
  const stageRef = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  const move = useCallback((clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const next = clientX - r.left;
    setX(Math.max(0, Math.min(PLATE.width, next)));
  }, []);

  useEffect(() => {
    const up = () => { dragging.current = false; };
    const mv = (e: PointerEvent) => { if (dragging.current) move(e.clientX); };
    window.addEventListener("pointermove", mv);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
    return () => {
      window.removeEventListener("pointermove", mv);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
  }, [move]);

  return (
    <div
      ref={stageRef}
      style={{ position: "absolute", inset: 0, touchAction: "none", userSelect: "none" }}
      onPointerDown={(e) => { dragging.current = true; move(e.clientX); }}
    >
      {/* optical */}
      <div style={{
        position: "absolute", left: 0, top: PLATE.top,
        width: x, height: PLATE.clipHeight, overflow: "hidden",
      }}>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src="/lab/still-portrait.jpg" alt=""
          style={{
            position: "absolute", left: 0, top: 0,
            width: PLATE.width, height: PLATE.height,
            // Tailwind preflight sets `img { max-width: 100% }`, which clamped
            // this 390px plate to the 195px clip window and shrank the optical
            // half — breaking the registration the whole state depends on.
            maxWidth: "none",
            objectFit: "contain", filter: "grayscale(1) contrast(1.06)",
          }}
        />
      </div>

      {/* derived — same plate, offset by the divider so it stays registered */}
      <div style={{
        position: "absolute", left: x, top: PLATE.top,
        width: PLATE.width - x, height: PLATE.clipHeight, overflow: "hidden",
      }}>
        <Field
          clip="portrait" src="portrait" ramp="media" cell={7}
          fit="contain" zoom={1} fy={0.5} lc={0.4} gamma={1.05} subjectFloor={0.1}
          live
          rect={{ left: -x, top: 0, width: PLATE.width, height: PLATE.height }}
        />
      </div>

      <div
        role="slider"
        aria-label="Compare the recorded image with what the machine derived"
        aria-valuemin={0}
        aria-valuemax={PLATE.width}
        aria-valuenow={Math.round(x)}
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") setX((v) => Math.max(0, v - 12));
          if (e.key === "ArrowRight") setX((v) => Math.min(PLATE.width, v + 12));
        }}
        style={{
          position: "absolute", left: x, top: PLATE.top,
          width: 1, height: PLATE.clipHeight, background: "#f0f0ec", cursor: "ew-resize",
        }}
      />

      <Human left={24} top={700} size={31}>one of these<br />is kept.</Human>
    </div>
  );
}

/* -------------------------------------------------------- 15 · DESTROY --- */

const RESIDUE_CHARS = [";", ":", ".", "·", " "];
/** Stable per-letter threshold, so a word does not dissolve evenly. */
function letterThreshold(i: number, n: number) {
  const h = Math.sin(i * 12.9898 + n * 78.233) * 43758.5453;
  return 0.12 + (h - Math.floor(h)) * 0.72;
}
function decayWord(src: string, p: number) {
  let out = "";
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (ch === " ") { out += " "; continue; }
    const t = letterThreshold(i, src.length);
    if (p < t) { out += ch; continue; }
    const k = Math.min(
      RESIDUE_CHARS.length - 1,
      Math.floor(((p - t) / Math.max(1e-4, 1 - t)) * RESIDUE_CHARS.length)
    );
    out += RESIDUE_CHARS[k];
  }
  return out;
}

const HOLD_MS = 3200;
const WORD = "aftertrace";

/**
 * 4G — the representation is the control.
 *
 * Holding degrades the actual field through the production engine: ramp,
 * half-life, diffusion, gamma, gain and floor all move together, so what
 * disappears is detail first and mass last. There is no meter, because a
 * percentage is a progress bar by another name; the only honest feedback is
 * the picture coming apart in your hand.
 */
export function Destroy() {
  const comp = useRef<Compositor | null>(null);
  const source = useRef<MediaSource | PortraitSource | null>(null);
  const base = useRef<{ gamma: number; floor: number } | null>(null);
  const timer = useRef(0);
  const t0 = useRef(0);
  // The hold writes to the DOM directly.
  //
  // Driving it through React state meant four setState calls every 33ms — about
  // 120 re-renders a second while the field was also re-deriving — and that
  // produced nine frames over 100ms during a single 3.2s hold, worst 224ms. The
  // values here are per-frame animation, not application state, so they belong
  // on the nodes rather than in the tree.
  const wordRef = useRef<HTMLDivElement>(null);
  const labelRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<HTMLDivElement>(null);
  const fieldWrapRef = useRef<HTMLDivElement>(null);
  const [done, setDone] = useState(false);

  const reset = useCallback(() => {
    window.clearInterval(timer.current);
    timer.current = 0;
    const c = comp.current, s = source.current, b = base.current;
    if (c && s && b) {
      c.ramp = MEDIA_RAMP;
      c.historyMs = 0;
      c.historyDiffusion = 0;
      s.configure({ gamma: b.gamma, gain: 1, floor: b.floor } as never);
      c.start();
    }
    if (wordRef.current) {
      wordRef.current.textContent = WORD;
      wordRef.current.style.font = `400 34px/1 ${HUMAN}`;
      wordRef.current.style.letterSpacing = "";
      wordRef.current.style.opacity = "1";
    }
    if (labelRef.current) labelRef.current.textContent = "HOLD TO DESTROY";
    if (sceneRef.current) sceneRef.current.style.opacity = "1";
  }, []);

  const apply = useCallback((p: number) => {
    const c = comp.current, s = source.current, b = base.current;
    if (!c || !s || !b) return;
    // Detail, then features, then structure, then mass, then isolated evidence.
    c.ramp =
      p < 0.2 ? MEDIA_RAMP
      : p < 0.4 ? MEDIA_RAMP_SHORT
      : p < 0.6 ? TRACE_RAMP
      : p < 0.82 ? TRACE_RAMP_EDGE
      : RESIDUE_RAMP;
    // A long half-life would make memory RESIST deletion — ink held flat while
    // only glyph weight dropped. Short, so decay can actually remove mass.
    c.historyMs = 200 + p * 700;
    c.historyDiffusion = p * 0.6;
    s.configure({
      gamma: b.gamma + p * 1.1,
      gain: 1 - p * 0.35,
      floor: b.floor + p * 0.5,
    } as never);

    const w = wordRef.current;
    if (w) {
      w.textContent = decayWord(WORD, p);
      // Past halfway the word is no longer the human's, so it takes the
      // machine's face and its grid.
      if (p > 0.42) {
        w.style.font = `400 34px/1 ${MONO}`;
        w.style.letterSpacing = "0.18em";
      }
      w.style.opacity = String(1 - p * 0.55);
    }
    if (p > 0.05 && labelRef.current) labelRef.current.textContent = "";
    if (sceneRef.current) sceneRef.current.style.opacity = String(1 - p * 0.18);
  }, []);

  const complete = useCallback(() => {
    window.clearInterval(timer.current);
    timer.current = 0;
    comp.current?.stop();
    setDone(true);
    if (sceneRef.current) sceneRef.current.style.opacity = "1";
    if (fieldWrapRef.current) fieldWrapRef.current.style.opacity = "0";
    if (wordRef.current) wordRef.current.style.opacity = "0";
    // NOTE: the design shows "SERVER COPY DESTROYED" the moment the animation
    // completes. Production must not: a finished animation is not a verified
    // deletion. The label stays empty until the backend confirms removal, and
    // this isolated state has no uploaded record to delete, so it never fires
    // here. Wiring it to the real lifecycle endpoint is the integration step.
    if (labelRef.current) labelRef.current.textContent = "";
  }, []);

  const start = useCallback(() => {
    if (done || timer.current) return;
    t0.current = performance.now();
    // Interval, not rAF: rAF is suspended in an inactive frame, which left the
    // hold silently doing nothing.
    timer.current = window.setInterval(() => {
      const p = Math.min(1, (performance.now() - t0.current) / HOLD_MS);
      apply(p);
      if (p >= 1) complete();
    }, 33);
  }, [apply, complete, done]);

  const cancel = useCallback(() => {
    if (done || !timer.current) return;
    reset();
  }, [done, reset]);

  useEffect(() => () => window.clearInterval(timer.current), []);

  return (
    <div
      ref={sceneRef}
      style={{ position: "absolute", inset: 0, touchAction: "none", userSelect: "none" }}
      onPointerDown={start}
      onPointerUp={cancel}
      onPointerCancel={cancel}
      onPointerLeave={cancel}
    >
      <div ref={fieldWrapRef}>
        <Field
          clip="portrait" src="media" ramp="media" cell={7}
          fit="contain" zoom={1.7} fx={0.46} fy={0.34}
          floor={0.275} gamma={1.5} edge={0.24} live
          rect={{ left: 0, top: 146, width: 390, height: 512 }}
          onReady={(c, s) => {
            comp.current = c;
            source.current = s;
            base.current = { gamma: 1.5, floor: 0.275 };
          }}
        />
      </div>

      <div
        ref={wordRef}
        role="button"
        tabIndex={0}
        aria-label="Press and hold to destroy this representation"
        onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); start(); } }}
        onKeyUp={(e) => { if (e.key === "Enter" || e.key === " ") cancel(); }}
        style={{
          position: "absolute", left: 24, top: 706,
          font: `400 34px/1 ${HUMAN}`,
          color: "#f0f0ec",
          background: "none", border: "none", padding: 0, cursor: "pointer",
        }}
      >
        {WORD}
      </div>

      <div
        ref={labelRef}
        style={{
          position: "absolute", left: 24, top: 764,
          font: `400 7px/1 ${MONO}`, letterSpacing: "0.34em", color: "#54544e",
        }}
      >
        HOLD TO DESTROY
      </div>
    </div>
  );
}
