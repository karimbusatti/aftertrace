"use client";

import { useCallback, useEffect, useRef, useState } from "react";

/**
 * THE OPENING.
 *
 * A lens, drawn in characters, looking for you. Drag and it turns to follow;
 * tap and it comes apart, the pieces settle into the name, and the camera goes
 * through the name into the first perception, which has been reading the
 * footage underneath the whole time.
 *
 *   BOOT       A rule of `=` draws across the top: the name, the instrument's
 *              clock, and the line between them.
 *   LENS       A camera lens — rings, barrel, glass — ray-marched per cell and
 *              lit from one side, so the density ramp describes volume rather
 *              than texture. It wanders, then turns toward the visitor's finger.
 *   DISSOLVE   On the tap the lens loses its structure: characters swap for
 *              random ones from the same ramp and drop out.
 *   NAME       What is left settles into AFTERTRACE, engraved in rows of `=`.
 *   ZOOM       The camera accelerates into the thickest stroke of the name
 *              until one character fills the screen, and cuts.
 *   ENTER      The cover fades and the field is there.
 *
 * Everything is drawn into one canvas as rows of text — a few hundred
 * `fillText` calls a frame, cheap enough for a phone.
 */

/** Light → dense. Every glyph is plain ASCII, so the grid never shears. */
const RAMP = " .:-=+*%#0NM";
const NOISE = "=+<>!?I3958AO0N:;-/\\|*%#";
const NAME = "AFTERTRACE";

/** Timeline, in ms. */
const T = {
  lensIn: 500, lensInEnd: 1700,
  prompt: 1900,
  // after the tap
  dissolve: 0, dissolveEnd: 650,
  name: 380, nameEnd: 1350,
  hold: 1350, holdEnd: 1950,
  zoom: 1950, zoomEnd: 2750,
  fade: 2850, fadeEnd: 3300,
} as const;

/** The browser is told it may bring its chrome in at this point after the tap. */
const ENTER_AT = T.fade;

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const span = (t: number, a: number, b: number) => clamp01((t - a) / (b - a));
const easeInOut = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

function hash(a: number, b: number): number {
  let h = (a * 374761393 + b * 668265263) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}
const rand01 = (a: number, b: number) => (hash(a, b) & 0xffff) / 0xffff;

function cssVar(name: string, fallback: string): string {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function timecode(seconds: number, fps = 24): string {
  const f = Math.floor(seconds * fps);
  const p = (n: number) => String(n).padStart(2, "0");
  const s = Math.floor(f / fps);
  return `${p(Math.floor(s / 3600))}:${p(Math.floor(s / 60) % 60)}:${p(s % 60)}:${p(f % fps)}`;
}

// ── the lens, as a signed distance field ─────────────────────────────────
// Object space: the optical axis is +z, toward the viewer.

function torus(x: number, y: number, z: number, R: number, r: number): number {
  const q = Math.sqrt(x * x + y * y) - R;
  return Math.sqrt(q * q + z * z) - r;
}

/** Returns distance; writes the material of the nearest part into `mat[0]`. */
function lensSDF(x: number, y: number, z: number, mat: Int8Array): number {
  const rho = Math.sqrt(x * x + y * y);
  // Front ring, the widest: knurled metal.
  let d = torus(x, y, z, 0.86, 0.12); let m = 1;
  // Barrel behind it, so a tilted lens has a side.
  const barrel = Math.max(Math.abs(rho - 0.84) - 0.07, Math.abs(z + 0.34) - 0.3);
  if (barrel < d) { d = barrel; m = 2; }
  // Two inner rings, stepping back into the lens.
  const r2 = torus(x, y, z + 0.1, 0.64, 0.07);
  if (r2 < d) { d = r2; m = 2; }
  const r3 = torus(x, y, z + 0.2, 0.47, 0.055);
  if (r3 < d) { d = r3; m = 2; }
  // The glass: a dome, bounded by the innermost ring.
  const dz = z + 0.92;
  const glass = Math.max(Math.sqrt(x * x + y * y + dz * dz) - 1.0, rho - 0.46);
  if (glass < d) { d = glass; m = 3; }
  mat[0] = m;
  return d;
}

interface Props {
  width: number;
  height: number;
  /** Glyph size the field underneath uses; the opening draws a little finer. */
  cell: number;
  video: () => HTMLVideoElement | null;
  reducedMotion: boolean;
  onEnter: () => void;
  onDone: () => void;
}

export function Intro({ width, height, cell, video, reducedMotion, onEnter, onDone }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const clockRef = useRef<HTMLSpanElement>(null);
  const tapAt = useRef(0);
  const startRef = useRef(0);
  const pointer = useRef({ x: 0, y: 0, active: false, downX: 0, downY: 0, down: false });
  const [ready, setReady] = useState(false);
  const [leaving, setLeaving] = useState(false);
  const [touch, setTouch] = useState(true);
  // The rule draws first, before anything else is on screen.
  const [booted, setBooted] = useState(false);

  useEffect(() => {
    setTouch(!window.matchMedia("(hover: hover)").matches);
    const t = window.setTimeout(() => setBooted(true), 120);
    return () => window.clearTimeout(t);
  }, []);

  const enter = useCallback(() => {
    if (tapAt.current) return;
    tapAt.current = performance.now();
    setLeaving(true);
    if (reducedMotion) {
      onEnter();
      onDone();
      return;
    }
    window.setTimeout(onEnter, ENTER_AT);
    window.setTimeout(onDone, T.fadeEnd);
  }, [onEnter, onDone, reducedMotion]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " " || e.key === "ArrowRight") {
        e.preventDefault();
        enter();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [enter]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width < 2 || height < 2) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const d = Math.min(2, typeof devicePixelRatio === "number" ? devicePixelRatio : 1);
    canvas.width = Math.round(width * d);
    canvas.height = Math.round(height * d);

    const mono = cssVar("--font-mono", "ui-monospace, monospace");
    const sans = cssVar("--font-grotesk", "system-ui, sans-serif");

    // ── grids ───────────────────────────────────────────────────────────
    // Two of them. The lens wants glyphs small enough to carry shading; the
    // name wants them smaller still, so each letter is cut in a dozen or more
    // rows — at the lens's grain a letter is four rows tall and reads as a
    // row of dashes, not a word.
    const scale0 = Math.max(1, cell / 9);
    const makeGrid = (size: number) => {
      const fs = Math.max(3.5, Math.round(size * 2) / 2);
      const font = `${fs}px ${mono}`;
      ctx.font = font;
      const cw = ctx.measureText("0").width || fs * 0.6;
      const ch = Math.max(4, Math.round(fs * 1.2 * 2) / 2);
      const cols = Math.ceil(width / cw), rows = Math.ceil(height / ch);
      const N = cols * rows;
      const glyph = new Uint16Array(N), tone = new Uint8Array(N), seed = new Float32Array(N);
      for (let i = 0; i < N; i++) seed[i] = rand01(i, 977 + Math.round(fs * 10));
      const rowBuf: string[] = new Array(cols);
      const draw = (scale = 1, fx = 0, fy = 0) => {
        ctx.setTransform(d, 0, 0, d, 0, 0);
        if (scale !== 1) { ctx.translate(fx, fy); ctx.scale(scale, scale); ctx.translate(-fx, -fy); }
        ctx.font = font;
        ctx.textBaseline = "top";
        const vr0 = Math.max(0, Math.floor((fy - fy / scale) / ch) - 1);
        const vr1 = Math.min(rows - 1, Math.ceil((fy + (height - fy) / scale) / ch) + 1);
        for (let tn = 1; tn <= 3; tn++) {
          ctx.fillStyle = TONES[tn];
          for (let r = vr0; r <= vr1; r++) {
            let any = false;
            const base = r * cols;
            for (let c = 0; c < cols; c++) {
              const i = base + c;
              if (tone[i] === tn) { rowBuf[c] = String.fromCharCode(glyph[i]); any = true; }
              else rowBuf[c] = " ";
            }
            if (any) ctx.fillText(rowBuf.join(""), 0, r * ch + (ch - fs) / 2);
          }
        }
      };
      const clear = () => { glyph.fill(0); tone.fill(0); };
      return { fs, cw, ch, cols, rows, N, glyph, tone, seed, draw, clear };
    };
    const TONES = ["", "#5b5b55", "#aeaea7", "#f4f4f0"];
    const A = makeGrid(6.5 * scale0);                                  // the lens
    const B = makeGrid(Math.min(7, Math.max(4, width / 92)) * scale0 / Math.max(1, scale0 * 0.75)); // the name

    // ── the name, as a mask on the fine grid ────────────────────────────
    const stacked = width < height * 0.9;
    const lines = stacked ? ["AFTER", "TRACE"] : [NAME];
    const mask = new Uint8Array(B.N);
    const nameGlyph = new Uint16Array(B.N);
    {
      const off = document.createElement("canvas");
      off.width = B.cols;
      off.height = B.rows;
      const o = off.getContext("2d", { willReadFrequently: true })!;
      o.setTransform(1 / B.cw, 0, 0, 1 / B.ch, 0, 0);
      o.fillStyle = "#fff";
      o.textAlign = "center";
      o.textBaseline = "alphabetic";
      let size = 100;
      o.font = `700 ${size}px ${sans}`;
      const widest = Math.max(...lines.map((l) => o.measureText(l).width));
      size = Math.floor((size * width * (stacked ? 0.9 : 0.84)) / widest);
      o.font = `700 ${size}px ${sans}`;
      const leading = size * 0.86;
      const baseY = height * 0.47 - (leading * (lines.length - 1)) / 2 + size * 0.36;
      lines.forEach((l, k) => o.fillText(l, width / 2, baseY + k * leading));
      const px = o.getImageData(0, 0, B.cols, B.rows).data;
      for (let i = 0; i < B.N; i++) mask[i] = px[i * 4 + 3] > 110 ? 1 : 0;
      // Engraved in rows: `=` inside a stroke, `-` on its top edge and `_` on
      // its bottom, so the letters read as cut lines rather than solid blocks.
      const cols = B.cols, rows = B.rows;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const i = r * cols + c;
          if (!mask[i]) continue;
          const up = r > 0 && mask[i - cols];
          const dn = r < rows - 1 && mask[i + cols];
          nameGlyph[i] = (!up ? "-" : !dn ? "_" : "=").charCodeAt(0);
        }
      }
    }
    // The zoom target: the deepest point inside a stroke, so the camera goes
    // into a letter rather than through a gap and back out to black.
    let focusX = width / 2, focusY = height * 0.47;
    {
      const cols = B.cols, rows = B.rows;
      let best = -1;
      for (let r = 1; r < rows - 1; r++) {
        for (let c = 1; c < cols - 1; c++) {
          if (!mask[r * cols + c]) continue;
          let a = 0; while (c - a > 0 && mask[r * cols + c - a]) a++;
          let b = 0; while (c + b < cols && mask[r * cols + c + b]) b++;
          let u = 0; while (r - u > 0 && mask[(r - u) * cols + c]) u++;
          let v = 0; while (r + v < rows && mask[(r + v) * cols + c]) v++;
          const depth = Math.min(Math.min(a, b) * B.cw, Math.min(u, v) * B.ch);
          const score = depth - Math.abs(c - cols / 2) * B.cw * 0.02;
          if (score > best) { best = score; focusX = (c + 0.5) * B.cw; focusY = (r + 0.5) * B.ch; }
        }
      }
    }

    // ── the lens, per frame ─────────────────────────────────────────────
    const cx = width / 2, cy = height * 0.45;
    const S = Math.min(width * 0.5, height * 0.36);   // px per world unit
    const camZ = 3.4, focal = 3.4;                    // a long lens: little distortion
    const L = (() => { const l = [-0.55, 0.6, 0.58]; const n = Math.hypot(l[0], l[1], l[2]); return l.map((v) => v / n); })();
    const mat = new Int8Array(1);
    // Rest at three quarters, so the barrel shows and the lens has a side.
    const REST_YAW = -0.62, REST_PITCH = 0.3;
    const gaze = { yaw: REST_YAW, pitch: REST_PITCH };

    const renderLens = (t: number, reveal: number) => {
      const { cw, ch, cols, rows, glyph, tone, seed } = A;
      const p = pointer.current;
      let ty: number, tp: number;
      if (p.active) {
        // It turns to look at the visitor: its axis points at the finger.
        ty = Math.max(-0.95, Math.min(0.95, ((p.x - cx) / width) * 2.0));
        tp = Math.max(-0.75, Math.min(0.75, ((p.y - cy) / height) * 1.7));
      } else {
        ty = REST_YAW + 0.38 * Math.sin(t * 0.00029) + 0.12 * Math.sin(t * 0.00083);
        tp = REST_PITCH + 0.16 * Math.sin(t * 0.00021 + 1.1);
      }
      const k = reducedMotion ? 1 : p.active ? 0.14 : 0.035;
      gaze.yaw += (ty - gaze.yaw) * k;
      gaze.pitch += (tp - gaze.pitch) * k;
      const spin = reducedMotion ? 0 : t * 0.0009;

      const cyw = Math.cos(gaze.yaw), syw = Math.sin(gaze.yaw);
      const cp = Math.cos(gaze.pitch), sp = Math.sin(gaze.pitch);
      const toObj = (x: number, y: number, z: number, out: number[]) => {
        const x1 = cyw * x - syw * z, z1 = syw * x + cyw * z;
        out[0] = x1; out[1] = cp * y + sp * z1; out[2] = -sp * y + cp * z1;
      };
      const toWorld = (x: number, y: number, z: number, out: number[]) => {
        const y1 = cp * y - sp * z, z1 = sp * y + cp * z;
        out[0] = cyw * x + syw * z1; out[1] = y1; out[2] = -syw * x + cyw * z1;
      };

      const ro = [0, 0, 0], rd = [0, 0, 0], q = [0, 0, 0], n = [0, 0, 0];
      const r0 = Math.max(0, Math.floor((cy - 1.35 * S) / ch));
      const r1 = Math.min(rows - 1, Math.ceil((cy + 1.35 * S) / ch));
      const c0 = Math.max(0, Math.floor((cx - 1.35 * S) / cw));
      const c1 = Math.min(cols - 1, Math.ceil((cx + 1.35 * S) / cw));
      toObj(0, 0, camZ, ro);

      for (let r = r0; r <= r1; r++) {
        for (let c = c0; c <= c1; c++) {
          const i = r * cols + c;
          if (seed[i] > reveal) continue;                // it arrives cell by cell
          const sx = ((c + 0.5) * cw - cx) / S;
          const sy = -((r + 0.5) * ch - cy) / S;
          if (sx * sx + sy * sy > 1.7) continue;
          const len = Math.hypot(sx, sy, focal);
          toObj(sx / len, sy / len, -focal / len, rd);
          let dist = camZ - 1.4, hit = false;
          for (let s = 0; s < 44; s++) {
            const x = ro[0] + rd[0] * dist, y = ro[1] + rd[1] * dist, z = ro[2] + rd[2] * dist;
            const h = lensSDF(x, y, z, mat);
            if (h < 0.002) { hit = true; q[0] = x; q[1] = y; q[2] = z; break; }
            dist += h;
            if (dist > camZ + 1.8) break;
          }
          if (!hit) continue;
          lensSDF(q[0], q[1], q[2], mat);
          const m = mat[0];
          const e = 0.003;
          const nx = lensSDF(q[0] + e, q[1], q[2], mat) - lensSDF(q[0] - e, q[1], q[2], mat);
          const ny = lensSDF(q[0], q[1] + e, q[2], mat) - lensSDF(q[0], q[1] - e, q[2], mat);
          const nz = lensSDF(q[0], q[1], q[2] + e, mat) - lensSDF(q[0], q[1], q[2] - e, mat);
          const nl = Math.hypot(nx, ny, nz) || 1;
          toWorld(nx / nl, ny / nl, nz / nl, n);
          const lam = Math.max(0, n[0] * L[0] + n[1] * L[1] + n[2] * L[2]);
          const rdot = 2 * n[2];
          const rx = rdot * n[0], ry = rdot * n[1], rz = rdot * n[2] - 1;
          const rl = Math.max(0, rx * L[0] + ry * L[1] + rz * L[2]);
          const spec = Math.pow(rl, 18);

          let I: number;
          if (m === 3) {
            // Glass: nearly black, carrying only what it reflects — a hard
            // highlight, a soft window, and coatings that turn with the lens.
            const rho = Math.hypot(q[0], q[1]);
            const coat = Math.max(0, Math.sin(rho * 30 - spin * 2.4)) * 0.2 * (0.4 + 0.6 * rho / 0.46);
            const window_ = Math.pow(rl, 4) * 0.35;
            I = coat + window_ + spec * 1.6;
          } else {
            // Metal, lit hard from one side. The front ring is knurled, which
            // is what makes the spin visible: the ridges travel round it.
            let knurl = 1;
            if (m === 1) {
              const a = Math.atan2(q[1], q[0]);
              knurl = 0.5 + 0.5 * Math.sin(a * 36 + spin * 4);
            }
            I = (0.02 + 0.98 * Math.pow(lam, 1.25)) * (0.6 + 0.4 * knurl) + spec * 0.8;
          }
          // Below this there is no glyph at all. Empty cells are what give the
          // object a silhouette and its darks somewhere to be.
          if (I < 0.07) continue;
          I = clamp01(I);
          const gi = Math.min(RAMP.length - 1, Math.max(1, Math.round(Math.pow(I, 0.8) * (RAMP.length - 1))));
          glyph[i] = RAMP.charCodeAt(gi);
          tone[i] = I > 0.6 ? 3 : I > 0.25 ? 2 : 1;
        }
      }
    };

    if (!startRef.current) {
      startRef.current = performance.now();
      canvas.dataset.start = String(Math.round(startRef.current));
    }
    const start = startRef.current;
    let raf = 0;

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      // Review only: freeze the take at a moment, before or after the tap.
      const w = window as unknown as { __introT?: number; __introTap?: number };
      const t = typeof w.__introT === "number" ? w.__introT : now - start;
      const sinceTap = typeof w.__introTap === "number"
        ? w.__introTap
        : tapAt.current ? now - tapAt.current : -1;

      const v = video();
      if (clockRef.current && v) clockRef.current.textContent = timecode(v.currentTime || 0);

      ctx.setTransform(d, 0, 0, d, 0, 0);
      ctx.fillStyle = "#050505";
      ctx.fillRect(0, 0, width, height);
      A.clear();
      B.clear();

      if (sinceTap < 0 || reducedMotion) {
        // ── LENS ──────────────────────────────────────────────────────
        renderLens(t, reducedMotion ? 1 : easeInOut(span(t, T.lensIn, T.lensInEnd)));
        A.draw();
        canvas.style.opacity = "1";
        return;
      }

      const ts = sinceTap;
      if (ts < T.hold) {
        // ── DISSOLVE + NAME ───────────────────────────────────────────
        const dis = span(ts, T.dissolve, T.dissolveEnd);
        const nm = easeInOut(span(ts, T.name, T.nameEnd));
        const tick = Math.floor(ts / 50);
        if (dis < 1) {
          renderLens(t, 1);
          for (let i = 0; i < A.N; i++) {
            if (!A.tone[i]) continue;
            if (A.seed[i] < dis * 1.15) { A.tone[i] = 0; continue; }
            if (rand01(i, tick) < dis) {
              A.glyph[i] = NOISE.charCodeAt(hash(i, tick) % NOISE.length);
              A.tone[i] = 1 + (hash(tick, i) % 2);
            }
          }
          A.draw();
        }
        for (let i = 0; i < B.N; i++) {
          if (!mask[i]) continue;
          if (B.seed[i] < nm) {
            B.glyph[i] = nameGlyph[i];
            B.tone[i] = 3;
          } else if (nm > 0 && rand01(i, tick + 7) < 0.3 + nm * 0.45) {
            B.glyph[i] = NOISE.charCodeAt(hash(tick, i + 3) % NOISE.length);
            B.tone[i] = 2;
          }
        }
        B.draw();
        canvas.style.opacity = "1";
        return;
      }

      // The name, resolved.
      for (let i = 0; i < B.N; i++) {
        if (mask[i]) { B.glyph[i] = nameGlyph[i]; B.tone[i] = 3; }
      }

      if (ts < T.zoom) {
        // ── HOLD ──────────────────────────────────────────────────────
        B.draw(1 + 0.045 * easeInOut(span(ts, T.hold, T.holdEnd)), focusX, focusY);
        canvas.style.opacity = "1";
        return;
      }
      if (ts < T.zoomEnd) {
        // ── ZOOM ──────────────────────────────────────────────────────
        // Exponential in scale reads as constant speed; raising the time to
        // a power makes it accelerate, so it reads as falling into the letter.
        const z = span(ts, T.zoom, T.zoomEnd);
        B.draw(1.045 * Math.exp(Math.log(140) * Math.pow(z, 2.1)), focusX, focusY);
        canvas.style.opacity = "1";
        return;
      }
      // ── BLACK, then the cover lifts off the field ─────────────────────
      const f = span(ts, T.fade, T.fadeEnd);
      canvas.style.opacity = String(1 - easeInOut(f));
      if (f >= 1 && typeof w.__introTap !== "number") cancelAnimationFrame(raf);
    };
    raf = requestAnimationFrame(frame);

    const toReady = window.setTimeout(
      () => setReady(true),
      reducedMotion ? 0 : Math.max(0, T.prompt - (performance.now() - start))
    );
    return () => {
      cancelAnimationFrame(raf);
      window.clearTimeout(toReady);
    };
  }, [width, height, cell, reducedMotion, video]);

  // ── the visitor's finger ────────────────────────────────────────────────
  const local = (e: React.PointerEvent) => {
    const r = rootRef.current?.getBoundingClientRect();
    return { x: e.clientX - (r?.left ?? 0), y: e.clientY - (r?.top ?? 0) };
  };
  const onMove = (e: React.PointerEvent) => {
    const p = pointer.current;
    const { x, y } = local(e);
    p.x = x; p.y = y;
    // A mouse is always somewhere; a finger only while it is down.
    p.active = e.pointerType === "mouse" || p.down;
  };
  const onDown = (e: React.PointerEvent) => {
    const p = pointer.current;
    const { x, y } = local(e);
    p.x = x; p.y = y; p.downX = x; p.downY = y; p.down = true; p.active = true;
  };
  const onUp = (e: React.PointerEvent) => {
    const p = pointer.current;
    const { x, y } = local(e);
    p.down = false;
    if (e.pointerType !== "mouse") p.active = false;
    // A tap enters; a drag only turns the lens.
    if (Math.hypot(x - p.downX, y - p.downY) < 14) enter();
  };

  return (
    <div
      ref={rootRef}
      style={S.root}
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={onUp}
      onPointerLeave={() => { if (!pointer.current.down) pointer.current.active = false; }}
      role="region"
      aria-label="Aftertrace"
    >
      <canvas ref={canvasRef} aria-hidden="true" style={S.canvas} />

      <div style={{ ...S.top, opacity: leaving ? 0 : 1 }}>
        <span style={S.name}>AFTERTRACE</span>
        <span
          aria-hidden="true"
          style={{ ...S.rule, clipPath: booted || reducedMotion ? "inset(0 0 0 0)" : "inset(0 100% 0 0)" }}
        >
          {"=".repeat(240)}
        </span>
        <span ref={clockRef} style={S.clock} aria-hidden="true">00:00:00:00</span>
      </div>

      <p style={{ ...S.line, opacity: !leaving && ready ? 1 : 0 }}>
        what a machine keeps when it looks at you.
      </p>

      <div style={{ ...S.bottom, opacity: !leaving && ready ? 1 : 0 }}>
        <button
          type="button"
          style={S.prompt}
          onPointerDown={(e) => e.stopPropagation()}
          onPointerUp={(e) => { e.stopPropagation(); enter(); }}
          onClick={enter}
        >
          {touch ? "TAP TO BEGIN" : "CLICK TO BEGIN"}
        </button>
        <span style={S.hint} aria-hidden="true">{touch ? "DRAG TO LOOK" : "MOVE TO LOOK"}</span>
      </div>
    </div>
  );
}

const MONO = "var(--font-mono), ui-monospace, monospace";
const SANS = "var(--font-grotesk), system-ui, sans-serif";
const INSET_X = "calc(22px + env(safe-area-inset-left))";
const INSET_R = "calc(22px + env(safe-area-inset-right))";

const S: Record<string, React.CSSProperties> = {
  root: { position: "absolute", inset: 0, zIndex: 5, cursor: "crosshair", touchAction: "none" },
  canvas: { position: "absolute", inset: 0, width: "100%", height: "100%", display: "block", background: "#050505" },
  top: {
    position: "absolute", left: INSET_X, right: INSET_R,
    top: "calc(20px + env(safe-area-inset-top))",
    display: "flex", gap: 10, alignItems: "baseline",
    transition: "opacity 240ms linear", pointerEvents: "none",
  },
  name: { font: `500 10px/1 ${MONO}`, letterSpacing: "0.22em", color: "#f2f2ee", flex: "0 0 auto" },
  rule: {
    font: `400 10px/1 ${MONO}`, letterSpacing: "0.02em", color: "#4a4a45",
    flex: "1 1 auto", overflow: "hidden", whiteSpace: "nowrap",
    transition: "clip-path 780ms cubic-bezier(.6,0,.2,1)",
  },
  clock: {
    font: `400 10px/1 ${MONO}`, letterSpacing: "0.16em", color: "#7a7a73",
    fontVariantNumeric: "tabular-nums", flex: "0 0 auto",
  },
  line: {
    position: "absolute", left: INSET_X, right: INSET_R,
    bottom: "calc(74px + env(safe-area-inset-bottom))",
    margin: 0, font: `400 15px/1.35 ${SANS}`, letterSpacing: "-0.005em", color: "#d8d8d2",
    textAlign: "center", textWrap: "balance",
    transition: "opacity 700ms linear", pointerEvents: "none",
  },
  bottom: {
    position: "absolute", left: INSET_X, right: INSET_R,
    bottom: "calc(20px + env(safe-area-inset-bottom))",
    display: "flex", justifyContent: "space-between", alignItems: "center",
    transition: "opacity 500ms linear",
  },
  prompt: {
    background: "none", border: 0, padding: "14px 0", margin: "-14px 0", minHeight: 44,
    cursor: "pointer", font: `500 10px/1 ${MONO}`, letterSpacing: "0.22em", color: "#f2f2ee",
  },
  hint: { font: `400 10px/1 ${MONO}`, letterSpacing: "0.22em", color: "#55554f" },
};
