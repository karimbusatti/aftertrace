"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { scan } from "./subject";

/**
 * THE OPENING.
 *
 * A person, held the way a machine holds one: as a scan. A horizontal plane
 * passes down a head and shoulders and leaves behind it a cloud of measured
 * points; the cloud turns on a turntable, leaving an afterimage where it just
 * was. Tilt the phone, or drag, and it turns to look at you. Tap and it comes
 * apart, the pieces settle into the name, and the camera goes through the
 * name into the first perception, which has been reading the footage
 * underneath the whole time.
 *
 *   SCAN       The plane draws down the figure, measuring as it goes.
 *   TURN       The cloud, rotated and projected per frame, lit from one side
 *              so the density ramp describes volume. A ring keeps passing
 *              over it: the machine re-reading what it already has.
 *   DISSOLVE   On the tap the figure loses its structure: characters swap for
 *              random ones and drop out.
 *   NAME       What is left settles into AFTERTRACE, engraved in rows of `=`.
 *   ZOOM       The camera cuts into one letter, closer each time, until it
 *              fills the screen, and cuts to the field.
 *
 * Everything is drawn into one canvas as rows of text.
 */

/** Light → dense. Every glyph is plain ASCII, so the grid never shears. */
const SUBJECT = " .:-=+*o%#0NM";
const NOISE = "=+<>!?I3958AO0N:;-/\\|*%#";
const NAME = "AFTERTRACE";

/** Timeline, in ms. */
const T = {
  scanIn: 450, scanEnd: 2650,
  prompt: 2500,
  // after the tap
  dissolve: 0, dissolveEnd: 650,
  name: 380, nameEnd: 1350,
  // The zoom, after Aino's: not one smooth push but a held logo, then cuts
  // to larger and larger views of one letter, each creeping forward, each in
  // a different material and brighter than the last — redrawn on the SAME
  // fine grid every time, so the characters never become blocks. Then the
  // screen fills, a beat of black, and the cover lifts.
  zoom: 1350,
  fill: 2790, black: 2870, fade: 3020, fadeEnd: 3420,
} as const;

/**
 * The zoom steps: when each starts (ms after the tap), the scale it cuts to,
 * how far it creeps before the next cut, and what the letter is made of.
 */
const STEPS: { at: number; scale: number; creep: number; fill: string; edge: string; tone: number }[] = [
  { at: 1350, scale: 1.0, creep: 1.045, fill: "=", edge: "-_", tone: 3 },
  { at: 1880, scale: 1.03, creep: 1.03, fill: "|", edge: "::", tone: 2 },
  { at: 2150, scale: 2.7, creep: 1.07, fill: "=", edge: "-_", tone: 3 },
  { at: 2420, scale: 5.6, creep: 1.08, fill: "Z", edge: "77", tone: 3 },
  { at: 2620, scale: 11.5, creep: 1.12, fill: "N", edge: "##", tone: 3 },
];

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

interface Props {
  width: number;
  height: number;
  /** Glyph size the field underneath uses; the opening draws a little finer. */
  cell: number;
  video: () => HTMLVideoElement | null;
  reducedMotion: boolean;
  /** The visitor tapped: the take toward the browser has started. */
  onBegin?: () => void;
  onEnter: () => void;
  onDone: () => void;
}

export function Intro({ width, height, cell, video, reducedMotion, onBegin, onEnter, onDone }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const clockRef = useRef<HTMLSpanElement>(null);
  const metaRef = useRef<HTMLSpanElement>(null);
  const tapAt = useRef(0);
  const startRef = useRef(0);
  const pointer = useRef({ x: 0, y: 0, active: false, downX: 0, downY: 0, down: false });
  /**
   * The phone's own tilt, as a direction for the eye to look.
   *
   * Neutral is however the visitor happens to be holding it, and it drifts
   * slowly toward how they hold it now, so the eye looks AT them rather than
   * at an imagined upright phone.
   */
  const tilt = useRef({ active: false, yaw: 0, pitch: 0, b0: NaN, g0: NaN });
  // "off": no sensor; "ask": iOS, needs a tap to allow; "on": streaming.
  const [motion, setMotion] = useState<"off" | "ask" | "on">("off");
  const [ready, setReady] = useState(false);
  const [leaving, setLeaving] = useState(false);
  const [touch, setTouch] = useState(true);
  // The rule draws first, before anything else is on screen.
  const [booted, setBooted] = useState(false);

  // ── the phone's tilt ────────────────────────────────────────────────────
  const listen = useCallback(() => {
    const onOrient = (e: DeviceOrientationEvent) => {
      if (e.beta == null || e.gamma == null) return;
      const t = tilt.current;
      if (Number.isNaN(t.b0)) { t.b0 = e.beta; t.g0 = e.gamma; }
      // Drift toward the current grip over a few seconds.
      t.b0 += (e.beta - t.b0) * 0.004;
      t.g0 += (e.gamma - t.g0) * 0.004;
      // The eye keeps looking at the visitor: tip the phone to the right and,
      // relative to the screen, the visitor is now to the left.
      t.yaw = Math.max(-0.95, Math.min(0.95, -(e.gamma - t.g0) / 26));
      t.pitch = Math.max(-0.75, Math.min(0.75, -(e.beta - t.b0) / 30));
      t.active = true;
      setMotion("on");
    };
    window.addEventListener("deviceorientation", onOrient);
    return () => window.removeEventListener("deviceorientation", onOrient);
  }, []);

  useEffect(() => {
    if (typeof window === "undefined" || !("DeviceOrientationEvent" in window)) return;
    const DOE = window.DeviceOrientationEvent as unknown as { requestPermission?: () => Promise<string> };
    // iOS asks first, and only from inside a tap.
    if (typeof DOE.requestPermission === "function") { setMotion("ask"); return; }
    return listen();
  }, [listen]);

  const allowMotion = useCallback(async () => {
    const DOE = window.DeviceOrientationEvent as unknown as { requestPermission?: () => Promise<string> };
    try {
      if ((await DOE.requestPermission?.()) === "granted") listen();
      else setMotion("off");
    } catch {
      setMotion("off");
    }
  }, [listen]);

  useEffect(() => {
    setTouch(!window.matchMedia("(hover: hover)").matches);
    const t = window.setTimeout(() => setBooted(true), 120);
    return () => window.clearTimeout(t);
  }, []);

  const enter = useCallback(() => {
    if (tapAt.current) return;
    tapAt.current = performance.now();
    setLeaving(true);
    onBegin?.();
    if (reducedMotion) {
      onEnter();
      onDone();
      return;
    }
    window.setTimeout(onEnter, ENTER_AT);
    window.setTimeout(onDone, T.fadeEnd);
  }, [onBegin, onEnter, onDone, reducedMotion]);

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
    // Two of them. The figure wants glyphs small enough to carry shading; the
    // name wants them smaller still, so each letter is cut in a dozen or more
    // rows — at the figure's grain a letter is four rows tall and reads as a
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
    const A = makeGrid(6 * scale0);                                    // the subject
    const B = makeGrid(Math.min(7, Math.max(4, width / 92)) * scale0 / Math.max(1, scale0 * 0.75)); // the name

    // ── the name, as a mask on the fine grid ────────────────────────────
    const stacked = width < height * 0.9;
    const lines = stacked ? ["AFTER", "TRACE"] : [NAME];
    const mask = new Uint8Array(B.N);
    const nameGlyph = new Uint16Array(B.N);
    // One small offscreen canvas, one pixel per cell of the fine grid. The
    // name is drawn into it at any zoom, so a zoomed letter is a NEW
    // rasterisation on the same grid, not an enlargement of the old one.
    const off = document.createElement("canvas");
    off.width = B.cols;
    off.height = B.rows;
    const o = off.getContext("2d", { willReadFrequently: true })!;
    let nameSize = 100;
    o.font = `700 ${nameSize}px ${sans}`;
    const widest = Math.max(...lines.map((l) => o.measureText(l).width));
    nameSize = Math.floor((nameSize * width * (stacked ? 0.9 : 0.84)) / widest);
    const leading = nameSize * 0.86;
    const baseY = height * 0.47 - (leading * (lines.length - 1)) / 2 + nameSize * 0.36;
    /** Rasterise the name into `out` at `scale` about (fx, fy). */
    const rasterName = (out: Uint8Array, scale: number, fx: number, fy: number) => {
      o.setTransform(1, 0, 0, 1, 0, 0);
      o.clearRect(0, 0, B.cols, B.rows);
      o.setTransform(1 / B.cw, 0, 0, 1 / B.ch, 0, 0);
      o.translate(fx, fy);
      o.scale(scale, scale);
      o.translate(-fx, -fy);
      o.fillStyle = "#fff";
      o.textAlign = "center";
      o.textBaseline = "alphabetic";
      o.font = `700 ${nameSize}px ${sans}`;
      lines.forEach((l, k) => o.fillText(l, width / 2, baseY + k * leading));
      const px = o.getImageData(0, 0, B.cols, B.rows).data;
      for (let i = 0; i < B.N; i++) out[i] = px[i * 4 + 3] > 110 ? 1 : 0;
    };
    /**
     * Write the letter into the fine grid in one material: `fill` inside a
     * stroke, the two `edge` glyphs on its top and bottom rows, so the letters
     * read as cut lines rather than solid blocks.
     */
    const engrave = (m: Uint8Array, fill: string, edge: string, tone: number, glyph: Uint16Array, tones: Uint8Array, shimmer = 0, tick = 0) => {
      const cols = B.cols, rows = B.rows;
      const F = fill.charCodeAt(0), E0 = edge.charCodeAt(0), E1 = edge.charCodeAt(1);
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const i = r * cols + c;
          if (!m[i]) continue;
          const up = r > 0 && m[i - cols];
          const dn = r < rows - 1 && m[i + cols];
          const lf = c > 0 && m[i - 1];
          const rt = c < cols - 1 && m[i + 1];
          let g = !up ? E0 : !dn ? E1 : F;
          // The outline is never quite still: the machine is re-reading it.
          if (shimmer > 0 && (!up || !dn || !lf || !rt) && rand01(i, tick) < shimmer) {
            g = NOISE.charCodeAt(hash(i, tick) % NOISE.length);
          }
          glyph[i] = g;
          tones[i] = tone;
        }
      }
    };
    rasterName(mask, 1, width / 2, height / 2);
    {
      const scratchTone = new Uint8Array(B.N);
      engrave(mask, "=", "-_", 3, nameGlyph, scratchTone);
    }
    const zoomMask = new Uint8Array(B.N);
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

    // ── the subject, per frame ──────────────────────────────────────────
    // The cloud is taken once; a frame only rotates and projects it.
    const big = width * height > 900_000;
    const cloud = scan(big ? 210 : 170, big ? 260 : 210);
    const cx = width / 2, cy = height * 0.45;
    const S = Math.min(width * 0.6, height * 0.33);   // px per world unit
    const Y0 = (cloud.top + cloud.bottom) / 2;         // turn about the middle
    const camZ = 4.2, focal = 4.2;
    const L = (() => { const l = [-0.62, 0.38, 0.7]; const n = Math.hypot(l[0], l[1], l[2]); return l.map((v) => v / n); })();
    const zbuf = new Float32Array(A.N);
    const shade = new Float32Array(A.N);
    const smooth = new Float32Array(A.N);
    const fresh = new Uint8Array(A.N);
    // Where the figure was a moment ago. Turning, it leaves this behind.
    const ghost = new Float32Array(A.N);
    const pose = { yaw: 0.85, pitch: 0.06, last: 0 };
    const meta = metaRef;

    /**
     * `reveal`: how much of the scan has been taken, top to bottom, 0 → 1.
     * Before it is complete the figure is being acquired; after, a scan ring
     * keeps passing over it — the machine re-reading what it already has.
     */
    const renderSubject = (t: number, reveal: number) => {
      const { cw, ch, cols, rows, glyph, tone } = A;
      const dt = pose.last ? Math.min(64, t - pose.last) : 16;
      pose.last = t;
      const p = pointer.current;
      const tl = tilt.current;
      let ty: number | null = null, tp = 0.06;
      if (p.active) {
        // It turns to look at the visitor's finger.
        ty = Math.max(-1.2, Math.min(1.2, ((p.x - cx) / width) * 2.4));
        tp = Math.max(-0.5, Math.min(0.5, ((p.y - cy) / height) * 1.3));
      } else if (tl.active) {
        // Or at where the phone says the visitor is.
        ty = tl.yaw * 1.25;
        tp = tl.pitch * 0.7;
      }
      const review = (window as unknown as { __introYaw?: number }).__introYaw;
      if (typeof review === "number") {
        pose.yaw = review; pose.pitch = 0.06;          // review only: hold a pose
      } else if (reducedMotion) {
        pose.yaw = 0.55; pose.pitch = 0.06;
      } else if (ty === null) {
        // Nobody to look at: the turntable.
        pose.yaw += dt * 0.00042;
        pose.pitch += (0.06 - pose.pitch) * 0.05;
      } else {
        // The shortest way round to face them.
        let dy = ty - pose.yaw;
        dy = Math.atan2(Math.sin(dy), Math.cos(dy));
        pose.yaw += dy * 0.12;
        pose.pitch += (tp - pose.pitch) * 0.12;
      }
      const cyw = Math.cos(pose.yaw), syw = Math.sin(pose.yaw);
      const cp = Math.cos(pose.pitch), sp = Math.sin(pose.pitch);

      zbuf.fill(-9);
      fresh.fill(0);
      const { p: P, n: Nn, ring, count } = cloud;
      const acquiring = reveal < 1;
      // After acquisition, a ring sweeps down the figure every few seconds.
      const sweep = acquiring || reducedMotion ? -1 : ((t % 5600) / 5600) * 1.5 - 0.25;
      for (let k = 0; k < count; k++) {
        const rg = ring[k];
        if (rg > reveal) continue;
        const o = k * 3;
        const nx = Nn[o], ny = Nn[o + 1], nz = Nn[o + 2];
        const nx1 = cyw * nx + syw * nz, nz1 = -syw * nx + cyw * nz;
        const nz2 = sp * ny + cp * nz1;
        if (nz2 < -0.08) continue;                       // faces away
        const x = P[o], y = P[o + 1] - Y0, z = P[o + 2];
        const x1 = cyw * x + syw * z, z1 = -syw * x + cyw * z;
        const y2 = cp * y - sp * z1, z2 = sp * y + cp * z1;
        const f = (focal / (camZ - z2)) * S;
        const c = Math.floor((cx + x1 * f) / cw);
        const r = Math.floor((cy - y2 * f) / ch);
        if (c < 0 || c >= cols || r < 0 || r >= rows) continue;
        const i = r * cols + c;
        if (z2 <= zbuf[i]) continue;
        zbuf[i] = z2;
        const ny2 = cp * ny - sp * nz1;
        const lam = Math.max(0, nx1 * L[0] + ny2 * L[1] + nz2 * L[2]);
        const rim = Math.pow(1 - Math.max(0, nz2), 3);
        let I = 0.03 + 0.9 * Math.pow(lam, 1.35) + rim * 0.16;
        // The head is what the machine came for; the body thins out below it.
        const py = P[o + 1];
        if (py < -0.2) I *= 0.4 + 0.6 * Math.max(0, (py - cloud.bottom) / (-0.2 - cloud.bottom));
        let fr = 0;
        if (acquiring && reveal - rg < 0.025) fr = 1;    // just measured
        else if (sweep > -1 && Math.abs(rg - sweep) < 0.012) { I += 0.55; fr = 2; }
        shade[i] = I;
        smooth[i] = I;
        fresh[i] = fr;
      }

      // One cell sees several points, each with its own sampled normal; the
      // raw reading flickers between glyphs. Average each cell with its
      // filled neighbours so the ramp reads as surface, not noise.
      for (let r = 1; r < rows - 1; r++) {
        for (let c = 1; c < cols - 1; c++) {
          const i = r * cols + c;
          if (zbuf[i] <= -9) continue;
          let sum = shade[i] * 2, w = 2;
          for (let dr = -1; dr <= 1; dr++) {
            for (let dc = -1; dc <= 1; dc++) {
              const j = i + dr * cols + dc;
              if (j === i || zbuf[j] <= -9 || Math.abs(zbuf[j] - zbuf[i]) > 0.12) continue;
              sum += shade[j]; w++;
            }
          }
          smooth[i] = sum / w;
        }
      }
      shade.set(smooth);

      const tick = Math.floor(t / 70);
      for (let i = 0; i < A.N; i++) {
        if (zbuf[i] > -9) {
          ghost[i] = Math.max(ghost[i] * 0.9, 0.6);
          const I = clamp01(shade[i]);
          if (fresh[i] === 1) {
            glyph[i] = NOISE.charCodeAt(hash(i, tick) % NOISE.length);
            tone[i] = 3;
            continue;
          }
          if (fresh[i] === 2) { glyph[i] = 61; /* = */ tone[i] = 3; continue; }
          if (I < 0.06) { glyph[i] = 46; tone[i] = 1; continue; }
          const gi = Math.min(SUBJECT.length - 1, Math.max(1, Math.round(Math.pow(I, 0.85) * (SUBJECT.length - 1))));
          glyph[i] = SUBJECT.charCodeAt(gi);
          tone[i] = I > 0.62 ? 3 : I > 0.28 ? 2 : 1;
        } else {
          // The afterimage: where the figure just was, a dot for a moment.
          const g = (ghost[i] *= 0.9);
          if (g > 0.14 && !reducedMotion) { glyph[i] = g > 0.3 ? 58 : 46; tone[i] = 1; }
        }
      }

      // The axis it turns on, dotted above the head and below the base.
      const ac = Math.floor(cx / cw);
      const headR = Math.floor((cy - (cloud.top - Y0) * S) / ch) - 2;
      const baseR = Math.ceil((cy - (cloud.bottom - Y0) * S) / ch) + 2;
      for (let r = 0; r < rows; r += 2) {
        if (r > headR && r < baseR) continue;
        const i = r * cols + ac;
        if (!tone[i]) { glyph[i] = 58; tone[i] = 1; }
      }
      // The turntable: a ring under the base, its ticks travelling with it.
      if (reveal > 0.95) {
        for (let a = 0; a < 144; a++) {
          const th = (a / 144) * Math.PI * 2;
          const x = Math.sin(th) * 0.98, z = Math.cos(th) * 0.98, y = cloud.bottom - 0.03 - Y0;
          const x1 = cyw * x + syw * z, z1 = -syw * x + cyw * z;
          const y2 = cp * y - sp * z1, z2 = sp * y + cp * z1;
          const f = (focal / (camZ - z2)) * S;
          const c = Math.floor((cx + x1 * f) / cw), r = Math.floor((cy - y2 * f) / ch);
          if (c < 0 || c >= cols || r < 0 || r >= rows) continue;
          const i = r * cols + c;
          if (zbuf[i] > -9 && zbuf[i] > z2) continue;   // behind the figure
          const tickMark = a % 12 === 0;
          glyph[i] = tickMark ? 124 /* | */ : 46;
          tone[i] = tickMark ? 2 : 1;
        }
      }
      // While it is acquired, the scan plane is drawn across the screen.
      if (acquiring && reveal > 0) {
        const y = cloud.top - reveal * (cloud.top - cloud.bottom) - Y0;
        const r = Math.floor((cy - y * S) / ch);
        if (r >= 0 && r < rows) {
          for (let c = 0; c < cols; c++) {
            const i = r * cols + c;
            if (!tone[i] && (c & 1) === 0) { glyph[i] = 45; tone[i] = 1; }
          }
        }
      }
      // Fixed points on the face, marked only while the face is toward us.
      const facing = cyw * cp;
      if (!acquiring && facing > 0.6) {
        const m = cloud.marks;
        for (let o = 0; o < m.length; o += 3) {
          const x = m[o], y = m[o + 1] - Y0, z = m[o + 2];
          const x1 = cyw * x + syw * z, z1 = -syw * x + cyw * z;
          const y2 = cp * y - sp * z1, z2 = sp * y + cp * z1;
          const f = (focal / (camZ - z2)) * S;
          const c = Math.floor((cx + x1 * f) / cw), r = Math.floor((cy - y2 * f) / ch);
          if (c < 0 || c >= cols || r < 0 || r >= rows) continue;
          glyph[r * cols + c] = 43; /* + */ tone[r * cols + c] = 3;
        }
      }
      if (meta.current) {
        const deg = Math.round(((((pose.yaw * 180) / Math.PI) % 360) + 360) % 360);
        meta.current.textContent = acquiring
          ? `SCANNING ${String(Math.floor(reveal * 100)).padStart(2, "0")}%`
          : `${count.toLocaleString("en-US").replace(/,/g, " ")} POINTS  ${String(deg).padStart(3, "0")}°`;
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
        renderSubject(t, reducedMotion ? 1 : span(t, T.scanIn, T.scanEnd));
        A.draw();
        canvas.style.opacity = "1";
        return;
      }

      const ts = sinceTap;
      if (ts < T.zoom) {
        // ── DISSOLVE + NAME ───────────────────────────────────────────
        const dis = span(ts, T.dissolve, T.dissolveEnd);
        const nm = easeInOut(span(ts, T.name, T.nameEnd));
        const tick = Math.floor(ts / 50);
        if (dis < 1) {
          renderSubject(t, 1);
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

      // ── THE ZOOM ──────────────────────────────────────────────────────
      if (ts < T.fill) {
        let k = 0;
        while (k + 1 < STEPS.length && ts >= STEPS[k + 1].at) k++;
        const st = STEPS[k];
        const end = k + 1 < STEPS.length ? STEPS[k + 1].at : T.fill;
        const u = span(ts, st.at, end);
        // Each step creeps forward, easing out, until the next cut.
        const scale = st.scale * (1 + (st.creep - 1) * (1 - Math.pow(1 - u, 2)));
        rasterName(zoomMask, scale, focusX, focusY);
        const tick = Math.floor(ts / 60);
        // The held logo shimmers at its outline; once the camera is moving
        // the outline holds still and the material does the talking.
        engrave(zoomMask, st.fill, st.edge, st.tone, B.glyph, B.tone, k === 0 ? 0.12 : 0, tick);
        B.draw();
        canvas.style.opacity = "1";
        return;
      }
      if (ts < T.black) {
        // The letter is everything now: the whole screen in a fine texture.
        const tick = Math.floor(ts / 40);
        for (let i = 0; i < B.N; i++) {
          if (rand01(i, tick) < 0.55) { B.glyph[i] = 58; /* ":" */ B.tone[i] = 1; }
        }
        B.draw();
        canvas.style.opacity = "1";
        return;
      }
      if (ts < T.fade) {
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
    // A tap enters; a drag only turns the figure.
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

      <span ref={metaRef} style={{ ...S.meta, opacity: leaving ? 0 : 1 }} aria-hidden="true" />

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
        {motion === "ask" ? (
          <button
            type="button"
            style={{ ...S.prompt, color: "#8d8d86" }}
            onPointerDown={(e) => e.stopPropagation()}
            onPointerUp={(e) => { e.stopPropagation(); void allowMotion(); }}
          >
            TILT TO LOOK
          </button>
        ) : (
          <span style={S.hint} aria-hidden="true">
            {motion === "on" ? "TILT TO LOOK" : touch ? "DRAG TO LOOK" : "MOVE TO LOOK"}
          </span>
        )}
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
  meta: {
    position: "absolute", left: INSET_X, top: "calc(40px + env(safe-area-inset-top))",
    font: `400 10px/1 ${MONO}`, letterSpacing: "0.16em", color: "#7a7a73",
    fontVariantNumeric: "tabular-nums", whiteSpace: "pre", pointerEvents: "none",
    transition: "opacity 240ms linear",
  },
  hint: { font: `400 10px/1 ${MONO}`, letterSpacing: "0.22em", color: "#55554f" },
};
