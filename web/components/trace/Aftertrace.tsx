"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { FaceWatch, Movement, Shapes, Street, type Seen } from "@/lib/trace/follow";
import { CHAPTERS, FACES, HELPS, LETTER, LOOKS } from "@/lib/trace/looks";
import { Recorder, type Take } from "@/lib/trace/recorder";
import { Reel, starts } from "@/lib/trace/reel";
import { Segmenter } from "@/lib/trace/segment";
import { FAINT, NAME, NOTHING, Stage, WATCH, type Box, type Source } from "@/lib/trace/stage";
import { SHOT, shot } from "@/lib/trace/opening";
import { fetchScan, fetchSides, fetchStride, KEEP, PEOPLE, WIDE, type Eye, type Pane, type Stride } from "@/lib/trace/world";
import { Result } from "./Result";
import { LOOSE, rate, Reading, type Read } from "./Reading";
import css from "./trace.module.css";

/**
 * AFTERTRACE.
 *
 * What a camera has to get right to follow you, and how to make it fail.
 *
 * Letters come down as the page arrives and get up as the name. The camera goes
 * in through the name and makes one long shot of it (opening.ts), which falls
 * down and gets up as a street full of people walking. Going down the page takes
 * it through one of them to somebody who stands there turning, and there the six
 * things are, one after another. Each can be broken. At the end there is a hall
 * full of people looking at you, and then it is your turn.
 *
 * The picture itself is never shown. Not the street's, and not a visitor's.
 */

type Step = "intro" | "page" | "yours";
type Rec = "" | "count" | "on";
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
/** The order effects are given out in on the street, most unlike each other first. */
const DEAL = [0, 5, 2, 6, 1, 3];
/** Where the street is when the camera comes through. */
const OPENS = 5.45;
const HOLD = 1.6, FALL = 1.15, PASS = 1.35, LAND = 0.32, LONGEST = { camera: 15, clip: 30 };
/** What each pass of the lamp makes of them: a number, a surface, and then all there is to see. And how sharp that is: before the first, and after each. */
const PASSES = [5, 2, FAINT], SHARPER = [-1, 0, 1, 2];
/** The page: the street, the six, and you. */
const STREET = 0, FOUND = 1, HELD = 2, NUMBERED = 3, FACE = 4, WALK = 5, KEPT = 6, END = 7;
/** Where the camera is for each part: round, up, how far, how high it looks, and where on the page that is, across and up. The second is for a page that is higher than it is wide, where they stand above the words. */
type Spot = [number, number, number, number, number, number];
const SPOTS: [Spot, Spot][] = [
  [[0, 0.03, 3.5, 0.94, 0.36, 0.02], [0, 0.03, 4.2, 0.94, 0, 0.3]],
  [[0.3, 0.02, 2.95, 0.9, 0.36, 0], [0.3, 0.02, 4.4, 0.98, 0, 0.25]],
  [[0.9, -0.06, 1.72, 1.16, 0.36, 0], [0.9, -0.06, 2.8, 1.2, 0, 0.25]],
  [[0.2, 0.03, 3.55, 0.86, 0.415, 0], [0.2, 0.03, 7.8, 0.95, 0, 0.3]],
  [[1.2, 0.698, 0.98, 1.48, 0.36, 0.14], [1.2, 0.698, 1.75, 1.48, 0, 0.4]],
  [[2.4, 0.02, 4.2, 0.72, 0.46, 0.14], [2.4, 0.02, 6.2, 0.7, 0.3, 0.32]],
  [[0.24, 0.36, 4.1, 0.72, 0.5, -0.1], [0.53, 0.4, 6.8, 0.6, 0.34, -0.1]],
  [[6.2831853, -0.03, 3.6, 1, 0.24, 0.16], [6.2831853, -0.03, 4.7, 1, 0, 0.16]],
];
/** The cameras of the third: how much further round each of them hangs, and how much higher. And what they make of somebody who has changed. */
const CAMS = [[-0.95, 0.03], [0.3, 0.34], [2.3, 0.03]], AGAIN = [7, 31, 58];
/** What they are under in each part, how sharp that gets, and how fast they turn. */
const UNDER = [FAINT, 1, 4, 5, FAINT, FAINT, FAINT, FAINT], GETS = [1, 2, 0, 1, 1, 2, 0, 1], SPIN = [0.6, 0.6, 0.34, 0.5, 0.62, 1, 0.4, 0.2];
/** Who comes to stand round them: across, in front, which of the two, which way. */
const CLOSE: [number, number, number, number][] = [[-0.6, 0.3, 1, 0.3], [0.56, 0.36, 1, -0.4], [-1.14, -0.1, 0, 0.9], [1.1, -0.16, 1, 0.2], [-0.3, -0.66, 0, -0.5], [0.44, -0.7, 0, 0.5], [1.62, 0.3, 0, -0.9], [-1.66, 0.36, 1, 0.1]];
/** Somebody walking: metres between two of the moments that are kept, how many of those there are, and how fast it goes. */
const APART = 0.072, STAY = 52, PACE = 0.8;
/** The number of the box round a face, which is nobody's. */
const A_FACE = 900;
type Rect = [number, number, number, number];
const TAU = 6.2831853;
const mix = (a: number, b: number, k: number) => a + (b - a) * k;
const smooth = (v: number, a: number, b: number) => { const k = clamp((v - a) / (b - a)); return k * k * (3 - 2 * k); };

export function Aftertrace(): JSX.Element {
  const canvas = useRef<HTMLCanvasElement>(null), film = useRef<HTMLVideoElement>(null), own = useRef<HTMLVideoElement>(null);
  const root = useRef<HTMLElement>(null), line = useRef<HTMLDivElement>(null), meter = useRef<HTMLElement>(null);
  /** What the page asks of the picture. Filled in once there is one. */
  const does = useRef({ skip: () => {}, yours: (_s: Source) => {}, back: () => {}, hold: (_on: boolean) => {}, measure: () => {} });
  const cam = useRef<{ stream?: MediaStream; seg?: Segmenter; shapes?: Shapes; moves?: Movement; faces?: FaceWatch; found?: number; url?: string }>({});
  const tell = useRef<(r: Read) => void>(() => {});
  const rec = useRef<{ r: Recorder; from: number; most: number } | null>(null), finish = useRef(() => {});
  /** Goes up whenever a picture is let go of, so an answer that comes too late is thrown away. */
  const turn = useRef(0);
  const facing = useRef<"user" | "environment">("user"), hold = useRef(false);

  const [step, setStep] = useState<Step>("intro");
  const [look, setLook] = useState(0);
  const [told, setTold] = useState("");
  const [from, setFrom] = useState<"camera" | "clip">("camera");
  const [nobody, setNobody] = useState(false);
  const [broken, setBroken] = useState("");
  const [waiting, setWaiting] = useState(false);
  const [paused, setPaused] = useState(false);
  const [touch, setTouch] = useState(false);
  /** Which of the six have been broken, one bit each. */
  const [lost, setLost] = useState(0);
  /** The letter itself, where it could not be put on the clipboard. */
  const [letter, setLetter] = useState("");
  const [recording, setRecording] = useState<Rec>(""), [count, setCount] = useState(3);
  const [take, setTake] = useState<Take | null>(null);
  const now = useRef({ look, recording, take, lost }); now.current = { look, recording, take, lost };

  useEffect(() => {
    const cv = canvas.current!, main = root.current!, gone = new AbortController();
    let street: HTMLVideoElement | Reel = film.current!;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches, thumb = matchMedia("(pointer: coarse)").matches;
    setTouch(thumb);
    let raf = 0, dead = false, s: Stage | null = null, tracks: Street | null = null, source: Source = { video: street, packed: true, mirror: false };
    let at: "load" | "name" | "film" | "heap" | "short" | "page" | "wait" | "yours" = "load", since = 0, clock = 0, last = 0;
    let got = 0, shown = 0, full = 0, all = false, hurry = false;
    /** Whether the page is among everybody, when the camera left for there, and whether there is a there yet. */
    let crowd = false, passing = -1, deep = 60, ready = false, late = false, asked = false;
    /** How far each of the six has come undone, and when that last changed. */
    const undone = CHAPTERS.map(() => 0), changed = CHAPTERS.map(() => -9); let were = 0;
    /** How fast they turn. A push, or a scroll, adds to it and wears off. */
    let spin = 0, held: { x: number; id: number } | null = null, wasY = 0, lean = { x: 0, y: 0 };
    /** Which part of the page is in view, since when, and how well it is seen by now: from -2 to 2. */
    let on = -1, onAt = 0, know = -2;
    let eye: Eye | null = null, stride: Stride | null = null, walked = 40;
    let lockAt = 0, aimAt = 0, subject = -1, arrived = 0, mouse: { x: number; y: number } | null = null, was_: { x: number; y: number } | null = null;
    let W = 0, H = 0, dots = 1, slow = 0, count = 0, tried = 0, settled = false;
    let tops: number[] = [], says: DOMRect[] = [], met = 0;
    const root0 = getComputedStyle(main), mono = root0.getPropertyValue("--font-mono") || "monospace", display = root0.getPropertyValue("--font-display") || "sans-serif";
    const enterStep = (n: typeof at) => { at = n; since = clock; };

    const measure = () => {
      const y = scrollY; tops = []; says = [];
      main.querySelectorAll<HTMLElement>("[data-part]").forEach((el) => {
        tops.push(el.getBoundingClientRect().top + y);
        const r = el.querySelector("[data-say]")!.getBoundingClientRect(); says.push(new DOMRect(r.left, r.top + y, r.width, r.height));
      });
    };
    /** As sharp as the screen is. A phone has few enough dots for all of them. */
    const finest = () => Math.min(innerWidth <= 640 ? 3 : 2, devicePixelRatio || 1); let dots_ = 0;
    const layout = () => {
      if (!s) return;
      W = cv.clientWidth; H = cv.clientHeight;
      const most = Math.sqrt(6.2e6 / (W * H)); if (!dots_) dots_ = dots = finest();
      s.resize(W, H, Math.max(1, Math.min(dots, most)), W <= 640 ? 11.1 : W > 2300 ? 20 : W > 1800 ? 16.7 : 13.4); measure();
    };
    // What little is left below them, on a page that is taller than it is wide, is theirs as well.
    const clear = (r: DOMRect, y: number): [number, number, number, number] => { const under = H - (r.bottom - y + 26); return [r.left - 40, r.top - y - 14, r.width + 80, r.height + 40 + (wide_() || under < 0 ? 0 : (under + 50) * clamp((230 - under) / 100))]; };

    /** Who to follow, and through which effect. */
    const follow = (dt: number, max: number): Seen[] => {
      if (!s) return [];
      const g = s, c = cam.current;
      const seen: Seen[] = c.seg && c.shapes ? (c.seg.ready ? c.shapes.at(g.whole && c.moves ? c.moves.canvas : c.seg.mask, clock) : []) : (ready && tracks?.at(street.currentTime)) || [];
      const by = new Map(seen.map((p) => [p.id, p]));
      g.boxes = g.boxes.filter((b) => by.has(b.id)).map((b) => { const p = by.get(b.id)!; return { ...b, x: p.x, y: p.y, w: p.w, h: p.h, on: Math.min(1, b.on + dt / 0.3) }; });
      if (g.boxes.length >= max || clock - lockAt < 0.16) return seen;
      let best: Seen | null = null, top = 0;
      for (const p of seen) {
        if (p.left < 0.7 || g.boxes.some((b) => b.id === p.id)) continue;
        const [x, y, w, h] = g.toPage(p), cx = x + w / 2, cy = y + h / 2;
        if (cx < 20 || cx > g.width - 20 || y < -h * 0.3 || cy > g.height * 0.94) continue;
        if (at !== "yours" && g.quiet.some(([qx, qy, qw, qh]) => cx > qx && cx < qx + qw && y + h * 0.7 > qy && y < qy + qh)) continue;
        const over = Math.max(0, ...g.boxes.map((b) => { const [a, e, f, k] = g.toPage(b), i = Math.max(0, Math.min(x + w, a + f) - Math.max(x, a)) * Math.max(0, Math.min(y + h, e + k) - Math.max(y, e)); return i / Math.min(w * h, f * k); }));
        if (over > 0.3) continue;
        const score = h * (1 - over) * Math.min(1.4, 0.4 + p.left / 3); if (score > top) { top = score; best = p; }
      }
      if (best) take_(best);
      return seen;
    };
    const take_ = (p: Seen) => {
      const used = new Set(s!.boxes.map((b) => b.look));
      s!.boxes.push({ id: p.id, x: p.x, y: p.y, w: p.w, h: p.h, look: DEAL.find((d) => !used.has(d)) ?? DEAL[p.id % 7], on: still ? 1 : 0, sharp: at === "yours" ? undefined : 2 }); lockAt = clock;
    };
    /** The camera is on a motor: it eases to whoever it has chosen, and holds. */
    const steer = (b: Box | undefined, dt: number, dolly: number) => {
      const k = still ? 0 : 1 - Math.exp(-dt * 1.1), wide = W > 1000, g = s!;
      g.dolly += ((b ? dolly : 1) - g.dolly) * k;
      const to = b ? g.aim(b.x + b.w / 2, b.y + b.h * 0.42, W * (wide ? 0.6 : 0.56), H * (wide ? 0.46 : 0.36), g.dolly) : g.aim(0.5, 0.4, W / 2, H * 0.4, g.dolly);
      g.pan = { x: g.pan.x + (to.x - g.pan.x) * k, y: g.pan.y + (to.y - g.pan.y) * k };
    };

    /** How far down the page is, in parts, and what the words keep clear. */
    const place = (): number => {
      const g = s!, y = scrollY, n = tops.length;
      g.quiet = []; for (let i = 0; i < n; i++) if (says[i].top - y < H && says[i].bottom - y > 0) g.quiet.push(clear(says[i], y));
      const room = still ? 1 : ease(clamp((clock - arrived) / 0.7)); if (room < 1) g.quiet = g.quiet.map(([a, b, w, h]) => [a - 60, b + h * (1 - room) + 60 * (1 - room), w * room, h * room]);
      let up = 0; while (up < n - 1 && tops[up + 1] - y <= 1) up++;
      const edge = up < n - 1 ? tops[up + 1] - y : 1e5; return up + (edge < H ? 1 - edge / H : 0);
    };
    const wide_ = () => W > H * 1.05;
    /** The camera, for a place on the page. It is never still, and going down the page swings it round them. */
    const eyeAt = (part: number): Eye => {
      const p = clamp(part, 0, END), n = Math.round(p), off = p - n, [yaw, pitch, far, y, sx, sy] = SPOTS[n][wide_() ? 0 : 1], many = n === FOUND ? undone[0] : 0, give = Math.min(1, 2 / far), t = still ? 0 : clock;
      return { yaw: yaw + off * 1.7 + 0.07 * Math.sin(t * 0.23) + lean.x * 0.4 * give, pitch: pitch + 0.014 * Math.sin(t * 0.31) - lean.y * 0.16 * give, far: far * (1 + off * off * 1.1 + 0.02 * Math.sin(t * 0.19)) + many * (wide_() ? 1.2 : 1.4), x: 0, y, z: 0, sx, sy, roll: off * 0.05, wide: WIDE };
    };
    const look = (e: Eye) => { const g = s!; Object.assign(g.world.eye, e); g.anchor = 0.5 + e.sx / 2; g.rise = 0.5 - e.sy / 2; };
    /** They turn, all the time. At the end they stop, and look. */
    const turn_ = (dt: number, part: number) => {
      const g = s!, y = scrollY, dy = y - wasY, n = Math.round(clamp(part, 0, END)); wasY = y; if (still) return;
      const p = g.world.people[0]; if (!held) spin += (SPIN[n] - spin) * (1 - Math.exp(-dt * 1.5));
      spin = Math.min(9, Math.max(-9, spin + dy * 0.004));
      if (p) { if (n < END) p.turn += dt * spin; else { const to = g.world.eye.yaw - p.turn; p.turn += (to - TAU * Math.round(to / TAU)) * (1 - Math.exp(-dt * 3)); } }
      const k = 1 - Math.exp(-dt * 3), m = mouse; lean = { x: mix(lean.x, m ? m.x / W - 0.5 : 0, k), y: mix(lean.y, m ? m.y / H - 0.5 : 0, k) };
    };
    /** Boxes round things, where they really are. Each opens as it finds what it is round. */
    const box_ = (dt: number, all: (Partial<Box> & { at: Rect | null })[], gap = 10) => {
      const g = s!, was = g.boxes; g.boxes = [];
      for (const { at, ...more } of all) {
        if (!at || at[0] + at[2] < 0 || at[0] > W) continue; const id = more.id ?? 7, old = was.find((b) => b.id === id);
        g.boxes.push({ id, ...g.toMemory([at[0] - gap, at[1] - gap, at[2] + gap * 2, at[3] + gap * 2]), look: FAINT, hot: true, ...more, on: still ? 1 : Math.min(1, (old?.on ?? 0) + dt / 0.3) });
      }
    };
    /** A box round whoever of the many is nearest, one after another. */
    const hold_many = (dt: number, most: number, near: number, far: number, each: number) => {
      const g = s!, was = g.boxes; g.boxes = [];
      for (const n of g.world.nearest(most, near, far)) { const old = was.find((b) => b.id === n.id); if (!old && clock - lockAt < each) continue; if (!old) lockAt = clock; g.boxes.push({ id: n.id, ...g.toMemory(n.at), look: FAINT, sharp: 2, on: still ? 1 : Math.min(1, (old?.on ?? 0) + dt / 0.2) }); }
    };
    /** What is behind the name, or behind somebody: first through them, then instead of them. */
    const into = (u: number, deep: number) => { const g = s!; g.zoom = Math.exp((0.14 * u + 0.86 * ease(u)) * Math.log(deep)); g.through = clamp((u - 0.12) / 0.36) + clamp((u - 0.62) / 0.34); };
    const plain = () => { const g = s!; g.boxes = []; g.rough = []; g.strokes = []; g.notes = []; g.front = null; g.gripping = false; g.dolly = 1; g.pan = { x: 0, y: 0 }; g.above = g.look = FAINT; g.split = 1e5; g.dim = 0; g.lines = 1; g.caption = ""; };
    const meet = () => { crowd = true; plain(); s!.swap(false); subject = -1; met = clock; know = -1; };
    const alone = () => { crowd = false; plain(); const g = s!, w = g.world; g.swap(true); eye = null; on = -1; know = -2; empty(); w.people = [{ who: 0, x: 0, z: 0, turn: w.people[0]?.turn ?? 0, on: 1 }, ...CLOSE.map(([x, z, who, turn]) => ({ who, x, z, turn, on: 0 }))]; };
    /** The room as it is when nothing is going on in it. */
    const empty = () => { Object.assign(s!.world, { hall: 0, heed: 0, mark: null, among: false, wall: 0, spin: 0, block: 1, floor: 1, air: 1, ring: { y: 0, on: 0 }, wave: { at: 0, on: 0 }, glow: 1, fog: 0.12, cloth: 0.8, loud: 0, other: 0, plain: 0, down: 0, squeeze: [1, 1], clear: 2.3, lamps: 0, walkers: [], drift: [0, 0], above: false, kept: 0, panes: [], coat: 0 }); };

    // ── the six ─────────────────────────────────────────────────────────────
    /** The third: three cameras beside one another, and what they agree on. */
    const cams = (e: Eye): Pane[] => CAMS.map(([round, up], i) => { const wide = wide_(), [a, b] = wide ? [0.415, 1] : [0, 1], from = mix(a, b, i / 3), to = mix(a, b, (i + 1) / 3); return { from, to, eye: { ...e, yaw: e.yaw + round, pitch: e.pitch + up, sx: from + to - 1 } }; });
    /** What it holds on to: every point it really follows, a line to those next to it, and how long it has had the oldest. */
    const grip = () => {
      const g = s!, P = g.points, t = g.time, at = (x: number, y: number) => g.toPage({ x, y, w: 0, h: 0 }), spot = new Map(P.list.map((p) => [p, at(...P.now(p, t))] as const));
      for (const l of P.mesh(t)) g.stroke(spot.get(l.a), spot.get(l.b), l.on * (0.16 + 0.5 * clamp(Math.min(l.a.age, l.b.age) / 4)));
      spot.forEach(([x, y], p) => { const k = clamp(p.age / 1.5), r = 2 + k * 2; g.stroke([x - r, y], [x + r, y], 0.4 + 0.6 * k); g.stroke([x, y - r], [x, y + r], 0.4 + 0.6 * k); g.attend(x, y, 40, 0.5 * k); });
      for (const p of P.gone) { const [x, y] = at(p.x, p.y), k = 1 - (t - p.at) / 0.5; g.stroke([x - 5, y - 5], [x + 5, y + 5], k); g.stroke([x - 5, y + 5], [x + 5, y - 5], k); }
      const told: number[][] = []; for (const p of [...P.list].sort((a, b) => b.age - a.age)) { const [x, y] = spot.get(p)!; if (p.age < 1 || told.length > (W <= 640 ? 3 : 6)) break; if (told.every(([a, b]) => Math.hypot(a - x, b - y) > 90)) { told.push([x, y]); g.notes.push({ x: x + 7, y: y - 3, s: `${p.age.toFixed(1)}s` }); } }
    };
    /** The fourth: a mark for every side the face finder was shown, long where it said yes. They turn when the head does; the camera stays where it is. */
    const dial = () => {
      const g = s!, w = g.world, lit = undone[3] > 0.5 ? FACES.down : FACES.level, turn = w.people[0].turn, at = (a: number, r: number) => w.spot(Math.sin(a) * r, 1.6, Math.cos(a) * r), R = 0.3;
      for (let i = 0; i < 72; i++) { const a = turn + (i / 72) * TAU, yes = lit.has(i > 36 ? 72 - i : i); g.stroke(at(a, R), at(a, R + (yes ? 0.06 : 0.016)), yes ? 1 : 0.42); }
      const e = w.eye.yaw, q = at(e, R + 0.12); g.stroke(at(e, R - 0.03), q, 1); if (q) g.notes.push({ x: q[0] + 6, y: q[1], s: "camera" });
    };
    /** The fifth: the walk without whoever walks. A line for the back, one for the thigh, one for the shin, for every moment there was. */
    const walk = (dt: number) => {
      const g = s!, w = g.world, k = stride; if (!k) return; if (!still) walked += dt * PACE;
      const e = w.eye.yaw, moment = (at: number) => ((((at / k.stride) % 1) + 1) % 1) * 24; w.drift = [Math.cos(e) * walked, -Math.sin(e) * walked]; w.coat = ease(undone[4]); w.walkers = [{ x: 0, z: 0, moment: moment(walked), light: 1, on: 1 }];
      const joints = (at: number) => { const m = moment(at), i = Math.floor(m), [a, b] = [k.joints[i % 24], k.joints[(i + 1) % 24]]; return a.map((q, j) => w.beside(at - walked + mix(q[0], b[j][0], m - i), mix(q[1], b[j][1], m - i))); };
      // Under a coat there is no knee, and no ankle.
      const legs = 1 - w.coat, last = Math.floor(walked / APART) * APART; let was: ReturnType<typeof joints> | null = null;
      for (let n = 0; n < STAY; n++) {
        const q = joints(n ? last - (n - 1) * APART : walked), ink = n ? 0.92 * Math.pow(1 - n / STAY, 1.4) : 1;
        g.stroke(q[0], q[1], ink * 0.8); g.stroke(q[1], q[2], ink * legs); g.stroke(q[2], q[3], ink * legs); if (was) for (let j = 0; j < 4; j++) g.stroke(was[j], q[j], ink * 0.4 * (j < 2 ? 1 : legs)); was = q;
      }
    };
    /** What there is to see in a part of the page, and what is known about it. */
    const show_ = (n: number, dt: number) => {
      const g = s!, w = g.world, e = w.eye, p = w.people[0], [a, b, c, d, , f] = undone, ago = still ? 9 : clock - onAt, broke = (i: number) => !!((now.current.lost >> i) & 1), seen = (i: number) => still || clock - changed[i] > 0.5;
      empty(); g.gripping = n === HELD; g.above = g.look = UNDER[n]; p.on = 1; w.key = e.yaw - 0.95 + lean.x * 2.4;
      CLOSE.forEach(([x, z], i) => { const q = w.people[i + 1], many = n === FOUND ? a : 0, k = still ? many : ease(clamp(many * 1.7 - i * 0.09)), far = 1 + (1 - k) * 1.5; q.on = k; q.x = (x * Math.cos(e.yaw) + z * Math.sin(e.yaw)) * far; q.z = (z * Math.cos(e.yaw) - x * Math.sin(e.yaw)) * far; q.turn = CLOSE[i][3] + e.yaw; });
      let gets = GETS[n];
      if (n === FOUND) {
        // Everybody who touches somebody is part of the same shape, and a shape is all it has.
        w.block = 1 - a; let at = w.extent(0); if (at) for (let i = 1; i < w.people.length; i++) { const q = w.extent(i); if (q && w.people[i].on > 0.7) { const x = Math.min(at[0], q[0]), y = Math.min(at[1], q[1]); at = [x, y, Math.max(at[0] + at[2], q[0] + q[2]) - x, Math.max(at[1] + at[3], q[1] + q[3]) - y]; } }
        box_(dt, [{ at: ago > 0.3 ? at : null, tag: a > 0.5 ? "1 shape" : "1 person" }]); gets = a > 0.3 ? -1 : (g.boxes[0]?.on ?? 0) >= 1 ? 2 : -1;
      } else if (n === HELD) {
        w.key = e.yaw - 0.6 + lean.x * 2.4; w.loud = 1 - b; w.plain = b; box_(dt, [{ at: w.extent(0), tag: `${g.points.firm} held` }]); grip();
      } else if (n === NUMBERED) {
        w.other = c; w.panes = cams(e); const ids = broke(2) ? AGAIN : [7, 7, 7];
        // Every camera keeps whoever it sees in the middle of its own picture.
        const at = w.panes.map((q) => { const r = w.through(q.eye, () => w.extent(0)); if (!r) return r; const dx = ((q.from + q.to) / 2) * W - r[0] - r[2] / 2; q.eye.sx += (2 * dx) / W; return [r[0] + dx, r[1], r[2], r[3]] as Rect; });
        box_(dt, at.map((q, i) => ({ id: ids[i] + i * 100, at: ago > 0.3 + i * 0.35 && (still || clock - changed[2] > 0.35 + i * 0.3) ? q : null })));
        // The same number in the next camera is a line between them. Another number is a line that stops.
        for (let i = 0; i < 2; i++) { const [l, r] = [g.boxes.find((q) => q.id === ids[i] + i * 100), g.boxes.find((q) => q.id === ids[i + 1] + (i + 1) * 100)].map((q) => q && g.toPage(q)); if (!l || !r) continue; const y = l[1] + 26, x0 = l[0] + l[2], x1 = r[0]; if (!broke(2)) g.stroke([x0, y], [x1, y], 0.9); else { const x = (x0 + x1) / 2; g.stroke([x0, y], [x - 6, y], 0.5); g.stroke([x - 4, y - 4], [x + 4, y + 4], 0.9); g.stroke([x - 4, y + 4], [x + 4, y - 4], 0.9); } }
        w.panes.forEach((q, i) => { const x = q.from * W; if (x > 1) g.stroke([x, 0], [x, H], 0.3); const low = wide_() && H < 800; g.notes.push({ x: low ? q.to * W - 84 : x + 12, y: low ? H - 16 : 62, s: `camera ${i + 1}` }); });
      } else if (n === FACE) {
        w.above = true; w.down = d; w.block = 0; const k = Math.round(w.facing) % 72, side = String(k > 36 ? 72 - k : k), where = (d > 0.5 ? FACES.down : FACES.level).get(+side); let at: Rect | null = null;
        if (where && seen(3)) { const m = k > 36 ? 1 - where[0] - where[2] : where[0], l = w.over(m, where[1]), r = w.over(m + where[2], where[1] + where[3]); if (l && r) at = [l[0], l[1], r[0] - l[0], r[1] - l[1]]; }
        box_(dt, [{ at, tag: "face", sharp: 2 }], 4); dial();
      } else if (n === WALK) {
        p.on = 0; w.block = 0; walk(dt); const l = w.beside(-0.4, 1.76), r = w.beside(0.36, 0); box_(dt, [{ at: l && r && w.walkers.length ? [l[0], l[1], r[0] - l[0], r[1] - l[1]] : null }]); if (undone[4] > 0.5) gets = 1;
      } else if (n === KEPT) {
        // They leave. Every moment of them is still there; and once somebody asks, it all has to come out.
        p.on = 1 - smooth(ago, 1, 2.2); w.kept = KEEP; if (!wide_()) w.squeeze = [1.5, 1.5]; w.fog = 0.05; w.glow = mix(0.62, 1.15, f); w.spin = p.turn * 0.4; w.wave = { at: KEEP - ((clock * 9) % (KEEP * 1.6)), on: 0.8 * (1 - f) }; w.heed = f * 70;
        const l = w.on(0.2, 0.1), r = w.on(0.8, 0.97); box_(dt, [{ at: l && r ? [l[0], l[1], r[0] - l[0], r[1] - l[1]] : null, tag: ago > 2 ? "left" : undefined }]); gets = mix(1, 2, f);
      } else if (n === END) {
        // Everybody looks at whoever is there: at the hand, if there is one.
        w.hall = 15; w.heed = 30; w.squeeze = [0.5, 0.42]; w.clear = wide_() ? 3 : 3.3; const [x, , z] = w.stands, aside = mouse ? (mouse.x / W - 0.5) * 7 : 0; w.mark = [x + Math.cos(e.yaw) * aside, z - Math.sin(e.yaw) * aside]; g.boxes = [];
        // Every one of the six that was broken leaves less of them to be seen.
        const at = w.extent(0), left = 1 - CHAPTERS.filter((_, i) => broke(i)).length / CHAPTERS.length;
        if (at) { const [x, y, a, b] = [at[0] + at[2] / 2, at[1] + at[3] / 2, at[2], at[3]]; if (left === 1) g.attend(x, y, b * 0.4, 0.4); else g.rough.push({ x, y, w: a * 0.72, h: b * 0.62, to: mix(-2.2, 1.6, left) }); }
      } else box_(dt, [{ at: w.extent(0) }]);
      return gets;
    };
    /** Whether this part of the page is the street. */
    const street_ = (part = tops.length ? place() : 0) => ready && part < 0.42;
    const play_ = () => { if (street.paused && !asked) { asked = true; void street.play().catch(() => {}); } };

    const page = (dt: number) => {
      const g = s!, part = place(), there = street_(part); g.notes = []; g.strokes = []; g.rough = [];
      if (now.current.lost !== were) { CHAPTERS.forEach((_, i) => { if (((now.current.lost ^ were) >> i) & 1) { changed[i] = clock; know = Math.min(know, -1.4); } }); were = now.current.lost; measure(); }
      undone.forEach((v, i) => { const to = (were >> i) & 1; undone[i] = still ? to : v + Math.sign(to - v) * Math.min(Math.abs(to - v), dt / 0.9); });
      // The street only runs while it is near.
      if (ready && !hold.current) { if (crowd || part < 1.2) play_(); else if (!street.paused) { street.pause(); asked = false; } }
      if (passing >= 0) {
        const u = clamp((clock - passing) / PASS); into(u, deep); if (!crowd) { look(eyeAt(part)); show_(Math.round(clamp(part, 0, END)), 0); g.boxes = []; } turn_(crowd ? 0 : dt, part);
        g.sharp = 1; if (u < 1) return; passing = -1; g.scene = WATCH;
      }
      if (still) { g.scene = WATCH; if (there !== crowd) { if (there) meet(); else alone(); } }
      else if (there !== crowd && !g.loosened) {
        // Through somebody, to whoever is behind them.
        const e = crowd ? null : g.world.extent(0), b = crowd ? [...g.boxes].sort((a, c) => (c.hot ? 9 : c.h) - (a.hot ? 9 : a.h))[0] : e && g.toMemory(e);
        if (b) {
          const wide = g.toPage(b)[2]; deep = Math.min(260, Math.max(40, (5.5 * Math.hypot(W, H)) / wide)); g.leave(b, 0.5, 0.34); passing = clock;
          if (there) { street.currentTime = OPENS; meet(); } else { alone(); look(eyeAt(part)); }
          return;
        }
        if (there) meet(); else alone();
      }
      if (!crowd) {
        // Another part of the page is another shot. Between the two everything is too coarse to tell.
        const n = Math.round(clamp(part, 0, END)), to = eyeAt(part), k = still ? 1 : 1 - Math.exp(-dt * 7); if (n !== on) { on = n; onAt = clock; know = -2; eye = null; }
        const e = (eye ??= { ...to }); for (const n of Object.keys(to) as (keyof Eye)[]) e[n] = mix(e[n], to[n], k);
        turn_(dt, part); look(e); g.dim = 0; sharpen(show_(n, dt), dt); g.sharp = Math.min(know, 2.5 - 4.8 * smooth(Math.abs(part - n), 0.08, 0.5)); lens(dt, 1.4); return;
      }
      g.gripping = false; g.caption = ""; g.dim = 0.3 * (still ? 1 : clamp((clock - met - 0.5) / 1.3)); g.above = g.look = FAINT; g.split = 1e5; g.lines = 1; sharpen(0, dt); g.sharp = know;
      const seen = follow(dt, clock - met < 0.4 ? 0 : W <= 640 ? 4 : 6);
      blank();
      // Hold still over somebody and it takes them.
      if (mouse && clock - met > 1.2) {
        const m = mouse, p = seen.filter((q) => { const [a, b, w, h] = g.toPage(q); return m.x > a && m.x < a + w && m.y > b && m.y < b + h; }).sort((a, b) => b.y + b.h - a.y - a.h)[0];
        if (p) { if (!g.boxes.some((b) => b.id === p.id)) { if (g.boxes.length > 5) g.boxes.shift(); take_(p); } subject = p.id; aimAt = clock; }
      }
      const alive = g.boxes.find((b) => b.id === subject);
      if (!alive || clock - aimAt > 4.2) { const p = g.boxes.filter((b) => b.on >= 1 && b.id !== subject && (seen.find((q) => q.id === b.id)?.left ?? 0) > 1.6).sort((a, b) => b.h - a.h)[0]; if (p) { subject = p.id; aimAt = clock; } }
      g.boxes.forEach((b) => { b.hot = b.id === subject; });
      steer(alive, dt, 1.16); lens(dt, 0.9);
    };
    /** Nobody's face is made out, however closely they are followed. */
    const blank = () => { const g = s!; g.rough = g.boxes.map((b) => { const [x, y, w, h] = g.toPage(b); return { x: x + w / 2, y: y + h * 0.085, w: h * 0.075, h: h * 0.085, to: 0 }; }); };
    /** How sharp it gets takes a moment. Losing it goes faster. */
    const sharpen = (to: number, dt: number) => { know = still ? to : know < to ? Math.min(to, know + dt * 3.2) : Math.max(to, know - dt * 7); };
    /** Wherever somebody looks, it looks harder. */
    const lens = (dt: number, by: number) => { const l = s!.lens, m = still ? null : mouse; if (m) { l.x = m.x; l.y = m.y; } l.r = Math.min(150, W * 0.2); l.by += ((m ? by : 0) - l.by) * (1 - Math.exp(-dt * 6)); };

    const arrive = () => { arrived = clock; const g = s!; g.hair = 0.36; g.huge = 0; if (street_()) meet(); else alone(); g.scene = WATCH; place(); if (!g.real) play_(); else look(eyeAt(0)); enterStep("page"); setStep("page"); };

    /** The glass round whoever is being looked at, and the lamp that goes up and down in it. What is behind them is fainter. */
    const glass = (on: number) => {
      const g = s!, w = g.world, [x, , z] = w.stands, front = Math.atan2(x, z), at = (a: number, r: number, y: number) => w.spot(Math.sin(a) * r, y, Math.cos(a) * r), near = (a: number, far: number) => mix(1, far, smooth(-Math.cos(a - front), -0.15, 0.3));
      const hoop = (y: number, r: number, ink: number, far = 0.3) => { let was: ReturnType<typeof at> = null; for (let i = 0; i <= 72; i++) { const a = (i / 72) * TAU, q = at(a, r, y); g.stroke(was, q, ink * near(a, far)); was = q; } };
      for (const d of [-0.007, 0, 0.007]) hoop(w.ring.y + d, 0.68, Math.min(1, w.ring.on), 0.12);
      hoop(2.42, 1.02, on * 0.6); hoop(2.42, 0.8, on * 0.42); hoop(-0.2, 1.02, on * 0.5);
      for (let i = 0; i < 20; i++) { const a = ((i + 0.5) / 20) * TAU; g.stroke(at(a, 1.02, -0.2), at(a, 1.02, 2.42), on * 0.42 * near(a, 0.35)); }
    };

    /** The opening, from the moment the camera leaves the name. */
    const film__ = (t: number, dt: number) => {
      const g = s!, w = g.world, tall = H > W, on = (a: number, b: number) => smooth(t, a, b);
      look(shot(t, tall)); w.key = -0.95; // They come round to the front as the lamp makes them out, and are there when it is done.
      w.people[0].turn = still ? 0.35 : t < SHOT.back ? 6.9 - 0.28 - 1.15 * (SHOT.back - 0.25 - Math.min(t, SHOT.back - 0.25)) : 6.62 + (t - SHOT.back) * 0.9; w.spin = w.people[0].turn;
      w.hall = t < SHOT.back - 0.1 ? 30 : 30 * (1 - on(SHOT.back - 0.1, SHOT.back + 0.35)); w.heed = 9; w.squeeze = [tall ? 0.66 : 1, 1]; w.glow = t < SHOT.back ? mix(1.05, 0.34, on(SHOT.whip, SHOT.held)) : 1;
      const booth = 1 - on(SHOT.back - 0.05, SHOT.back + 0.3); w.block = booth; w.floor = booth; w.air = 1;
      w.wall = 15 * on(SHOT.back + 0.05, SHOT.wall); w.wave = { at: (t - SHOT.wall + 0.25) * 13, on: 1.1 };
      // The lamp goes down them, up, and down again. Every time it has been over them the machine has made more of them, and makes it out better.
      const n = SHOT.scans.findIndex((a) => t >= a && t < a + SHOT.pass), k = n < 0 ? 0 : ease(clamp((t - SHOT.scans[n]) / SHOT.pass)), done = SHOT.scans.filter((a) => t >= a + SHOT.pass).length;
      if (t < SHOT.held) w.ring = { y: 0.95 + 0.95 * Math.cos(t * 2.4), on: 1 };
      else w.ring = { y: n < 0 ? (done % 2 ? -0.05 : 1.98) : mix(-0.05, 1.98, n % 2 ? k : 1 - k), on: booth * 1.25 };
      const seen = (i: number) => (i < 0 ? FAINT : PASSES[i]); g.split = 1e5; g.front = null;
      // Fast, it sees next to nothing. The first that is sharp is what it stops at.
      g.sharp = t < SHOT.dive ? mix(-2, 1, on(SHOT.dive * 0.2, SHOT.dive * 0.85)) : t < SHOT.held ? mix(1, -1, on(SHOT.whip - 0.1, SHOT.whip + 0.4)) : t < SHOT.back ? SHARPER[done] : 2;
      if (t > SHOT.back) g.above = g.look = FAINT;
      else if (n < 0) g.above = g.look = seen(done - 1);
      else { const at_ = w.spot(0, w.ring.y, 0), line = at_ ? at_[1] : 1e5, [up, low] = n % 2 ? [n - 1, n] : [n, n - 1]; g.split = line; g.above = seen(up); g.look = seen(low); g.front = [line, SHARPER[up + 1], SHARPER[low + 1]]; }
      g.dim = 0;
      // Every one of them is another camera, looking at the same person.
      g.notes = []; g.strokes = []; if (booth > 0.02) glass(booth); if (t > SHOT.wall - 0.55 && g.scene === WATCH) for (let j = -3; j <= 3; j++) for (let i = -9; i <= 9; i++) { const q = w.spot(i * 1.06 - 0.36, j * 2.02 + 1.84, 0); if (q && q[1] > 40 && Math.hypot(i, j * 1.9) < (t - SHOT.wall + 0.55) * 11) g.notes.push({ x: q[0], y: q[1], s: String((j + 3) * 19 + i + 10).padStart(3, "0") }); }
    };

    const tick = (time: number) => {
      if (dead) return;
      raf = requestAnimationFrame(tick);
      const raw = last ? (time - last) / 1000 : 0, dt = Math.min(0.05, raw); last = time;
      if (at === "load") {
        // The line is as long as what has arrived.
        shown = Math.min(got, shown + dt * 1.15);
        if (line.current) line.current.style.width = `${shown * 100}%`;
        if (!s) return;
        s.scene = NAME; s.huge = s.most; s.giant = shown;
        if (shown >= 1 && !hold.current) full += dt;
        if (all && full > (still || hurry ? 0 : LAND)) {
          main.dataset.ready = ""; s.giant = -1;
          if (still) arrive(); else if (hurry) { s.huge = 0; s.scene = NOTHING; enterStep("short"); } else enterStep("name");
        }
      }
      if (!s || (hold.current && at !== "wait" && at !== "yours") || now.current.take) return;
      const g = s; clock += dt;
      const t = clock - since, c = cam.current;
      if (at === "name") {
        const v = mix(-g.most, 1, clamp(t / (HOLD - 0.15))); g.huge = v < -2 ? -v : 0; g.sharp = Math.max(-2, v);
        if (t > HOLD) { alone(); g.world.people[0].turn = 0.35; g.quiet = []; g.hair = 0; g.huge = 0; enterStep("film"); into(0, 150); film__(0, 0); }
      } else if (at === "film") {
        film__(t, dt);
        if (g.scene === NAME) {
          const u = clamp(t / SHOT.dive); into(u, 150); if (u >= 1) { g.scene = WATCH; g.hair = 0.36; }
        } else if (t < SHOT.whip) { if (t > SHOT.dive + 0.1) { hold_many(dt, W <= 640 ? 3 : 6, 1.5, 7, 0.05); blank(); } }
        else if (t < SHOT.back) { g.rough = []; if (t > SHOT.held - 0.35) box_(dt, [{ at: g.world.extent(0) }]); else g.boxes = []; }
        else g.boxes = [];
        if (t > SHOT.end) { g.boxes = []; g.quiet = []; g.notes = []; g.crumble(W * 0.5, H * 0.42); street.currentTime = OPENS; enterStep("heap"); }
      } else if (at === "heap") {
        // The words wait until what fell down is getting up again.
        if (t > 0.85) { if (arrived <= since) { arrived = clock; setStep("page"); } place(); if (ready) play_(); }
        if (t > FALL && (ready || late || t > 5)) { const was = arrived; arrive(); arrived = was; g.gather(WATCH); }
      } else if (at === "short") {
        if (t > 0.5) { arrive(); g.gather(WATCH); }
      } else if (at === "page") page(dt);
      else if (at === "wait" || at === "yours") {
        const v = own.current!; c.seg?.push(v);
        if (c.seg?.ready && (c.found === undefined || c.seg.coverage > 0.015)) c.found = clock;
        // Nobody for a second and a half: look at all of it, and follow what moves.
        const whole = !!c.seg && c.found !== undefined && clock - c.found > 1.5; if (whole) c.moves?.push(v, clock);
        if (whole !== g.whole) { g.whole = whole; setNobody(whole); }
        const say = main.querySelector("[data-yours]")?.getBoundingClientRect(); g.quiet = say && !now.current.recording ? [clear(say, 0)] : [];
        if (at === "wait") { if (still || (t > 1.1 && ((c.seg && c.seg.coverage > 0.015) || whole || t > 6))) { if (still) g.scene = WATCH; else g.gather(WATCH); enterStep("yours"); setWaiting(false); } }
        else {
          g.boxes = g.boxes.filter((b) => b.id !== A_FACE); follow(dt, 4); g.notes = []; g.strokes = []; if (now.current.look === 4) grip();
          c.faces?.push(v, clock); const f = c.faces?.at(clock); if (f) g.boxes.unshift({ id: A_FACE, x: f.x, y: f.y, w: f.w, h: f.h, look: now.current.look, tag: "face", on: 1, sharp: 2 });
          // The easier somebody is to follow, the better they are made out. Once it has lost them they are only blocks.
          sharpen(loose >= 1 ? -2 : mix(-1, 1.6, score / 100), dt); g.sharp = know;
          g.gripping = true; read(!whole && !!c.seg?.ready && c.seg.coverage > 0.015, c.faces?.state === "ready" ? !!f : c.faces?.state === "failed" ? null : false);
          g.split = -1e6; g.lines = now.current.look === 7 ? 0 : 1; g.turnTo(now.current.look); steer(undefined, dt, 1); }
      }
      g.hand = mouse && at !== "yours" && at !== "wait" && !still ? mouse : null;
      g.frame(dt);
      const r = rec.current;
      if (r) { r.r.frame(); const u = (performance.now() - r.from) / 1000 / r.most; if (meter.current) meter.current.style.transform = `scaleX(${clamp(u)})`; if (u >= 1) finish.current(); }
      // A machine that cannot keep up gets a coarser screen, if that helps. Where it
      // does not, the screen itself is slow (a phone saving power), and sharp is better.
      if ((at === "page" || at === "yours") && !r && !settled && raw < 0.2) {
        slow += raw;
        if (++count === 90) {
          const each = slow / 90; slow = count = 0;
          if (tried) { if (each > tried * 0.85) { dots = finest(); layout(); } settled = true; }
          else if (each > 0.023 && dots > 1) { tried = each; dots = Math.max(devicePixelRatio > 1.5 ? 1.5 : 1, dots * 0.7); layout(); }
        }
      }
    };

    /** What is known about whoever is in front of the camera, five times a second. */
    let readAt = 0, score = 0, loose = 0, best = 0;
    const read = (outline: boolean, face: boolean | null) => {
      if (clock - readAt < 0.2) return; const each = Math.min(0.5, clock - readAt), firm = s!.points.firm; readAt = clock;
      score += (rate(outline, face, firm) - score) * 0.3; loose = outline && !face && firm < LOOSE ? loose + each : 0; best = Math.max(best, loose);
      tell.current({ score: Math.round(score), outline, face, held: firm, gone: Math.floor(loose), best: Math.floor(best) });
    };
    const make = () => {
      s = new Stage(cv, mono, display); s.setSource(source); layout(); if (process.env.NODE_ENV !== "production") Object.assign(window, { trace: s });
      alone(); Object.assign(s.world, { hall: 30, wall: 5, kept: 5, ring: { y: 1, on: 1 } }); s.stroke([0, 0], [1, 1]); s.warm(); s.swap(false);
      if (at === "yours" || at === "wait") s.scene = WATCH;
      else if (at !== "load") arrive();
    };

    /** Where the street comes from. */
    const use = (f: HTMLVideoElement | Reel) => { const ours = source.video === street; street = f; asked = false; if (ours) { source = { video: f, packed: true, mirror: false }; s?.setSource(source); } };
    /** Where pictures cannot be decoded one by one, an ordinary video. Until it runs there is somebody turning in its place. */
    const film_ = () => {
      const v = film.current!; ready = false; use(v); v.src = "/street/crowd.mp4"; v.currentTime = OPENS;
      starts(v, () => { late = true; }, gone.signal).then(() => { if (dead) return; if (!crowd) v.pause(); asked = false; ready = true; }, () => { late = true; });
    };
    const begin = async () => {
      let part_ = 0; const all_ = 2 + PEOPLE.length, some = <T,>(p: Promise<T>) => p.then((v) => { got = ++part_ / all_; return v; });
      raf = requestAnimationFrame(tick);
      // The letters can come down before there is anybody, but not before there are letters.
      const people = Promise.all(PEOPLE.map((_, i) => some(fetchScan(i)))); people.catch(() => {});
      await Promise.all([some(document.fonts.load(`400 20px ${mono}`)), some(document.fonts.load(`700 80px ${display}`))]);
      if (dead) return; make();
      const come = async () => { (await people).forEach((k, i) => (s as Stage | null)?.world.add(i, k)); };
      await come(); if (dead) return; all = true;
      // The street comes while the rest is being looked at.
      tracks = await Street.load("/street/walk.json"); if (dead) return;
      try {
        const reel = await Reel.open("/street/walk.h264", tracks, OPENS); if (dead) { reel.close(); return; }
        reel.lost = () => { reel.close(); film_(); }; use(reel); ready = true;
      } catch { if (!dead) film_(); }
      void later().catch(() => {});
    };
    /** From above, and walking, are only needed further down the page. */
    const later = async () => {
      const [b, k, a] = await Promise.all([fetchSides("a-above"), fetchSides("a-walk"), fetchStride()]); if (dead) return;
      const w = (s as Stage | null)?.world; w?.hang(b); w?.walk(k); stride = a;
    };
    /** The graphics card forgot everything, so it is all handed over again. */
    const again = async () => { if (dead) return; make(); await Promise.all(PEOPLE.map((_, i) => fetchScan(i).then((k) => (s as Stage | null)?.world.add(i, k)))); await later(); };
    begin().catch((e) => { if (at !== "load") return; console.error(e); setBroken("the picture did not load. reload the page, or try a recent Chrome, Safari or Firefox."); setStep("page"); });

    does.current = {
      measure,
      hold: (on) => { asked = false; if (on) street.pause(); else if (crowd) play_(); },
      skip: () => {
        if (at === "page" || at === "short" || at === "wait" || at === "yours") return;
        if (at === "load" || !s) { hurry = true; return; }
        if (at === "heap") return;
        s.quiet = []; s.boxes = []; if (!s.loosened) s.crumble(W / 2, H * 0.45); enterStep("short");
      },
      yours: (next) => {
        if (!s) return; const g = s;
        if (!still) g.crumble(W / 2, H * 0.3); g.scene = NOTHING; g.boxes = []; g.notes = []; g.strokes = []; g.rough = []; g.front = null; g.lens.by = 0; g.kept = 1; g.lines = 1; g.pan = { x: 0, y: 0 }; g.dolly = 1; g.split = -1e6; g.look = now.current.look; g.turnTo(now.current.look);
        source = next; g.real = false; g.caption = ""; street.pause(); asked = false; passing = -1; g.setSource(next); g.forget(); enterStep("wait"); setWaiting(true); setStep("yours");
      },
      back: () => {
        if (!s) return; const g = s; source = { video: street, packed: true, mirror: false };
        if (!still) g.crumble(W / 2, H * 0.3); g.whole = false; g.gripping = false; g.boxes = []; g.setSource(source); g.forget(); enterStep(still ? "page" : "short"); if (still) arrive(); setStep("page");
      },
    };

    const move = (e: PointerEvent) => {
      if (s && was_ && !still) s.brush(was_.x, was_.y, e.clientX, e.clientY); was_ = { x: e.clientX, y: e.clientY };
      mouse = e.pointerType === "mouse" ? { x: e.clientX, y: e.clientY } : null;
      if (held && held.id === e.pointerId) { const dx = e.clientX - held.x; held.x = e.clientX; if (s?.world.people[0] && !crowd) { s.world.people[0].turn += dx * 0.009; spin = mix(spin, dx * 0.5, 0.3); } }
    };
    // Take hold of them and turn them round.
    const grab = (e: PointerEvent) => { if (at === "page" && !crowd && !still && e.isPrimary && e.button === 0 && !(e.target as Element).closest("button, label, a")) held = { x: e.clientX, id: e.pointerId }; };
    const drop = (e: PointerEvent) => { held = null; if (e.pointerType !== "mouse") was_ = null; };
    const out = () => { mouse = was_ = null; };
    // A phone's address bar coming and going is not a new page.
    const size = () => { if (!thumb || Math.abs(cv.clientWidth - W) > 1 || Math.abs(cv.clientHeight - H) > 160) layout(); else measure(); };
    const gone_ = (e: Event) => { e.preventDefault(); s = null; }, back_ = () => { void again().catch(() => {}); };
    const hidden = () => { last = 0; slow = count = 0; if (at !== "yours" && at !== "wait" && ready && !hold.current) { asked = false; if (document.hidden) street.pause(); else if (crowd) play_(); } if (document.hidden && rec.current) finish.current(); };
    const seen = new ResizeObserver(measure); seen.observe(main);
    addEventListener("pointermove", move); addEventListener("pointerdown", grab); addEventListener("pointerup", drop); addEventListener("pointercancel", drop); document.addEventListener("pointerleave", out); addEventListener("resize", size); document.addEventListener("visibilitychange", hidden);
    cv.addEventListener("webglcontextlost", gone_); cv.addEventListener("webglcontextrestored", back_);
    return () => {
      dead = true; cancelAnimationFrame(raf); seen.disconnect();
      removeEventListener("pointermove", move); removeEventListener("pointerdown", grab); removeEventListener("pointerup", drop); removeEventListener("pointercancel", drop); document.removeEventListener("pointerleave", out); removeEventListener("resize", size); document.removeEventListener("visibilitychange", hidden);
      cv.removeEventListener("webglcontextlost", gone_); cv.removeEventListener("webglcontextrestored", back_);
      gone.abort(); if (street instanceof Reel) street.close(); s?.dispose();
    };
  }, []);

  // The page only scrolls when there is a page to scroll.
  useEffect(() => {
    history.scrollRestoration = "manual";
    document.documentElement.style.overflow = step === "page" ? "" : "hidden";
    return () => { document.documentElement.style.overflow = ""; };
  }, [step]);
  useEffect(() => { hold.current = paused; does.current.hold(paused); }, [paused]);
  // Other words take up another part of the page, and the picture keeps clear of them.
  useEffect(() => { does.current.measure(); }, [lost, letter, step, told]);

  // ── a visitor's own picture ─────────────────────────────────────────────
  const letGo = useCallback(() => {
    turn.current++;
    const c = cam.current; c.stream?.getTracks().forEach((t) => { t.onended = null; t.stop(); }); c.seg?.close(); c.faces?.close(); if (c.url) URL.revokeObjectURL(c.url); cam.current = {};
    const v = own.current; if (v) { v.onended = null; v.pause(); v.srcObject = null; v.removeAttribute("src"); v.load(); }
    setNobody(false);
  }, []);
  useEffect(() => letGo, [letGo]);

  const back = useCallback(() => { rec.current?.r.cancel(); rec.current = null; setRecording(""); setTake(null); letGo(); setTold(""); does.current.back(); }, [letGo]);

  const show = useCallback(async (what: "camera" | File, with_?: number) => {
    const v = own.current!; letGo(); if (with_ !== undefined) setLook(with_);
    const mine = turn.current, late = () => turn.current !== mine;
    const c = cam.current, camera = what === "camera", seg = new Segmenter();
    const drop = () => { c.stream?.getTracks().forEach((t) => { t.onended = null; t.stop(); }); seg.close(); };
    // The part that finds people loads while the browser is asking about the camera.
    const finder = seg.start(); finder.catch(() => {});
    try {
      if (camera) {
        setTold("waiting for your camera. the picture stays on this device.");
        if (!navigator.mediaDevices?.getUserMedia) throw new Error("none");
        c.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing.current, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
        if (late()) { drop(); return; }
        c.stream.getVideoTracks()[0].onended = () => { back(); setTold("the camera stopped."); };
        v.srcObject = c.stream;
      } else { c.url = URL.createObjectURL(what); v.src = c.url; v.loop = true; }
      await starts(v, () => setTold("tap anywhere to start it."));
      if (late()) { drop(); return; }
      c.seg = seg; c.shapes = new Shapes(); c.moves = new Movement(); c.faces = new FaceWatch();
      setFrom(camera ? "camera" : "clip"); setPaused(false); setTold("");
      if (with_ !== undefined) now.current.look = with_;
      does.current.yours({ video: v, packed: false, mirror: camera && facing.current === "user", mask: () => seg.mask });
      await finder;
    } catch (e) {
      if (late()) { drop(); return; }
      const n = (e as Error).name, opened = !!cam.current.seg; seg.close(); letGo(); if (opened) does.current.back();
      setTold(opened ? "the part that finds people did not load. check your connection and try again." : what !== "camera" ? "that file would not play as video. an MP4 or MOV should." : n === "NotAllowedError" ? "the camera was not allowed. you can allow it in the address bar, or choose a clip." : "no camera was found. you can choose a clip instead.");
    }
  }, [back, letGo]);

  // ── keeping it ──────────────────────────────────────────────────────────
  const start = useCallback(async () => {
    const r = new Recorder(canvas.current!), mine = turn.current;
    try { await r.start(); } catch { setRecording(""); setTold("this browser cannot record video. a recent Chrome or Safari can."); return; }
    if (turn.current !== mine) { r.cancel(); return; }
    const v = own.current!; let most = LONGEST.camera;
    if (cam.current.url) { v.loop = false; v.currentTime = 0; v.onended = () => finish.current(); void v.play(); most = Math.min(LONGEST.clip, v.duration || LONGEST.clip); }
    rec.current = { r, from: performance.now(), most }; setRecording("on");
  }, []);
  const record = useCallback(() => { setTold(""); Recorder.prepare(canvas.current!); if (from === "clip") { void start(); return; } setCount(3); setRecording("count"); }, [from, start]);
  useEffect(() => {
    if (recording !== "count") return;
    const id = window.setTimeout(() => { if (count > 1) setCount(count - 1); else void start(); }, 800);
    return () => window.clearTimeout(id);
  }, [recording, count, start]);
  finish.current = () => {
    const r = rec.current; if (!r) return; rec.current = null;
    const v = own.current!; v.onended = null;
    r.r.stop().then((t) => { v.pause(); setTake(t); setRecording(""); }, () => { setRecording(""); setTold("that did not record. try once more."); });
  };
  const again = useCallback(() => {
    setTake((t) => { if (t) URL.revokeObjectURL(t.url); return null; });
    const v = own.current!; if (cam.current.url) { v.loop = true; v.currentTime = 0; } void v.play().catch(() => {});
  }, []);

  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key !== "Escape") return; if (take) again(); else if (step === "yours") { if (recording === "on") finish.current(); else if (recording === "count") setRecording(""); else back(); } else if (step === "intro") does.current.skip(); };
    // Anybody who starts scrolling wants the page.
    const wheel = () => { if (step === "intro") does.current.skip(); };
    addEventListener("keydown", key); addEventListener("wheel", wheel, { passive: true });
    return () => { removeEventListener("keydown", key); removeEventListener("wheel", wheel); };
  }, [take, step, recording, again, back]);

  const broke = CHAPTERS.filter((_, i) => (lost >> i) & 1).length;
  /** Break one of the six, or let it work again. The last one is a letter. */
  const undo = (i: number) => {
    const on = !((lost >> i) & 1); setLost((l) => l ^ (1 << i));
    if (on && CHAPTERS[i].id === "kept") void (navigator.clipboard?.writeText(LETTER) ?? Promise.reject()).then(() => setLetter(""), () => setLetter(LETTER));
  };
  const go = (id: string) => { if (step === "intro") does.current.skip(); if (step === "yours") back(); requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches || step !== "page" ? "auto" : "smooth" })); };
  const clip = (i?: number, name = "choose a clip") => <label className={css.quiet}>{name}<input type="file" accept="video/*" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) void show(f, i); }} /></label>;
  const status = told || (nobody && step === "yours" ? "nobody found, so it is looking at everything and following what moves." : "");

  return (
    <main ref={root} className={css.root} data-step={step}>
      <canvas ref={canvas} className={css.view} aria-hidden="true" />
      <video ref={film} className={css.feed} muted loop playsInline preload="auto" aria-hidden="true" tabIndex={-1} />
      <video ref={own} className={css.feed} muted playsInline aria-hidden="true" tabIndex={-1} />

      {!recording && (
        <nav className={css.top} aria-label="aftertrace">
          <div ref={line} className={css.line} aria-hidden="true">{"=".repeat(420)}</div>
          <button onClick={() => go("street")}>aftertrace</button>
          <button onClick={() => go(CHAPTERS[0].id)}>how it works</button>
          {step === "yours" ? <button onClick={back}>close</button> : <button aria-pressed={paused} onClick={() => setPaused((p) => !p)}>{paused ? "play" : "pause"}</button>}
          <button onClick={() => go("you")}>you</button>
        </nav>
      )}

      {step === "intro" && (
        <div className={css.first} onClick={() => does.current.skip()}>
          <button className={css.quiet} onClick={(e) => { e.stopPropagation(); does.current.skip(); }}>skip</button>
        </div>
      )}

      <div className={css.page} aria-hidden={step !== "page"}>
        <section id="street" data-part className={css.part}>
          <div data-say className={css.say}>
            <h1>see what<br />cameras see</h1>
            <p className={css.lead}>six things a camera has to get right to follow you. and how to break each one.</p>
            <div className={css.acts}><button className={css.main} onClick={() => go(CHAPTERS[0].id)}>show me</button><button className={css.quiet} onClick={() => void show("camera")}>use my camera</button></div>
            {step === "page" && (broken || status) && <p role="status">{broken || status}</p>}
          </div>
        </section>
        {CHAPTERS.map((c, i) => {
          const gone = !!((lost >> i) & 1);
          return (
            <section key={c.id} id={c.id} data-part className={css.part}>
              <div data-say className={css.say}>
                <p className={css.nth}>{i + 1} of {CHAPTERS.length}</p>
                <h2>{gone ? c.lost : c.name}</h2>
                <p className={css.lead} aria-live="polite">{!gone ? c.line : c.id === "kept" && letter ? c.how.replace("a letter is on your clipboard.", "here is a letter.") : c.how}</p>
                {gone && c.id === "kept" && letter && <textarea className={css.letter} readOnly value={letter} aria-label="a letter that asks for the footage" onFocus={(e) => e.target.select()} />}
                <button className={gone ? css.quiet : css.main} onClick={() => undo(i)}>{gone ? c.undo : c.act}</button>
              </div>
            </section>
          );
        })}
        <section id="you" data-part className={css.part}>
          <div data-say className={css.say}>
            {broke > 0 && <p className={css.nth}>you broke {broke} of {CHAPTERS.length}. this is what is left.</p>}
            <h2>now you</h2>
            <p className={css.lead}>turn your camera on and see how easy you are to follow. then make it lose you.</p>
            <div className={css.acts}><button className={css.main} onClick={() => void show("camera")}>use my camera</button>{clip()}</div>
            {step === "page" && status && <p>{status}</p>}
          </div>
        </section>
        <footer className={css.foot}>
          <h2>what helps</h2>
          <ul>{HELPS.map((k) => <li key={k.what}><b>{k.what}</b><span>{k.did}</span>{k.url ? <a href={k.url} target="_blank" rel="noreferrer">{k.name}</a> : <i>{k.name}</i>}</li>)}</ul>
          <p className={css.lead}>nobody is impossible to follow. but every bit of friction counts.</p>
          <p>your picture stays on this device. nothing is uploaded, nothing is kept.</p>
          <p>the street is computer-made. the people who stand are scans by Renderpeople, stood up straight by us. made by Karim.</p>
        </footer>
      </div>

      {step === "yours" && !take && (
        <div className={css.studio} data-rec={recording}>
          {waiting && <p data-yours className={css.wait} role="status">looking for somebody.</p>}
          {recording === "count" && <p className={css.count} role="status">{count}</p>}
          {recording === "on" ? (
            <button className={css.stop} onClick={() => finish.current()}><i><b ref={meter as React.RefObject<HTMLElement>} /></i>stop</button>
          ) : recording === "" && !waiting && (
            <div data-yours className={css.say}>
              <Reading tell={tell} clip={from === "clip"} />
              <div className={css.rail} role="group" aria-label="effects">{LOOKS.map((l, i) => <button key={l.name} aria-pressed={i === look} onClick={() => setLook(i)}>{l.name}</button>)}</div>
              <p className={css.about}>{LOOKS[look].line}</p>
              <div className={css.acts}>
                <button className={css.main} onClick={record}>record</button>
                {from === "camera" && touch && <button className={css.quiet} onClick={() => { facing.current = facing.current === "user" ? "environment" : "user"; void show("camera", look); }}>other camera</button>}
                {clip(look, touch ? "a clip" : undefined)}
              </div>
              <p role="status">{status}</p>
            </div>
          )}
        </div>
      )}
      {take && <Result take={take} name={LOOKS[look].name} touch={touch} again={again} close={back} />}
    </main>
  );
}
