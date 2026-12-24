"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Movement, Shapes, Street, type Seen } from "@/lib/trace/follow";
import { LOOKS } from "@/lib/trace/looks";
import { Recorder, type Take } from "@/lib/trace/recorder";
import { Reel, starts } from "@/lib/trace/reel";
import { Segmenter } from "@/lib/trace/segment";
import { FAINT, NAME, NOTHING, Stage, WATCH, type Box, type Source } from "@/lib/trace/stage";
import { fetchScan, PEOPLE, type Eye, type Person, type Scan } from "@/lib/trace/world";
import { Result } from "./Result";
import css from "./trace.module.css";

/**
 * AFTERTRACE.
 *
 * Letters come down as the page arrives and get up as the name. The camera goes
 * in through the name, past people standing in a room, and round one of them on
 * a block. They fall down, and what gets up out of the heap is a street full of
 * people walking. Going down the page takes the camera through one of those, to
 * somebody turning under one effect after another, and then out to everybody
 * again. At the end they all fall down, and what gets up is you.
 *
 * The picture itself is never shown. Not the street's, and not a visitor's.
 */

type Step = "intro" | "page" | "yours";
type Rec = "" | "count" | "on";
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
/** The order effects are given out in on the street, most unlike each other first. */
const DEAL = [5, 1, 0, 4, 3, 2, 6];
/** Where the street is when the camera comes through. */
const OPENS = 5.45;
const HOLD = 1.75, DIVE = 1.1, ROOM = 2.05, STAND = 2.5, FALL = 1.15, PASS = 1.35, LAND = 0.32, LONGEST = { camera: 15, clip: 30 };
/** The page: the street, the eight, the street again, and you. */
const CROWD = LOOKS.length + 1, END = CROWD + 1;
/** Where the camera stands for each part of the page: round, up, how far, how high it looks. */
const EYES: [number, number, number, number][] = [
  [0, 0.05, 3.7, 0.94], [0.5, 0.05, 3.45, 0.92], [1.0, 0.03, 2.5, 1.22], [1.5, -0.04, 3.2, 0.98], [2.0, 0.04, 3.45, 0.94],
  [2.5, 0.02, 2.1, 1.38], [3.0, 0.16, 4.4, 0.90], [3.5, 0.04, 3.9, 0.92], [4.0, 0.08, 3.1, 0.94], [4.0, 0.08, 3.4, 0.94],
];
/** Who is under each effect, and who is in the room. */
const CAST = [0, 3, 2, 1, 3, 1, 0, 1];
const who = (i: number) => CAST[Math.min(CAST.length - 1, Math.max(0, i))] % PEOPLE.length;
const IN_ROOM = (k: number): Person[] => [
  { who: 0, x: -1.36 * k, z: 0.25, turn: 2.5, on: 1 }, { who: 1, x: 0.02, z: -0.42, turn: 0.35, on: 1 }, { who: 2, x: 1.24 * k, z: 0.2, turn: -1.0, on: 1 }, { who: 3, x: 2.3 * k, z: -2.2, turn: -0.5, on: 1 },
];
const mix = (a: number, b: number, k: number) => a + (b - a) * k;
const smooth = (v: number, a: number, b: number) => { const k = clamp((v - a) / (b - a)); return k * k * (3 - 2 * k); };

export function Aftertrace(): JSX.Element {
  const canvas = useRef<HTMLCanvasElement>(null), film = useRef<HTMLVideoElement>(null), own = useRef<HTMLVideoElement>(null);
  const root = useRef<HTMLElement>(null), line = useRef<HTMLDivElement>(null), meter = useRef<HTMLElement>(null);
  /** What the page asks of the picture. Filled in once there is one. */
  const does = useRef({ skip: () => {}, yours: (_s: Source) => {}, back: () => {}, hold: (_on: boolean) => {} });
  const cam = useRef<{ stream?: MediaStream; seg?: Segmenter; shapes?: Shapes; moves?: Movement; found?: number; url?: string }>({});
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
  const [recording, setRecording] = useState<Rec>(""), [count, setCount] = useState(3);
  const [take, setTake] = useState<Take | null>(null);
  const now = useRef({ look, recording, take }); now.current = { look, recording, take };

  useEffect(() => {
    const cv = canvas.current!, main = root.current!, gone = new AbortController();
    let street: HTMLVideoElement | Reel = film.current!;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches, thumb = matchMedia("(pointer: coarse)").matches;
    setTouch(thumb);
    let raf = 0, dead = false, s: Stage | null = null, tracks: Street | null = null, source: Source = { video: street, packed: true, mirror: false };
    let at: "load" | "name" | "dive" | "room" | "stand" | "heap" | "short" | "page" | "wait" | "yours" = "load", since = 0, clock = 0, last = 0;
    let got = 0, shown = 0, full = 0, all = false, hurry = false;
    /** Whether the page is among everybody, when the camera left for there, and whether there is a there yet. */
    let crowd = false, passing = -1, deep = 60, fine = 0, ready = false, late = false, asked = false;
    /** How fast they turn. A push, or a scroll, adds to it and wears off. */
    let spin = 0, held: { x: number; id: number } | null = null, wasY = 0, lean = { x: 0, y: 0 };
    let eye: Eye | null = null;
    let lockAt = 0, aimAt = 0, subject = -1, arrived = 0, mouse: { x: number; y: number } | null = null;
    let pile = false, fellAt = 0, W = 0, H = 0, sharp = Math.min(2, devicePixelRatio || 1), slow = 0, count = 0, tried = 0, settled = false;
    let tops: number[] = [], says: DOMRect[] = [], met = 0;
    const root0 = getComputedStyle(main), mono = root0.getPropertyValue("--font-mono") || "monospace", display = root0.getPropertyValue("--font-display") || "sans-serif";
    const enterStep = (n: typeof at) => { at = n; since = clock; };

    const measure = () => {
      const y = scrollY; tops = []; says = [];
      main.querySelectorAll<HTMLElement>("[data-part]").forEach((el) => {
        tops.push(el.getBoundingClientRect().top + y);
        const e = el.querySelector("[data-say]")!, r = e.getBoundingClientRect(), wide = Math.max(r.width, e.firstElementChild!.getBoundingClientRect().width); says.push(new DOMRect(r.left, r.top + y, wide, r.height));
      });
    };
    const layout = () => {
      if (!s) return;
      W = cv.clientWidth; H = cv.clientHeight;
      const type = (W <= 640 ? 9.2 : W > 2300 ? 18 : W > 1800 ? 15.5 : 13.4) * mix(1, 0.62, fine), most = Math.sqrt(6.2e6 / (W * H));
      s.resize(W, H, Math.max(1, Math.min(sharp, most)), type); measure();
    };
    const clear = (r: DOMRect, y: number): [number, number, number, number] => [r.left - 40, r.top - y - 14, r.width + 80, r.height + 40];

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
      s!.boxes.push({ id: p.id, x: p.x, y: p.y, w: p.w, h: p.h, look: DEAL.find((d) => !used.has(d)) ?? DEAL[p.id % 7], on: still ? 1 : 0 }); lockAt = clock;
    };
    /** The camera is on a motor: it eases to whoever it has chosen, and holds. */
    const steer = (b: Box | undefined, dt: number, dolly: number) => {
      const k = still ? 0 : 1 - Math.exp(-dt * 1.1), wide = W > 1000, g = s!;
      g.dolly += ((b ? dolly : 1) - g.dolly) * k;
      const to = b ? g.aim(b.x + b.w / 2, b.y + b.h * 0.42, W * (wide ? 0.6 : 0.56), H * (wide ? 0.46 : 0.36), g.dolly) : g.aim(0.5, 0.4, W / 2, H * 0.4, g.dolly);
      g.pan = { x: g.pan.x + (to.x - g.pan.x) * k, y: g.pan.y + (to.y - g.pan.y) * k };
    };

    /** How far down the page is, in parts, and what the words keep clear. */
    const place = () => {
      const g = s!, y = scrollY, n = tops.length;
      g.quiet = []; for (let i = 0; i < n - 1; i++) if (says[i].top - y < H && says[i].bottom - y > 0) g.quiet.push(clear(says[i], y));
      const room = still ? 1 : ease(clamp((clock - arrived) / 0.7)); if (room < 1) g.quiet = g.quiet.map(([a, b, w, h]) => [a - 60, b + h * (1 - room) + 60 * (1 - room), w * room, h * room]);
      let up = 0; while (up < n - 1 && tops[up + 1] - y <= 0) up++;
      const edge = up < n - 1 ? tops[up + 1] - y : 1e5;
      return { up, edge, part: up + (edge < H ? 1 - edge / H : 0) };
    };
    /** The camera, for a place on the page. A narrow page keeps them above the words. */
    const eyeAt = (part: number): Eye => {
      const p = clamp(part, 0, EYES.length - 1), i = Math.min(EYES.length - 2, Math.floor(p)), k = smooth(p - i, 0, 1), [a, b] = [EYES[i], EYES[i + 1]], e = a.map((v, j) => mix(v, b[j], k)), wide = W > H * 1.05;
      return { yaw: e[0] + lean.x * 0.32, pitch: e[1] - lean.y * 0.12, far: e[2] * (wide ? 1 : 1.24), x: 0, y: e[3], z: 0, sx: wide ? 0.34 : 0, sy: wide ? 0.02 : 0.26 };
    };
    const look = (e: Eye) => { const g = s!; Object.assign(g.world.eye, e); g.anchor = 0.5 + e.sx / 2; g.rise = 0.5 - e.sy / 2; };
    /** They turn, all the time. */
    const turn_ = (dt: number, most = 1) => {
      const g = s!, y = scrollY, dy = y - wasY; wasY = y; if (still) return;
      if (!held) spin += (0.62 - spin) * (1 - Math.exp(-dt * 1.5));
      spin = Math.min(9, Math.max(-9, spin + dy * 0.006));
      g.world.people.forEach((p, i) => { p.turn += dt * (i ? 0.3 * (i % 2 ? -1 : 1) : spin * most); }); g.world.table = g.world.people[0]?.turn ?? 0;
      const k = 1 - Math.exp(-dt * 3), m = mouse; lean = { x: mix(lean.x, m ? m.x / W - 0.5 : 0, k), y: mix(lean.y, m ? m.y / H - 0.5 : 0, k) };
    };
    /** A box round each of them, where it really is. */
    const hold_ = (dt: number, on: boolean, hot = true) => {
      const g = s!, was = g.boxes; g.boxes = [];
      if (on) g.world.people.forEach((p, i) => { const e = g.world.extent(i); if (!e || e[0] + e[2] < 0 || e[0] > W) return; const old = was.find((b) => b.id === i + 1); g.boxes.push({ id: i + 1, ...g.toMemory([e[0] - 10, e[1] - 10, e[2] + 20, e[3] + 20]), look: FAINT, on: still ? 1 : Math.min(1, (old?.on ?? 0) + dt / 0.35), hot: hot && !i }); });
    };
    /** Somebody else stands there too, while they are being told apart. */
    const others = (part: number) => { const p = s!.world.people, on = smooth(part, 5.35, 5.85) * (1 - smooth(part, 6.25, 6.7)); if (p[1]) p[1].on = on; if (p[2]) p[2].on = on; };
    /** What is behind the name, or behind somebody: first through them, then instead of them. */
    const into = (u: number, deep: number) => { const g = s!; g.zoom = Math.exp((0.14 * u + 0.86 * ease(u)) * Math.log(deep)); g.through = clamp((u - 0.12) / 0.36) + clamp((u - 0.62) / 0.34); };
    const plain = () => { const g = s!; g.boxes = []; g.dolly = 1; g.pan = { x: 0, y: 0 }; g.above = g.look = FAINT; g.split = 1e5; g.dim = 0; g.lines = 1; g.caption = ""; };
    const meet = () => { crowd = true; plain(); s!.swap(false); subject = -1; met = clock; };
    const alone = () => {
      crowd = false; plain(); const g = s!, w = g.world; g.swap(true); eye = null; w.set = "stand"; w.cut = 1e5; w.dust = 1;
      w.people = [{ who: who(0), x: 0, z: 0, turn: w.table, on: 1 }, { who: 2, x: -1.05, z: 0.7, turn: 2, on: 0 }, { who: 3, x: 1.1, z: 0.5, turn: 4, on: 0 }];
    };
    /** Whether this part of the page is the street. */
    const street_ = () => ready && (tops[1] - scrollY > H * 0.58 || tops[CROWD] - scrollY < H * 0.58);
    const play_ = () => { if (street.paused && !asked) { asked = true; void street.play().catch(() => {}); } };

    const page = (dt: number) => {
      const g = s!, { up, edge, part } = place(), last_ = tops.length - 1;
      const down = tops[END] - scrollY < H * (pile ? 0.72 : 0.55), there = street_();
      // The street only runs while it is near.
      if (ready && !hold.current) { if (crowd || part < 1.4 || part > CROWD - 1.6) play_(); else if (!street.paused) { street.pause(); asked = false; } }
      if (passing >= 0) {
        const u = clamp((clock - passing) / PASS); into(u, deep); if (!crowd) { look(eyeAt(part)); others(part); cast(up, edge); } turn_(crowd ? 0 : dt);
        if (u < 1) return; passing = -1; g.scene = WATCH;
      }
      if (still) { g.scene = down ? NOTHING : WATCH; if (there !== crowd) { if (there) meet(); else alone(); } }
      else if (!pile && g.scene === WATCH && !g.loosened && down) { pile = true; fellAt = clock; g.boxes = []; g.crumble(W * 0.6, H * 0.3); }
      else if (pile && !down && clock - fellAt > 1.05) { pile = false; if (there) meet(); else { alone(); look(eyeAt(part)); cast(up, edge); } g.gather(WATCH); }
      else if (!pile && there !== crowd && !g.loosened) {
        // Through somebody, to whoever is behind them.
        const e = crowd ? null : g.world.extent(0), b = crowd ? [...g.boxes].sort((a, c) => (c.hot ? 9 : c.h) - (a.hot ? 9 : a.h))[0] : e && g.toMemory(e);
        if (b) {
          const wide = g.toPage(b)[2]; deep = Math.min(260, Math.max(40, (5.5 * Math.hypot(W, H)) / wide)); g.leave(b, 0.5, 0.34); passing = clock;
          if (there) { street.currentTime = OPENS; meet(); } else { alone(); look(eyeAt(part)); }
          return;
        }
        if (there) meet(); else alone();
      }
      if (pile) { turn_(dt); return; }
      if (!crowd) {
        const to = eyeAt(part), k = still ? 1 : 1 - Math.exp(-dt * 7), e = (eye ??= { ...to });
        for (const n of Object.keys(to) as (keyof Eye)[]) e[n] = mix(e[n], to[n], k);
        turn_(dt); others(part); look(e); cast(up, edge);
        const flat = g.above !== 7 && (g.look !== 7 || edge > H * 0.5); g.lines = flat ? 1 : 0; g.dim = 0;
        g.caption = g.above >= 0 ? LOOKS[g.above].name : "";
        hold_(dt, true); return;
      }
      g.caption = ""; g.dim = still ? 1 : clamp((clock - met - 0.5) / 1.3); g.above = g.look = up >= last_ ? 99 : FAINT; g.split = 1e5; g.lines = 1;
      const seen = follow(dt, clock - met < 0.4 ? 0 : W <= 640 ? 4 : 6);
      // Hold still over somebody and it takes them.
      if (mouse && clock - met > 1.2) {
        const m = mouse, p = seen.filter((q) => { const [a, b, w, h] = g.toPage(q); return m.x > a && m.x < a + w && m.y > b && m.y < b + h; }).sort((a, b) => b.y + b.h - a.y - a.h)[0];
        if (p) { if (!g.boxes.some((b) => b.id === p.id)) { if (g.boxes.length > 5) g.boxes.shift(); take_(p); } subject = p.id; aimAt = clock; }
      }
      const alive = g.boxes.find((b) => b.id === subject);
      if (!alive || clock - aimAt > 4.2) { const p = g.boxes.filter((b) => b.on >= 1 && b.id !== subject && (seen.find((q) => q.id === b.id)?.left ?? 0) > 1.6).sort((a, b) => b.h - a.h)[0]; if (p) { subject = p.id; aimAt = clock; } }
      g.boxes.forEach((b) => { b.hot = b.id === subject; });
      steer(alive, dt, 1.16);
    };
    /** Who stands there, and under what. Where one part of the page meets the next, so do they. */
    const cast = (up: number, edge: number) => {
      const g = s!, w = g.world, of = (i: number) => (i < 1 ? 0 : Math.min(7, i - 1)), meets = edge < H && up + 1 < CROWD && up > 0;
      g.above = of(up); g.look = meets ? of(up + 1) : of(up); g.split = meets ? edge : 1e5; if (w.people[0]) w.people[0].who = who(of(up)); w.below = who(of(up + 1)); w.cut = meets ? edge : 1e5;
    };

    const arrive = () => { arrived = clock; const g = s!; g.hair = 0.36; if (fine < 1) { fine = 1; layout(); } if (!crowd && !street_()) alone(); else meet(); g.scene = WATCH; place(); if (!g.real) play_(); else look(eyeAt(0)); enterStep("page"); setStep("page"); };

    /** The room. The camera comes in at them, drifts, and is pulled aside. */
    const room = (t: number, dt: number) => {
      const w = s!.world, wide = W > H * 1.05, go = clamp((t - DIVE * 0.55) / (ROOM + DIVE * 0.45)), pull = Math.pow(go, 2.6);
      look({ yaw: mix(-0.10, 0.02, go) + 0.20 * pull, pitch: 0.02, far: mix(wide ? 4.3 : 6.2, wide ? 3.35 : 4.9, 1 - Math.pow(1 - clamp(t / 1.7), 3)), x: 0.86 * pull * (wide ? 1 : 0.6), y: wide ? 0.88 : 0.95, z: 0, sx: 0, sy: 0 });
      w.people.forEach((p, i) => { p.turn += dt * [0.10, -0.06, 0.12, 0.1][i]; });
    };
    /** One of them on a block, and the camera going round. */
    const stand = (t: number) => {
      const wide = W > H * 1.05, aside = (1 - smooth(t, 0.35, 1.15)) * (wide ? 0.46 : 0.22);
      look({ yaw: -2.0 + 1.25 * t + 0.18 * t * t, pitch: 0.02, far: (wide ? 3.95 : 4.6) + 0.12 * t, x: 0, y: 0.98, z: 0, sx: -aside, sy: 0 });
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
        if (!still && !hold.current) s.rain(shown);
        if (shown >= 1 && !hold.current) full += dt;
        if (all && full > (still || hurry ? 0 : LAND)) {
          main.dataset.ready = "";
          if (still || hurry) { if (still) arrive(); else enterStep("short"); }
          else { s.gather(NAME, true); enterStep("name"); }
        }
      }
      if (!s || (hold.current && at !== "wait" && at !== "yours") || now.current.take) return;
      const g = s; clock += dt;
      const t = clock - since, c = cam.current;
      if (at === "name") {
        if (t > HOLD) { plain(); g.swap(true); g.world.set = "room"; g.world.cut = 1e5; g.world.people = IN_ROOM(W > H * 1.05 ? 1 : 0.5); g.quiet = []; g.hair = 0; enterStep("dive"); into(0, 150); room(0, 0); }
      } else if (at === "dive" || at === "room") {
        const all_ = at === "dive" ? t : t + DIVE; room(all_, dt);
        if (at === "dive") { const u = clamp(t / DIVE); into(u, 150); if (u >= 1) { g.scene = WATCH; enterStep("room"); } }
        else { hold_(dt, t > 0.12, false); if (t > ROOM) { alone(); g.world.people[0].who = who(0); g.world.table = g.world.people[0].turn = 0; enterStep("stand"); stand(0); } }
      } else if (at === "stand") {
        stand(t); if (t > 0.5) hold_(dt, true);
        if (t > STAND) { g.boxes = []; g.quiet = []; g.crumble(W * 0.5, H * 0.42); street.currentTime = OPENS; enterStep("heap"); }
      } else if (at === "heap") {
        // It sees them larger and coarser at first. As they fall, it sharpens.
        const f = Math.min(1, Math.floor(clamp((t - 0.22) / 0.62) * 4) / 3); if (f > fine) { fine = f; layout(); }
        if (t > 0.3) { if (arrived <= since) { arrived = clock; setStep("page"); } place(); if (ready) play_(); }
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
        else { follow(dt, 4); g.split = -1e6; g.lines = now.current.look === 7 ? 0 : 1; g.turnTo(now.current.look); steer(undefined, dt, 1); }
      }
      g.frame(dt);
      const r = rec.current;
      if (r) { r.r.frame(); const u = (performance.now() - r.from) / 1000 / r.most; if (meter.current) meter.current.style.transform = `scaleX(${clamp(u)})`; if (u >= 1) finish.current(); }
      // A machine that cannot keep up gets a coarser screen, if that helps. Where it
      // does not, the screen itself is slow (a phone saving power), and sharp is better.
      if ((at === "page" || at === "yours") && !r && !settled && raw < 0.2) {
        slow += raw;
        if (++count === 90) {
          const each = slow / 90; slow = count = 0;
          if (tried) { if (each > tried * 0.85) { sharp = Math.min(2, devicePixelRatio || 1); layout(); } settled = true; }
          else if (each > 0.023 && sharp > 1) { tried = each; sharp = Math.max(devicePixelRatio > 1.5 ? 1.5 : 1, sharp - 0.5); layout(); }
        }
      }
    };

    const make = () => {
      s = new Stage(cv, mono, display); s.setSource(source); layout();
      kept.forEach((k, i) => { if (k) s!.world.add(i, k); });
      s.world.set = "room"; s.world.people = IN_ROOM(1); s.swap(true); s.warm(); s.swap(false);
      if (at === "yours" || at === "wait") { s.scene = WATCH; pile = false; }
      else if (at !== "load") { pile = false; arrive(); }
    };

    /** Where the street comes from. */
    const use = (f: HTMLVideoElement | Reel) => { const ours = source.video === street; street = f; asked = false; if (ours) { source = { video: f, packed: true, mirror: false }; s?.setSource(source); } };
    /** Where pictures cannot be decoded one by one, an ordinary video. Until it runs there is somebody turning in its place. */
    const film_ = () => {
      const v = film.current!; ready = false; use(v); v.src = "/street/crowd.mp4"; v.currentTime = OPENS;
      starts(v, () => { late = true; }, gone.signal).then(() => { if (dead) return; if (!crowd) v.pause(); asked = false; ready = true; }, () => { late = true; });
    };
    const kept: Scan[] = [];
    const begin = async () => {
      let part_ = 0; const all_ = 2 + PEOPLE.length, some = <T,>(p: Promise<T>) => p.then((v) => { got = ++part_ / all_; return v; });
      raf = requestAnimationFrame(tick);
      // The letters can come down before there is anybody, but not before there are letters.
      const people = PEOPLE.map((_, i) => some(fetchScan(i)).then((k) => { kept[i] = k; const g = s as Stage | null; if (!dead && g) g.world.add(i, k); })); people.forEach((p) => p.catch(() => {}));
      await Promise.all([some(document.fonts.load(`400 20px ${mono}`)), some(document.fonts.load(`700 80px ${display}`))]);
      if (dead) return; make();
      await Promise.all(people); if (dead) return; all = true;
      // The street comes while the rest is being looked at.
      tracks = await Street.load("/street/walk.json"); if (dead) return;
      try {
        const reel = await Reel.open("/street/walk.h264", tracks, OPENS); if (dead) { reel.close(); return; }
        reel.lost = () => { reel.close(); film_(); }; use(reel); ready = true;
      } catch { if (!dead) film_(); }
    };
    begin().catch((e) => { if (at !== "load") return; console.error(e); setBroken("the picture did not load. reload the page, or try a recent Chrome, Safari or Firefox."); setStep("page"); });

    does.current = {
      hold: (on) => { asked = false; if (on) street.pause(); else if (crowd) play_(); },
      skip: () => {
        if (at === "page" || at === "short" || at === "wait" || at === "yours") return;
        if (at === "load" || !s) { hurry = true; return; }
        if (at === "heap") return;
        s.quiet = []; s.boxes = []; if (!s.loosened) s.crumble(W / 2, H * 0.45); enterStep("short");
      },
      yours: (next) => {
        if (!s) return; const g = s;
        if (!still && !pile) g.crumble(W / 2, H * 0.3); g.scene = NOTHING; pile = false; g.boxes = []; g.lines = 1; g.pan = { x: 0, y: 0 }; g.dolly = 1; g.split = -1e6; g.look = now.current.look; g.turnTo(now.current.look);
        source = next; g.real = false; g.caption = ""; street.pause(); asked = false; passing = -1; g.setSource(next); g.forget(); enterStep("wait"); setWaiting(true); setStep("yours");
      },
      back: () => {
        if (!s) return; const g = s; source = { video: street, packed: true, mirror: false };
        if (still) g.scene = WATCH; else { g.crumble(W / 2, H * 0.3); pile = true; fellAt = clock; }
        g.whole = false; g.boxes = []; g.setSource(source); g.forget(); if (street_()) meet(); else alone(); enterStep("page"); setStep("page");
      },
    };

    const move = (e: PointerEvent) => {
      mouse = e.pointerType === "mouse" ? { x: e.clientX, y: e.clientY } : null;
      if (held && held.id === e.pointerId) { const dx = e.clientX - held.x; held.x = e.clientX; if (s && !crowd) { s.world.people[0].turn += dx * 0.009; spin = mix(spin, dx * 0.5, 0.3); } }
    };
    // Take hold of them and turn them round.
    const grab = (e: PointerEvent) => { if (at === "page" && !crowd && !still && e.isPrimary && e.button === 0 && !(e.target as Element).closest("button, label, a")) held = { x: e.clientX, id: e.pointerId }; };
    const drop = () => { held = null; };
    const out = () => { mouse = null; };
    // A phone's address bar coming and going is not a new page.
    const size = () => { if (!thumb || Math.abs(cv.clientWidth - W) > 1 || Math.abs(cv.clientHeight - H) > 160) layout(); else measure(); };
    const lost = (e: Event) => { e.preventDefault(); s = null; }, again = () => { if (!dead) make(); };
    const hidden = () => { last = 0; slow = count = 0; if (at !== "yours" && at !== "wait" && ready && !hold.current) { asked = false; if (document.hidden) street.pause(); else if (crowd) play_(); } if (document.hidden && rec.current) finish.current(); };
    const seen = new ResizeObserver(measure); seen.observe(main);
    addEventListener("pointermove", move); addEventListener("pointerdown", grab); addEventListener("pointerup", drop); addEventListener("pointercancel", drop); document.addEventListener("pointerleave", out); addEventListener("resize", size); document.addEventListener("visibilitychange", hidden);
    cv.addEventListener("webglcontextlost", lost); cv.addEventListener("webglcontextrestored", again);
    return () => {
      dead = true; cancelAnimationFrame(raf); seen.disconnect();
      removeEventListener("pointermove", move); removeEventListener("pointerdown", grab); removeEventListener("pointerup", drop); removeEventListener("pointercancel", drop); document.removeEventListener("pointerleave", out); removeEventListener("resize", size); document.removeEventListener("visibilitychange", hidden);
      cv.removeEventListener("webglcontextlost", lost); cv.removeEventListener("webglcontextrestored", again);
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

  // ── a visitor's own picture ─────────────────────────────────────────────
  const letGo = useCallback(() => {
    turn.current++;
    const c = cam.current; c.stream?.getTracks().forEach((t) => { t.onended = null; t.stop(); }); c.seg?.close(); if (c.url) URL.revokeObjectURL(c.url); cam.current = {};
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
      c.seg = seg; c.shapes = new Shapes(); c.moves = new Movement();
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
          <button onClick={() => go(LOOKS[0].name)}>effects</button>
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
            <p className={css.lead}>people in video, turned into surveillance art.</p>
            <div className={css.acts}><button className={css.main} onClick={() => void show("camera")}>use my camera</button>{clip()}</div>
            {step === "page" && <p role="status">{broken || status}</p>}
          </div>
        </section>
        {LOOKS.map((l, i) => (
          <section key={l.name} id={l.name} data-part className={css.part}>
            <div data-say className={css.say}>
              <h2>{l.name}</h2>
              <p className={css.lead}>{l.line}</p>
              <button className={css.quiet} aria-label={`try ${l.name} on yourself`} onClick={() => void show("camera", i)}>try it</button>
            </div>
          </section>
        ))}
        <section id="everybody" data-part className={css.part}><div data-say className={css.say}><h2>everybody</h2></div></section>
        <section id="you" data-part className={`${css.part} ${css.end}`}>
          <div data-say className={css.say}>
            <h2>now you</h2>
            <div className={css.acts}><button className={css.main} onClick={() => void show("camera")}>use my camera</button>{clip()}</div>
            {step === "page" && status && <p>{status}</p>}
            <p className={css.small}>nothing you show it is uploaded. the street is computer-made, the people who turn are scans by Renderpeople. made by Karim.</p>
          </div>
        </section>
      </div>

      {step === "yours" && !take && (
        <div className={css.studio} data-rec={recording}>
          {waiting && <p data-yours className={css.wait} role="status">looking for somebody.</p>}
          {recording === "count" && <p className={css.count} role="status">{count}</p>}
          {recording === "on" ? (
            <button className={css.stop} onClick={() => finish.current()}><i><b ref={meter as React.RefObject<HTMLElement>} /></i>stop</button>
          ) : recording === "" && !waiting && (
            <div data-yours className={css.say}>
              <h2>{LOOKS[look].name}</h2>
              <p>{LOOKS[look].line}</p>
              <div className={css.rail} role="group" aria-label="effects">{LOOKS.map((l, i) => <button key={l.name} aria-pressed={i === look} onClick={() => setLook(i)}>{l.name}</button>)}</div>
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
