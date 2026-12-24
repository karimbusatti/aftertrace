"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Movement, Shapes, Street, type Seen } from "@/lib/trace/follow";
import { LOOKS } from "@/lib/trace/looks";
import { Recorder, type Take } from "@/lib/trace/recorder";
import { Segmenter } from "@/lib/trace/segment";
import { FAINT, NAME, NOTHING, Stage, WATCH, type Box, type Source } from "@/lib/trace/stage";
import { fetchPerson, type Eye } from "@/lib/trace/world";
import { Result } from "./Result";
import css from "./trace.module.css";

/**
 * AFTERTRACE.
 *
 * Letters come down as the page arrives and get up as the name. The name closes
 * round somebody, the camera goes in through it and all the way round them, and
 * comes to rest where the page begins. Going down the page takes the camera
 * round them again, under one effect after another, and then through them, to
 * everybody else. At the end they all fall down, and what gets up again is you.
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
const HOLD = 1.7, RING = 6.5, PASS = 1.35, LAND = 0.32, LONGEST = { camera: 15, clip: 30 };
/** The page: them, the eight, everybody, and you. */
const CROWD = LOOKS.length + 1, END = CROWD + 1;
/** Where the camera stands for each part of the page: round, up, how far, how high it looks. */
const EYES: [number, number, number, number][] = [
  [0, 0.07, 4.0, 0.93], [0.7, 0.10, 3.7, 0.93], [1.5, 0.04, 2.25, 1.26], [2.3, -0.10, 3.1, 1.02], [3.1, 0.05, 3.7, 0.93],
  [3.9, 0.03, 1.75, 1.42], [4.7, 0.42, 5.0, 0.80], [5.5, 0.05, 4.6, 0.93], [6.28, 0.14, 4.1, 0.95],
];
/** The two who are only there to be told apart. */
const OTHERS = (i: number) => ({ who: i, x: i === 1 ? -0.95 : 1.0, z: i === 1 ? 0.75 : 0.55, turn: i * 2.1, on: 0 });
/** What the first page shows, one after another, a line passing down them each time. */
const SHOWS = [FAINT, 1, 6, 3, 5, 2, 0, 4];
const mix = (a: number, b: number, k: number) => a + (b - a) * k;
const smooth = (v: number, a: number, b: number) => { const k = clamp((v - a) / (b - a)); return k * k * (3 - 2 * k); };

export function Aftertrace(): JSX.Element {
  const canvas = useRef<HTMLCanvasElement>(null), film = useRef<HTMLVideoElement>(null), own = useRef<HTMLVideoElement>(null);
  const root = useRef<HTMLElement>(null), line = useRef<HTMLDivElement>(null), meter = useRef<HTMLElement>(null);
  /** What the page asks of the picture. Filled in once there is one. */
  const does = useRef({ skip: () => {}, yours: (_s: Source) => {}, back: () => {}, wake: () => {} });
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
    const cv = canvas.current!, street = film.current!, main = root.current!;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches, thumb = matchMedia("(pointer: coarse)").matches;
    setTouch(thumb);
    let raf = 0, dead = false, s: Stage | null = null, tracks: Street | null = null, url = "", source: Source = { video: street, packed: true, mirror: false };
    let at: "load" | "name" | "ring" | "short" | "page" | "wait" | "yours" = "load", since = 0, clock = 0, last = 0;
    let got = 0, shown = 0, full = 0, all = false, hurry = false;
    /** Whether the page is among everybody, when the camera left for there, and whether there is a there yet. */
    let crowd = false, passing = -1, ready = false, asked = false;
    /** How fast they turn. A push, or a scroll, adds to it and wears off. */
    let spin = 0, held: { x: number; id: number } | null = null, wasY = 0, lean = { x: 0, y: 0 };
    let scan = { from: FAINT, to: FAINT, at: -9 }, show = 0, eye: Eye | null = null;
    let lockAt = 0, aimAt = 0, subject = -1, arrived = 0, mouse: { x: number; y: number } | null = null;
    let pile = false, fellAt = 0, W = 0, H = 0, sharp = Math.min(2, devicePixelRatio || 1), slow = 0, count = 0, tried = 0, settled = false;
    let tops: number[] = [], says: DOMRect[] = [], beats: [number, number][] = [], told_ = false, met = 0, sheet = 9.4, from = 10;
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
      const type = W <= 640 ? 7 : W > 2300 ? 10 : W > 1800 ? 9 : 8, most = Math.sqrt(6.2e6 / (W * H));
      s.resize(W, H, Math.max(1, Math.min(sharp, most)), type); measure();
    };
    const clear = (r: DOMRect, y: number): [number, number, number, number] => [r.left - 40, r.top - y - 14, r.width + 80, r.height + 40];

    /** Who to follow, and through which effect. */
    const follow = (dt: number, max: number): Seen[] => {
      if (!s) return [];
      const g = s, c = cam.current;
      const seen: Seen[] = c.seg && c.shapes ? (c.seg.ready ? c.shapes.at(g.whole && c.moves ? c.moves.canvas : c.seg.mask, clock) : []) : tracks?.at(street.currentTime) ?? [];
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

    /** Pass a line down them, and leave them under another effect. */
    const pass = (to: number) => { scan = { from: scan.to, to, at: clock }; };
    const under = () => { const g = s!, u = still ? 1 : (clock - scan.at) / 0.85; g.above = scan.to; g.look = u < 1 ? scan.from : scan.to; g.split = u < 1 ? H * (1.08 * u - 0.04) : 1e5; };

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
      g.world.people.forEach((p, i) => { p.turn += dt * (i ? 0.3 * (i % 2 ? -1 : 1) : spin * most); });
      const k = 1 - Math.exp(-dt * 3), m = mouse; lean = { x: mix(lean.x, m ? m.x / W - 0.5 : 0, k), y: mix(lean.y, m ? m.y / H - 0.5 : 0, k) };
    };
    /** A box round each of them, where it really is. */
    const hold_ = (dt: number, on: boolean) => {
      const g = s!, was = g.boxes; g.boxes = [];
      if (on) g.world.people.forEach((p, i) => { const e = g.world.extent(i); if (!e) return; const old = was.find((b) => b.id === i + 1); g.boxes.push({ id: i + 1, ...g.toMemory([e[0] - 10, e[1] - 10, e[2] + 20, e[3] + 20]), look: FAINT, on: still ? 1 : Math.min(1, (old?.on ?? 0) + dt / 0.35), hot: !i }); });
    };
    /** Somebody else stands there too, while they are being told apart. */
    const others = (part: number) => { const p = s!.world.people, on = smooth(part, 5.35, 5.85) * (1 - smooth(part, 6.25, 6.7)); if (p[1]) p[1].on = on; if (p[2]) p[2].on = on; };
    /** What is behind somebody: first through them, then instead of them. */
    const into = (u: number, deep: number) => { const g = s!; g.zoom = Math.exp((0.14 * u + 0.86 * ease(u)) * Math.log(deep)); g.through = clamp((u - 0.12) / 0.36) + clamp((u - 0.62) / 0.34); };
    const meet = () => { const g = s!; crowd = true; g.swap(false); g.boxes = []; g.dolly = 1; g.pan = { x: 0, y: 0 }; g.above = g.look = FAINT; g.split = 1e5; g.dim = 0; subject = -1; met = clock; };
    const alone = () => { const g = s!; crowd = false; g.swap(true); g.boxes = []; g.dim = 0; g.lines = 1; eye = null; };

    const page = (dt: number) => {
      const g = s!, { up, edge, part } = place(), y = scrollY, last_ = tops.length - 1;
      const down = tops[END] - y < H * (pile ? 0.72 : 0.55), there = ready && tops[CROWD] - y < H * 0.58;
      // The street only runs while it is near.
      if (ready && !hold.current) { if (part > CROWD - 1.6 && street.paused && !asked) { asked = true; void street.play().catch(() => {}); } else if (part < CROWD - 1.8 && !street.paused) { street.pause(); asked = false; } }
      if (passing >= 0) {
        const u = clamp((clock - passing) / PASS); into(u, 60); turn_(0);
        if (u < 1) return; passing = -1; g.scene = WATCH;
      }
      if (still) { g.scene = down ? NOTHING : WATCH; if (there !== crowd) { if (there) meet(); else alone(); } }
      else if (!pile && g.scene === WATCH && !g.loosened && (down || (crowd && !there))) { pile = true; fellAt = clock; g.boxes = []; g.crumble(W * 0.6, H * 0.3); }
      else if (pile && !down && clock - fellAt > 1.05) { pile = false; if (there) meet(); else alone(); place(); if (!there) { look(eyeAt(part)); g.above = g.look = up ? Math.min(7, up - 1) : FAINT; } g.gather(WATCH); }
      else if (!pile && there && !crowd && !g.loosened) {
        // Through them, to everybody.
        const e = g.world.extent(0); if (e) { g.leave(g.toMemory(e), 0.5, 0.3); street.currentTime = OPENS; meet(); passing = clock; return; }
      }
      if (pile) { turn_(dt); return; }
      if (!crowd) {
        const to = eyeAt(part), k = still ? 1 : 1 - Math.exp(-dt * 7), e = (eye ??= { ...to });
        for (const n of Object.keys(to) as (keyof Eye)[]) e[n] = mix(e[n], to[n], k);
        turn_(dt); others(part); look(e);
        if (up === 0 && !still && clock - scan.at > 3.1 && edge >= H) { show = (show + 1) % SHOWS.length; pass(SHOWS[show]); }
        const of = (i: number) => (i === 0 ? scan.to : Math.min(7, i - 1));
        if (up === 0 && edge >= H) under(); else { g.above = of(up); g.look = of(up + 1); g.split = edge < H && up + 1 < CROWD ? edge : 1e5; }
        const flat = g.above !== 7 && (g.look !== 7 || edge > H * 0.5); g.lines = flat ? 1 : 0; g.dim = 0;
        g.caption = g.above >= 0 ? LOOKS[g.above].name : "";
        hold_(dt, clock - arrived > 0.1); return;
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

    const arrive = () => { arrived = clock; const g = s!; crowd = false; g.world.gone = 1; g.world.bend = 1; g.world.people[0].on = 1; g.world.dust = 1; if (!g.real) g.swap(true); g.scene = WATCH; if (!eye) look(eyeAt(0)); enterStep("page"); setStep("page"); };

    /** In through the name, and all the way round whoever is standing in it. */
    const round = (t: number, dt: number) => {
      const g = s!, w = g.world, to = eyeAt(0), back = ease(clamp((t - 4.2) / 2.2)), near = W > H * 1.05 ? 1.62 : 2.0, lift = clamp((t - 3.75) / 1.25);
      w.bend = Math.max(0.0001, ease(clamp((t - 0.05) / 2.1))); w.ring -= dt * 0.8 * smooth(t, 0.4, 1.7); w.gone = lift < 1 ? 0 : 1;
      // Once the camera is in, the ring opens so that it can go round inside it. Then it lifts off.
      w.wide = sheet * mix(1, W > H * 1.05 ? 2.6 : 3.9, smooth(t, 0.9, 2.5)); w.middle = 1.25 + 8.5 * lift * lift * lift;
      w.people[0].on = clamp((t - 0.3) / 0.9); w.dust = clamp((t - 0.4) / 1.4);
      const inn = ease(clamp(t / 2.7)), far = Math.exp(mix(Math.log(from), Math.log(near), inn)) * (1 + 0.12 * smooth(t, 2.7, 4.6));
      const y = mix(1.25, mix(1.05, 1.44, smooth(t, 2.2, 4.0)), smooth(t, 0.8, 2.4)), pitch = 0.20 * smooth(t, 0.9, 2.3) - 0.30 * smooth(t, 2.4, 3.9);
      look({ yaw: Math.PI * 2 * (smooth(t, 0.9, 6.4) * 0.6 + ease(clamp((t - 0.9) / 5.5)) * 0.4) + mix(0, to.yaw, back), pitch: mix(pitch, to.pitch, back), far: Math.exp(mix(Math.log(far), Math.log(to.far), back)), x: 0, y: mix(y, to.y, back), z: 0, sx: to.sx * back, sy: to.sy * back });
      turn_(dt, -0.55 * (1 - back) + back);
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
        if (t > HOLD) { g.swap(true); g.scene = WATCH; g.dim = 0; g.boxes = []; g.quiet = []; scan = { from: FAINT, to: FAINT, at: -9 }; sheet = g.world.wide = W > H * 1.05 ? 9.4 : 6.2; from = g.world.start; g.world.middle = 1.25; g.world.gone = 0; g.world.ring = 0; beats = [[2.35, 1], [3.2, 5], [4.05, 0], [4.9, FAINT]]; enterStep("ring"); round(0, 0); }
      } else if (at === "ring") {
        round(t, dt); if (beats.length && t > beats[0][0]) pass(beats.shift()![1]);
        under(); g.lines = 1; hold_(dt, t > 5);
        if (t > 4.7) { if (arrived <= since) arrived = clock; place(); }
        if (t > 5.2 && !told_) { told_ = true; setStep("page"); }
        if (t > RING) { const was = arrived; arrive(); arrived = was; }
      } else if (at === "short") {
        if (t > 0.5) { g.swap(true); arrive(); g.above = g.look = FAINT; g.gather(WATCH); }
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
      kept.forEach((k, i) => { if (!k) return; s!.world.add(i, ...k); s!.world.people[i] = i ? OTHERS(i) : { who: 0, x: 0, z: 0, turn: 0, on: 1 }; });
      s.warm();
      if (at === "page" || at === "yours") { s.scene = WATCH; pile = false; }
      else if (at !== "load") arrive();
    };

    let kept: [ArrayBuffer, ImageBitmap][] = [];
    const begin = async () => {
      let fonts = 0, body = 0; const tell = () => { got = Math.min(1, fonts * 0.3 + body * 0.7); };
      raf = requestAnimationFrame(tick);
      const some = <T,>(p: Promise<T>) => p.then((v) => { fonts += 0.5; tell(); return v; });
      // The letters can come down before there is anybody, but not before there are letters.
      const who = fetchPerson(0, (v) => { body = v; tell(); }); who.catch(() => {});
      await Promise.all([some(document.fonts.load(`500 20px ${mono}`)), some(document.fonts.load(`700 80px ${display}`))]);
      if (dead) return; make();
      kept[0] = await who; if (dead) return;
      const g0 = s as Stage | null; if (g0) { g0.world.add(0, ...kept[0]); g0.swap(true); g0.warm(); g0.swap(false); }
      got = 1; all = true;
      // Everybody else can come while the first one is being looked at.
      void Promise.all([1, 2].map(async (i) => { kept[i] = await fetchPerson(i); const g = s as Stage | null; if (dead || !g) return; g.world.add(i, ...kept[i]); g.world.people[i] = OTHERS(i); })).catch(() => {});
      try {
        const r = await fetch("/street/crowd.mp4"); if (!r.ok) throw new Error(); url = URL.createObjectURL(await r.blob());
      } catch { url = "/street/crowd.mp4"; }
      tracks = await Street.load("/street/crowd.json");
      if (dead) { if (url.startsWith("blob:")) URL.revokeObjectURL(url); return; }
      street.addEventListener("loadeddata", () => { ready = true; }, { once: true });
      street.src = url; street.currentTime = OPENS;
      // A phone saving power will not play anything until it is touched.
      street.play().then(() => { if (!crowd) street.pause(); }, (e) => { if ((e as Error).name === "NotAllowedError") addEventListener("pointerdown", () => { if (!hold.current) void street.play().catch(() => {}); }, { once: true }); });
    };
    begin().catch((e) => { if (at !== "load") return; console.error(e); setBroken("the picture did not load. reload the page, or try a recent Chrome, Safari or Firefox."); setStep("page"); });

    does.current = {
      wake: () => { if (crowd) void street.play().catch(() => {}); },
      skip: () => {
        if (at === "page" || at === "short" || at === "wait" || at === "yours") return;
        if (at === "load" || !s) { hurry = true; return; }
        if (told_) { eye = null; arrive(); return; }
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
        g.whole = false; g.boxes = []; g.setSource(source); g.forget(); alone(); enterStep("page"); setStep("page");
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
    const hidden = () => { last = 0; slow = count = 0; if (at !== "yours" && at !== "wait" && street.src && !hold.current) { if (document.hidden) { street.pause(); asked = false; } else if (crowd) void street.play().catch(() => {}); } if (document.hidden && rec.current) finish.current(); };
    const seen = new ResizeObserver(measure); seen.observe(main);
    addEventListener("pointermove", move); addEventListener("pointerdown", grab); addEventListener("pointerup", drop); addEventListener("pointercancel", drop); document.addEventListener("pointerleave", out); addEventListener("resize", size); document.addEventListener("visibilitychange", hidden);
    cv.addEventListener("webglcontextlost", lost); cv.addEventListener("webglcontextrestored", again);
    return () => {
      dead = true; cancelAnimationFrame(raf); seen.disconnect();
      removeEventListener("pointermove", move); removeEventListener("pointerdown", grab); removeEventListener("pointerup", drop); removeEventListener("pointercancel", drop); document.removeEventListener("pointerleave", out); removeEventListener("resize", size); document.removeEventListener("visibilitychange", hidden);
      cv.removeEventListener("webglcontextlost", lost); cv.removeEventListener("webglcontextrestored", again);
      if (url.startsWith("blob:")) URL.revokeObjectURL(url); s?.dispose();
    };
  }, []);

  // The page only scrolls when there is a page to scroll.
  useEffect(() => {
    history.scrollRestoration = "manual";
    document.documentElement.style.overflow = step === "page" ? "" : "hidden";
    return () => { document.documentElement.style.overflow = ""; };
  }, [step]);
  useEffect(() => { hold.current = paused; const v = film.current; if (!v?.src) return; if (paused) v.pause(); else does.current.wake(); }, [paused]);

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
      await v.play();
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
            <p className={css.small}>nothing you show it is uploaded. the people here are computer-made. made by Karim.</p>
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
