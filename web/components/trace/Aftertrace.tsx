"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Movement, Shapes, Street, type Seen } from "@/lib/trace/follow";
import { Form } from "@/lib/trace/form";
import { LOOKS } from "@/lib/trace/looks";
import { Recorder, type Take } from "@/lib/trace/recorder";
import { Segmenter } from "@/lib/trace/segment";
import { FAINT, FORM, NAME, NOTHING, Stage, WATCH, type Box, type Source } from "@/lib/trace/stage";
import { Result } from "./Result";
import css from "./trace.module.css";

/**
 * AFTERTRACE.
 *
 * It opens on a turning form: everybody who crossed one street, as the paths
 * they took. Go in and it comes apart, falls, gets up as the name, and the way
 * through the name is into that street. Going down the page puts one effect
 * after another over the same people. At the end they all fall down, and what
 * gets up again is you.
 *
 * The picture itself is never shown. Not the street's, and not a visitor's.
 */

type Step = "intro" | "going" | "page" | "yours";
type Rec = "" | "count" | "on";
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
/** The order effects are given out in on the street, most unlike each other first. */
const DEAL = [5, 1, 0, 4, 3, 2, 6];
/** Where the street's camera cuts, in seconds. */
const CUTS = [3.71, 5.42, 9.79, 11.5];
const OPENS = 5.45, LONGEST = { camera: 15, clip: 30 };

/** The street, with how much of it has arrived. Falls back to letting the video load itself. */
async function fetchStreet(url: string, on: (share: number) => void): Promise<string> {
  try {
    const r = await fetch(url), all = Number(r.headers.get("content-length")) || 1.9e6; if (!r.ok || !r.body) throw new Error();
    const parts: BlobPart[] = [], read = r.body.getReader(); let got = 0;
    for (;;) { const { done, value } = await read.read(); if (done) break; parts.push(value); got += value.length; on(Math.min(1, got / all)); }
    return URL.createObjectURL(new Blob(parts, { type: "video/mp4" }));
  } catch { on(1); return url; }
}

export function Aftertrace(): JSX.Element {
  const canvas = useRef<HTMLCanvasElement>(null), film = useRef<HTMLVideoElement>(null), own = useRef<HTMLVideoElement>(null);
  const root = useRef<HTMLElement>(null), line = useRef<HTMLDivElement>(null), meter = useRef<HTMLElement>(null);
  /** What the page asks of the picture. Filled in once there is one. */
  const does = useRef({ enter: (_x?: number, _y?: number, _short?: boolean) => {}, yours: (_s: Source) => {}, back: () => {} });
  const cam = useRef<{ stream?: MediaStream; seg?: Segmenter; shapes?: Shapes; moves?: Movement; found?: number; url?: string }>({});
  const rec = useRef<{ r: Recorder; from: number; most: number } | null>(null), finish = useRef(() => {});
  /** Goes up whenever a picture is let go of, so an answer that comes too late is thrown away. */
  const turn = useRef(0);
  const facing = useRef<"user" | "environment">("user"), hold = useRef(false);

  const [step, setStep] = useState<Step>("intro");
  const [ready, setReady] = useState(false);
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
    let raf = 0, dead = false, s: Stage | null = null, tracks: Street | null = null, form: Form | null = null, url = "", source: Source = { video: street, packed: true, mirror: false };
    let at: "load" | "form" | "fall" | "short" | "name" | "dive" | "page" | "wait" | "yours" = "load", since = 0, clock = 0, last = 0;
    let got = 0, shown = 0, turn = 0.4, drift = 0, push = 0;
    let lockAt = 0, aimAt = 0, subject = -1, arrived = 0, mouse: { x: number; y: number } | null = null;
    let pile = false, fellAt = 0, fallen = still, W = 0, H = 0, sharp = Math.min(2, devicePixelRatio || 1), slow = 0, count = 0, tried = 0, settled = false, cued = false;
    let tops: number[] = [], says: DOMRect[] = [];
    const root0 = getComputedStyle(main), mono = root0.getPropertyValue("--font-mono") || "monospace", display = root0.getPropertyValue("--font-display") || "sans-serif";
    const enterStep = (n: typeof at) => { at = n; since = clock; };

    const measure = () => {
      const y = scrollY; tops = []; says = [];
      main.querySelectorAll<HTMLElement>("[data-part]").forEach((el) => {
        tops.push(el.getBoundingClientRect().top + y);
        const r = el.querySelector("[data-say]")!.getBoundingClientRect(); says.push(new DOMRect(r.left, r.top + y, r.width, r.height));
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

    /** Which effect lies over which part of the page. Part 0 is the street as it is watched; the last is nobody. */
    const lens = () => {
      const g = s!, y = scrollY, n = tops.length;
      g.quiet = []; for (let i = 0; i < n - 1; i++) if (says[i].top - y < H && says[i].bottom - y > 0) g.quiet.push(clear(says[i], y));
      let up = 0; while (up < n - 1 && tops[up + 1] - y <= 0) up++;
      const edge = up < n - 1 ? tops[up + 1] - y : 1e5, of = (i: number) => (i === 0 ? FAINT : i === n - 1 ? 99 : i - 1);
      g.above = of(up); g.look = of(Math.min(n - 1, up + 1)); g.split = edge < H ? edge : 1e5;
      return { up, edge, end: tops[n - 1] - y };
    };
    const page = (dt: number) => {
      const g = s!, { up, edge, end } = lens(), y = scrollY; g.dim = still ? 1 : clamp((clock - arrived - 0.7) / 1.3);
      const down = end < H * (pile ? 0.72 : 0.55);
      if (!pile && !still && g.scene === WATCH && !g.loosened && (down || (!fallen && y > H * 0.08))) { fallen = true; pile = true; fellAt = clock; g.boxes = []; g.crumble(W * 0.6, H * 0.3); }
      else if (pile && !down && clock - fellAt > 1.05) { pile = false; g.gather(WATCH); }
      if (still) g.scene = down ? NOTHING : WATCH;
      if (pile) return;
      const small = W <= 640, seen = follow(dt, clock - arrived < 0.6 ? 0 : g.above === 5 || g.look === 5 ? 8 : up > 0 || small ? 3 : 5);
      // Hold still over somebody and it takes them.
      if (mouse && clock - arrived > 1.2) {
        const m = mouse, p = seen.filter((q) => { const [a, b, w, h] = g.toPage(q); return m.x > a && m.x < a + w && m.y > b && m.y < b + h; }).sort((a, b) => b.y + b.h - a.y - a.h)[0];
        if (p) { if (!g.boxes.some((b) => b.id === p.id)) { if (g.boxes.length > 5) g.boxes.shift(); take_(p); } subject = p.id; aimAt = clock; }
      }
      const alive = g.boxes.find((b) => b.id === subject);
      if (!alive || clock - aimAt > 4.2) { const p = g.boxes.filter((b) => b.on >= 1 && b.id !== subject && (seen.find((q) => q.id === b.id)?.left ?? 0) > 1.6).sort((a, b) => b.h - a.h)[0]; if (p) { subject = p.id; aimAt = clock; } }
      g.boxes.forEach((b) => { b.hot = b.id === subject; });
      const flat = g.above !== 7 && (g.look !== 7 || edge > H);
      g.lines = flat ? 1 : 0; steer(flat ? alive : undefined, dt, up > 0 ? 1.22 : 1.14);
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
        if (shown >= 1) { enterStep("form"); setReady(true); main.dataset.ready = ""; }
      }
      if (!s || (hold.current && at === "page") || now.current.take) return;
      const g = s; clock += dt;
      const t = clock - since, c = cam.current;
      if (at === "form") {
        const say = main.querySelector("[data-first]")?.getBoundingClientRect();
        g.scene = FORM; g.quiet = say ? [[say.left - 24, say.top - 14, say.width + 48, H - say.top + 80]] : [];
        if (!still) { push += (((mouse ? mouse.x / W - 0.5 : 0) * 1.5) - push) * (1 - Math.exp(-dt * 3)); turn += dt * (0.5 + push); drift += dt * 0.42; }
        g.note = t < 2 || still ? null : mouse ? { x: mouse.x + 14, y: mouse.y + 4, text: "click" } : thumb ? { x: W / 2 - 14, y: H * 0.42, text: "tap" } : null;
      } else if (at === "fall" && t > 1.18) {
        g.pan = { x: 0, y: 0 }; g.dolly = 1.16; g.above = FAINT; g.look = FAINT; g.split = 1e5; g.gather(NAME); enterStep("name");
      } else if (at === "short" && t > 1.05) {
        lens(); g.gather(WATCH); arrived = clock; enterStep("page"); setStep("page");
      } else if (at === "name" && t > 1.62) {
        enterStep("dive");
      } else if (at === "dive") {
        const u = clamp(t / 2.3); if (!cued && u > 0.26) { cued = true; street.currentTime = OPENS; }   // the longest shot, from its start
        const e = 0.12 * u + 0.88 * ease(u);
        g.dim = 0; g.scene = NAME; g.zoom = Math.exp(e * Math.log(150)); g.through = clamp((u - 0.30) / 0.34); g.dolly = 1.0 + 0.16 * (1 - e);
        if (u >= 1) { arrived = clock; g.scene = WATCH; enterStep("page"); setStep("page"); }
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
      if (at !== "form") g.note = null;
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
      s.paint = (grid, cols, rows, cw, ch, time) => {
        const t = clock - since, slim = W <= 640, breath = still ? 0.9 : 0.8 + 0.2 * Math.sin(time * 0.37 + 0.6);
        form?.draw(grid, cols, rows, { at: 5.0 + drift, span: slim ? 8.4 : 7.2, turn, wind: 3.7 + (still ? 0 : 1.5 * Math.sin(time * 0.23)), wide: Math.min(cols * 0.45, (H * 0.56) / cw) * breath, thick: 1.05, grow: still ? 1 : clamp((t - 0.1) / 3), time });
        void ch;
      };
      s.warm();
      if (at === "page" || at === "yours") { s.scene = WATCH; pile = false; }
    };

    const begin = async () => {
      const share = { film: 0, rest: 0 }, tell = () => { got = share.film * 0.85 + share.rest * 0.15; };
      raf = requestAnimationFrame(tick);
      const some = <T,>(p: Promise<T>) => p.then((v) => { share.rest += 1 / 3; tell(); return v; });
      const [src, t] = await Promise.all([
        fetchStreet("/street/crowd.mp4", (v) => { share.film = v; tell(); }), some(Street.load("/street/crowd.json")),
        some(document.fonts.load(`500 20px ${mono}`)), some(document.fonts.load(`700 80px ${display}`)),
      ]);
      if (dead) return;
      url = src; tracks = t; form = new Form(t.tracks, t.frames, t.fps, CUTS);
      street.src = src; make(); got = 1;
      street.addEventListener("loadedmetadata", () => { street.currentTime = OPENS; layout(); }, { once: true });
      void street.play().catch(() => {});
    };
    begin().catch((e) => { console.error(e); setBroken("this browser could not draw the moving picture. a recent Chrome, Safari or Firefox can."); setReady(true); setStep("page"); });

    does.current = {
      enter: (x, y, short) => {
        if (at !== "form" || !s) return;
        void street.play().catch(() => {}); if (short || still) street.currentTime = OPENS; s.quiet = []; s.note = null;
        s.pan = { x: 0, y: 0 }; s.dolly = 1; s.above = s.look = FAINT; s.split = 1e5;
        if (still) { s.scene = WATCH; arrived = clock; enterStep("page"); setStep("page"); return; }
        s.crumble(x ?? W / 2, y ?? H * 0.45); if (short) fallen = true; enterStep(short ? "short" : "fall"); setStep("going");
      },
      yours: (next) => {
        if (!s) return; const g = s;
        if (!still && !pile) g.crumble(W / 2, H * 0.3); g.scene = NOTHING; pile = false; g.boxes = []; g.lines = 1; g.pan = { x: 0, y: 0 }; g.dolly = 1; g.split = -1e6; g.look = now.current.look; g.turnTo(now.current.look);
        source = next; g.setSource(next); g.forget(); enterStep("wait"); setWaiting(true); setStep("yours");
      },
      back: () => {
        if (!s) return; const g = s; source = { video: street, packed: true, mirror: false };
        if (still) g.scene = WATCH; else { g.crumble(W / 2, H * 0.3); pile = true; fellAt = clock; }
        g.whole = false; g.boxes = []; g.setSource(source); g.forget(); void street.play().catch(() => {}); enterStep("page"); setStep("page");
      },
    };

    const move = (e: PointerEvent) => { mouse = e.pointerType === "mouse" ? { x: e.clientX, y: e.clientY } : null; };
    const out = () => { mouse = null; };
    // A phone's address bar coming and going is not a new page.
    const size = () => { if (!thumb || Math.abs(cv.clientWidth - W) > 1 || Math.abs(cv.clientHeight - H) > 160) layout(); else measure(); };
    const lost = (e: Event) => { e.preventDefault(); s = null; }, again = () => { if (!dead) make(); };
    const hidden = () => { last = 0; slow = count = 0; if (document.hidden && rec.current) finish.current(); };
    const seen = new ResizeObserver(measure); seen.observe(main);
    addEventListener("pointermove", move); document.addEventListener("pointerleave", out); addEventListener("resize", size); document.addEventListener("visibilitychange", hidden);
    cv.addEventListener("webglcontextlost", lost); cv.addEventListener("webglcontextrestored", again);
    return () => {
      dead = true; cancelAnimationFrame(raf); seen.disconnect();
      removeEventListener("pointermove", move); document.removeEventListener("pointerleave", out); removeEventListener("resize", size); document.removeEventListener("visibilitychange", hidden);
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
  useEffect(() => { hold.current = paused; const v = film.current; if (!v?.src) return; if (paused) v.pause(); else void v.play().catch(() => {}); }, [paused]);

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
  const record = useCallback(() => { setTold(""); if (from === "clip") { void start(); return; } setCount(3); setRecording("count"); }, [from, start]);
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
    const key = (e: KeyboardEvent) => { if (e.key !== "Escape") return; if (take) again(); else if (step === "yours") { if (recording === "on") finish.current(); else if (recording === "count") setRecording(""); else back(); } else if (step === "intro") does.current.enter(undefined, undefined, true); };
    addEventListener("keydown", key); return () => removeEventListener("keydown", key);
  }, [take, step, recording, again, back]);

  const go = (id: string) => { if (step === "intro") does.current.enter(undefined, undefined, true); if (step === "yours") back(); requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches || step !== "page" ? "auto" : "smooth" })); };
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
        <div className={css.first} onClick={(e) => does.current.enter(e.clientX, e.clientY)}>
          <div data-first className={css.say} data-on={ready}>
            <p>every strand is one person crossing a street. aftertrace found them, followed them, and kept the path they took. go in to see how, then try it on yourself.</p>
            <button className={css.main} disabled={!ready} onClick={(e) => { e.stopPropagation(); does.current.enter(); }}>go in</button>
          </div>
        </div>
      )}

      <div className={css.page} aria-hidden={step !== "page"}>
        <section id="street" data-part className={css.part}>
          <div data-say className={css.say}>
            <h1>see what<br />cameras see</h1>
            <p>aftertrace finds the people in a video, follows them, and turns them into surveillance art. scroll for eight ways it can look at somebody, or point it at yourself.</p>
            <div className={css.acts}><button className={css.main} onClick={() => void show("camera")}>use my camera</button>{clip()}</div>
            {step === "page" && <p role="status">{broken || status}</p>}
          </div>
        </section>
        {LOOKS.map((l, i) => (
          <section key={l.name} id={l.name} data-part className={css.part}>
            <div data-say className={css.say}>
              <h2>{l.name}</h2>
              <p className={css.lead}>{l.line}</p>
              <p>{l.how}</p>
              <button className={css.quiet} onClick={() => void show("camera", i)}>try {l.name} on yourself</button>
            </div>
          </section>
        ))}
        <section id="you" data-part className={`${css.part} ${css.end}`}>
          <div data-say className={css.say}>
            <h2>now you</h2>
            <p>turn your camera on and they get up again as you. pick an effect, record it, keep the video.</p>
            <div className={css.acts}><button className={css.main} onClick={() => void show("camera")}>use my camera</button>{clip()}</div>
            {step === "page" && status && <p>{status}</p>}
            <p className={css.small}>your picture is never uploaded. it is looked at on this device and forgotten when you close it. the street is generated: nobody in it exists, and it followed them all the same. made by Karim.</p>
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
