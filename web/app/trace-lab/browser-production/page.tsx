"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { effectById, publicEffects, transitionBetween, type EffectDefinition } from "@/lib/registry";
import { PreviewStore, DEFAULT_PROXY, plainly, type PreviewState } from "@/lib/registry/preview";
import { framingStyle, setFraming } from "@/lib/framing";
import { FieldStack, cellScaleFor, cellSize, maxCellsFor, type FieldStackHandle } from "./field-stack";
import { Intro } from "./intro";
import { Decode } from "./decode";
import {
  cameraAvailable, canRecord, closeCamera, openCamera, record, MAX_RECORD_S,
  type Facing, type Recording,
} from "./camera";
import { makeVideo, exportFilename, type RenderProgress, type RenderOutcome } from "./render";

/**
 * THE EFFECT BROWSER — production candidate.
 *
 * Additive: nothing here is wired to the homepage. It exists to be looked at
 * and approved before it replaces anything.
 *
 * The screen is the visitor's own footage, read by one machine at a time. Two
 * rules follow from that and they are the reason this is not a filter app:
 *
 *   THE OUTPUT IS THE PAGE. No cards, no thumbnails, no grid, no settings
 *   panel. Type sits above the image, never over it, and at rest there is no
 *   chrome at all — the name arrives on the cut and leaves after 1.4s, and the
 *   sentence appears only after 2.6 seconds of stillness.
 *
 *   NOTHING SHOWS THE MACHINERY. Which effect is a character field and which
 *   is a Python render is an implementation detail. The visitor sees a
 *   perception; the only thing that ever betrays the difference is that some
 *   perceptions leave residue when they go and some cut, which is true and is
 *   worth showing.
 *
 * Nothing here knows how many effects there are. The rail is
 * `publicEffects()`, the index is `i + 1 / effects.length`, and curating the
 * set is a change to the registry.
 */

const SWIPE_PX = 44;
/** The name is on screen this long after a cut, then goes. */
const NAME_MS = 1400;
/** Stillness before the human sentence arrives. */
const SENTENCE_MS = 2600;
/** Time on one perception before the action surfaces. */
const ENGAGED_MS = 4000;

/**
 * OUTPUT.
 *
 * The browsing box is the frame — see `lib/framing` and the note in the trace
 * field exporter. The scale adds pixels to the same picture; it does not
 * re-compose it. 30 seconds is a ceiling, not a length: both engines render
 * the whole clip and stop when it does.
 */
const EXPORT_SCALE = 2;
const EXPORT_FPS = 24;
const EXPORT_MAX_SECONDS = 30;

/** The finished work has the screen entirely to itself for this long. */
const RESULT_HOLD_MS = 1800;
/** How long the treatment takes to give way when Inspect is entered. */
const INSPECT_HANDOVER_MS = 420;

/**
 * The crop, in CSS, for the raw footage only.
 *
 * The fields crop inside `placeFrame` and the server is now told the same
 * rectangle, so stills, proxies and finished renders arrive already framed.
 * The untreated clip is the one thing still shown raw, and holding for the
 * original must not change the framing as well as the treatment — otherwise
 * the one gesture the browser is built around compares two different pictures.
 */


const CLIPS: Record<string, string> = {
  cctv: "/lab/cctv.mp4",
  portrait: "/lab/portrait.mp4",
  subject: "/lab/subject.mp4",
};

type Departing = { effect: EffectDefinition; key: number; residue: boolean };

/**
 * MAKE VIDEO, and everything after it.
 *
 * The selection is copied into this state and never read from the browser
 * again: the source, the perception, the value it was altered to and the box
 * it was framed in are all fixed the moment the visitor asks for a file. Two
 * engines produce it; one contract carries it.
 */
type Job =
  | { state: "idle" }
  | { state: "working"; effect: EffectDefinition; alter: number; p: RenderProgress }
  | { state: "done"; effect: EffectDefinition; alter: number; out: RenderOutcome; name: string; at: number }
  | { state: "failed"; effect: EffectDefinition; alter: number; message: string };

export default function BrowserProduction() {
  const effects = useMemo(() => publicEffects(), []);
  const [i, setI] = useState(0);
  const [alterById, setAlterById] = useState<Record<string, number>>({});
  const [altering, setAltering] = useState(false);
  const [alterEcho, setAlterEcho] = useState(0);
  const [dragging, setDragging] = useState(false);
  const [departing, setDeparting] = useState<Departing | null>(null);
  const [cutAt, setCutAt] = useState(() => Date.now());
  const [lastInput, setLastInput] = useState(() => Date.now());
  const [now, setNow] = useState(() => Date.now());
  const [engaged, setEngaged] = useState(false);
  const [preview, setPreview] = useState<PreviewState>({ phase: "source" });
  const [chrome, setChrome] = useState(true);
  const [stage, setStage] = useState({ w: 390, h: 844 });
  // The opening plays on every visit to this route; `?intro=0` skips it for
  // development and review.
  const [intro, setIntro] = useState(true);
  // The fields stay unmounted while the opening covers them: nothing reads
  // the footage until the visitor taps, which still leaves the take three
  // seconds to fill TRACE before the cover lifts.
  const [begun, setBegun] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [debug, setDebug] = useState(false);
  // Review switches while the look is being chosen: the strength of the
  // footage under the reading, and the speed the footage plays at.
  const [ground, setGround] = useState(0);
  const [rate, setRate] = useState(1);
  const [renderer, setRenderer] = useState<"row" | "canvas">("row");
  const [clip, setClip] = useState(CLIPS.cctv);
  /**
   * Where the picture comes from. The demo street, the visitor's camera live,
   * or a clip they recorded or chose. Fields are keyed on it, because the
   * framing they set up with follows the source.
   */
  const [source, setSource] = useState<"demo" | "live" | "own">("demo");
  const [live, setLive] = useState<{ stream: MediaStream; facing: Facing } | null>(null);
  const [recAt, setRecAt] = useState(0);
  const [touchDevice, setTouchDevice] = useState(false);
  const [camError, setCamError] = useState("");
  const recRef = useRef<Recording | null>(null);
  const ownUrl = useRef<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const captureRef = useRef<HTMLInputElement>(null);
  const [stats, setStats] = useState({ cells: 0, ms: 0, layers: 0, swipeMs: 0, alterMs: 0 });
  const [job, setJob] = useState<Job>({ state: "idle" });
  const [inspectAt, setInspectAt] = useState(0);
  /**
   * When the finished video first had a frame to show.
   *
   * A file is not a picture until the decoder says so. Cutting to the result
   * the instant the encoder returned put a black frame on screen between the
   * live perception and the finished one — the browser's only visible flash.
   * The last live state holds until there is genuinely something to replace
   * it with, and the seconds the work has to itself start from then.
   */
  const [resultReady, setResultReady] = useState(0);

  const videoRef = useRef<HTMLVideoElement>(null);
  const proxyRef = useRef<HTMLVideoElement>(null);
  const stackRef = useRef<FieldStackHandle>(null);
  const storeRef = useRef<PreviewStore | null>(null);
  const blobRef = useRef<Promise<Blob | null> | null>(null);
  const mountKey = useRef(0);
  const apiRef = useRef("");
  const abortRef = useRef<AbortController | null>(null);

  const getVideo = useCallback(() => videoRef.current, []);
  const cellScale = cellScaleFor(stage.w, stage.h);
  const maxCells = maxCellsFor(stage.w, stage.h);

  const effect = effects[i];
  const alter = alterById[effect.id] ?? effect.alter?.value ?? 0;

  // The store notifies without arguments, so the listener has to know which
  // perception is on screen RIGHT NOW. Reading it from the closure captured
  // when the store was built meant every notification reported the state of
  // whatever effect had been showing at mount — so a proxy could finish and
  // the screen would keep showing the untreated source.
  const focusRef = useRef<{ effect: EffectDefinition; alter: number }>({ effect, alter });
  focusRef.current = { effect, alter };

  // ── config ────────────────────────────────────────────────────────────
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const n = (k: string, d: number) => {
      const v = Number(q.get(k));
      return Number.isFinite(v) && v > 0 ? v : d;
    };
    // The stage IS the screen. `?w=&h=` pins it for review at a fixed device
    // size; otherwise it follows the viewport, so a phone gets the whole of
    // itself and nothing is letterboxed.
    const pinned = q.has("w") && q.has("h");
    if (pinned) setStage({ w: n("w", 390), h: n("h", 844) });
    if (q.get("bare") === "1") setChrome(false);
    if (q.get("intro") === "0") setIntro(false);
    if (q.get("debug") === "1") setDebug(true);
    if (q.has("ground")) setGround(Math.max(0, Math.min(1, Number(q.get("ground")) || 0)));
    if (q.get("renderer") === "canvas") setRenderer("canvas");
    if (q.has("rate")) setRate(Math.max(0.25, Math.min(1, Number(q.get("rate")) || 1)));
    setTouchDevice(!window.matchMedia("(hover: hover)").matches);
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(mq.matches);
    const onMotion = () => setReducedMotion(mq.matches);
    mq.addEventListener?.("change", onMotion);
    const fit = () => {
      if (!pinned) setStage({ w: window.innerWidth, h: window.innerHeight });
    };
    fit();
    window.addEventListener("resize", fit);
    window.addEventListener("orientationchange", fit);
    const c = q.get("clip");
    if (c && CLIPS[c]) setClip(CLIPS[c]);
    const e = q.get("e");
    const idx = effects.findIndex((x) => x.id === e);
    if (idx >= 0) setI(idx);
    return () => {
      mq.removeEventListener?.("change", onMotion);
      window.removeEventListener("resize", fit);
      window.removeEventListener("orientationchange", fit);
    };
  }, [effects]);

  // ── the source, and a copy of it the server can be given ──────────────
  useEffect(() => {
    const api = new URLSearchParams(window.location.search).get("api")
      || process.env.NEXT_PUBLIC_API_URL
      || "http://localhost:8000";
    const base = api.endsWith("/api") ? api : `${api}/api`;
    apiRef.current = base;
    const store = new PreviewStore(
      base,
      () => blobRef.current ?? Promise.resolve(null),
      { ...DEFAULT_PROXY, aspect: stage.w / stage.h, outEdge: stage.h },
    );
    storeRef.current = store;
    const off = store.subscribe(() => {
      const f = focusRef.current;
      setPreview(store.stateFor(f.effect, f.alter));
    });
    // The same bytes the visitor is watching, kept ready for the server.
    blobRef.current = fetch(clip).then((r) => r.blob()).catch(() => null);
    return () => { off(); store.dispose(); storeRef.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [clip, stage.w, stage.h]);

  // Ask for a reading of the effect actually being looked at.
  //
  // Nothing is asked for while the value is still moving. A drag crosses
  // twenty steps, and a server that was sent all twenty would spend its time
  // rendering nineteen pictures nobody will ever see. The field effects have
  // no such problem — they answer the drag on the next frame — so this costs
  // only the perceptions that were always going to have to wait.
  useEffect(() => {
    const store = storeRef.current;
    if (!store) return;
    setPreview(store.stateFor(effect, alter));
    if (effect.preview.kind !== "server" || dragging) return;
    const t = window.setTimeout(() => void store.focus(effect, alter), 140);
    return () => window.clearTimeout(t);
  }, [effect, alter, dragging]);

  useEffect(() => {
    if (videoRef.current) videoRef.current.playbackRate = rate;
  }, [rate, clip]);

  // Autoplay does not start in a document that reports itself hidden, and a
  // paused decoder renders every field black.
  useEffect(() => {
    const t = setInterval(() => {
      for (const v of [videoRef.current, proxyRef.current]) {
        if (v && v.readyState >= 2 && v.paused) v.play().catch(() => {});
      }
    }, 400);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    const t = setInterval(() => {
      setNow(Date.now());
      const s = stackRef.current?.stats();
      if (s) setStats((p) => ({ ...p, ...s }));
    }, 200);
    return () => clearInterval(t);
  }, []);

  // ── moving between perceptions ────────────────────────────────────────
  const go = useCallback((delta: number) => {
    const t0 = performance.now();
    setI((prev) => {
      const next = (prev + delta + effects.length) % effects.length;
      if (next === prev) return prev;
      const from = effects[prev];
      const to = effects[next];
      const kind = transitionBetween(from, to);
      if (kind === "residue" && stackRef.current) {
        stackRef.current.release();
        mountKey.current += 1;
        setDeparting({ effect: from, key: mountKey.current, residue: true });
        window.setTimeout(() => setDeparting(null), 700);
      } else {
        setDeparting(null);
      }
      return next;
    });
    setAltering(false);
    setEngaged(false);
    setCutAt(Date.now());
    setLastInput(Date.now());
    setStats((p) => ({ ...p, swipeMs: +(performance.now() - t0).toFixed(2) }));
  }, [effects]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") go(1);
      else if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
        e.preventDefault();
        nudge(e.key === "ArrowUp" ? 1 : -1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [go, effect, alter]);

  const nudge = useCallback((dir: number) => {
    const a = effect.alter;
    if (!a) return;
    const t0 = performance.now();
    setAlterById((prev) => ({
      ...prev,
      [effect.id]: Math.min(a.max, Math.max(a.min, +((alter + dir * a.step).toFixed(4)))),
    }));
    setAlterEcho(Date.now());
    setLastInput(Date.now());
    setStats((p) => ({ ...p, alterMs: +(performance.now() - t0).toFixed(2) }));
  }, [effect, alter]);

  // ── the visitor's camera ─────────────────────────────────────────────
  const startCamera = useCallback(async (facing: Facing = "user") => {
    setCamError("");
    try {
      const stream = await openCamera(facing);
      closeCamera(live?.stream);
      setFraming("own");
      setLive({ stream, facing });
      setSource("live");
      setAltering(false);
      setEngaged(true);
      setCutAt(Date.now());
    } catch (err) {
      const name = err instanceof DOMException ? err.name : "";
      setCamError(
        name === "NotAllowedError" ? "no camera \u2014 not allowed"
          : name === "NotFoundError" ? "no camera \u2014 none found"
            : "no camera \u2014 it could not be opened"
      );
    }
  }, [live]);

  /** A file the visitor recorded or chose becomes the source. */
  const adoptClip = useCallback((blob: Blob): string => {
    if (ownUrl.current) URL.revokeObjectURL(ownUrl.current);
    const url = URL.createObjectURL(blob);
    ownUrl.current = url;
    blobRef.current = Promise.resolve(blob);
    setFraming("own");
    setClip(url);
    setSource("own");
    setEngaged(true);
    setCutAt(Date.now());
    return url;
  }, []);

  const closeLive = useCallback(() => {
    recRef.current?.stop();
    closeCamera(live?.stream);
    setLive(null);
    setRecAt(0);
    if (source === "live") {
      // Back to whatever was there before the camera opened.
      const own = !!ownUrl.current && clip === ownUrl.current;
      setFraming(own ? "own" : "demo");
      setSource(own ? "own" : "demo");
    }
  }, [live, source, clip]);

  const toggleRecord = useCallback(async () => {
    if (!live) return;
    if (recRef.current) { recRef.current.stop(); return; }
    const r = record(live.stream);
    recRef.current = r;
    setRecAt(Date.now());
    try {
      const blob = await r.done;
      const mirror = live.facing === "user";
      closeCamera(live.stream);
      setLive(null);
      // Straight into the perception that was on screen while filming: the
      // visitor chose the treatment, then filmed into it.
      void makeRef.current(adoptClip(blob), { mirror });
    } catch (err) {
      setCamError(`not recorded \u2014 ${err instanceof Error ? err.message : "the recording failed"}`);
    } finally {
      recRef.current = null;
      setRecAt(0);
    }
  }, [live, adoptClip]);

  // The camera is released with the page.
  useEffect(() => () => { recRef.current?.stop(); }, []);
  useEffect(() => () => { closeCamera(live?.stream); }, [live]);
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    if (live) {
      v.srcObject = live.stream;
      v.play().catch(() => {});
    }
  }, [live]);

  // ── make video ────────────────────────────────────────────────────────
  const make = useCallback(async (from?: unknown, opts?: { mirror?: boolean }) => {
    if (job.state === "working") return;
    // LOCK. Everything the file depends on is copied here and nothing below
    // reads the browser's live state again — swiping away mid-render cannot
    // change what is being made. A recording that has only just finished is
    // passed in directly, because the state holding it has not landed yet.
    const src = typeof from === "string" ? from : clip;
    const locked = { effect, alter, clip: src, w: stage.w, h: stage.h, mirror: !!opts?.mirror };
    const ac = new AbortController();
    abortRef.current = ac;
    setAltering(false);
    setJob({ state: "working", effect: locked.effect, alter: locked.alter, p: { phase: "preparing" } });
    try {
      const out = await makeVideo({
        effect: locked.effect,
        alter: locked.alter,
        source: () => blobRef.current ?? Promise.resolve(null),
        sourceUrl: locked.clip,
        apiBase: apiRef.current,
        cssWidth: locked.w,
        cssHeight: locked.h,
        // Twice the browsing box on a phone; on a monitor the box is already
        // large, and a 2x file would be past any sensible size or level.
        scale: Math.min(EXPORT_SCALE, 1920 / Math.max(locked.w, locked.h)),
        cellScale: cellScaleFor(locked.w, locked.h),
        maxCells: maxCellsFor(locked.w, locked.h),
        fps: EXPORT_FPS,
        seconds: EXPORT_MAX_SECONDS,
        mirror: locked.mirror,
        signal: ac.signal,
        onProgress: (p) => setJob((j) => (j.state === "working" ? { ...j, p } : j)),
      });
      if (ac.signal.aborted) return;
      setJob({
        state: "done",
        effect: locked.effect,
        alter: locked.alter,
        out,
        // Named once, so the file keeps the same name however often it is saved.
        name: exportFilename(locked.effect),
        at: Date.now(),
      });
    } catch (err) {
      if (ac.signal.aborted) { setJob({ state: "idle" }); return; }
      setJob({
        state: "failed",
        effect: locked.effect,
        alter: locked.alter,
        message: plainly(err),
      });
    }
  }, [job.state, effect, alter, clip, stage.w, stage.h]);
  const makeRef = useRef(make);
  makeRef.current = make;

  const stop = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setJob({ state: "idle" });
  }, []);

  /**
   * SAVE.
   *
   * The blob handed back by the render — the full-size file, not the browsing
   * proxy and not anything re-captured from the screen. There is only ever one
   * finished article and this is it.
   */
  const save = useCallback(() => {
    if (job.state !== "done") return;
    const a = document.createElement("a");
    a.href = job.out.url;
    a.download = job.name;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }, [job]);

  // Backgrounding the tab must not orphan a render. Nothing to do on hide —
  // the encoder is not driven by rAF — but a URL handed out must be revoked
  // when the result is replaced, or a long session leaks whole videos.
  const lastUrl = useRef<string | null>(null);
  useEffect(() => {
    const url = job.state === "done" ? job.out.url : null;
    // Only a REPLACEMENT resets the hold. Doing it unconditionally raced the
    // video's own `loadeddata` and could zero a result that was already up.
    if (lastUrl.current && url !== lastUrl.current) { setResultReady(0); setInspectAt(0); }
    if (lastUrl.current && lastUrl.current !== url) URL.revokeObjectURL(lastUrl.current);
    lastUrl.current = url;
  }, [job]);

  // ── one gesture surface: tap, swipe, and alter-drag ──────────────────
  const g = useRef({ x: 0, y: 0, id: -1, timer: 0, moved: false, base: 0 });

  const onDown = (e: React.PointerEvent) => {
    if (intro || job.state === "working" || job.state === "done") return;
    const s = g.current;
    s.x = e.clientX; s.y = e.clientY; s.id = e.pointerId;
    s.moved = false; s.base = alter;
    setLastInput(Date.now());
    window.clearTimeout(s.timer);
  };

  const onMove = (e: React.PointerEvent) => {
    const s = g.current;
    if (s.id !== e.pointerId) return;
    const dx = e.clientX - s.x;
    const dy = e.clientY - s.y;
    if (Math.abs(dx) > 10 || Math.abs(dy) > 10) {
      s.moved = true;
      window.clearTimeout(s.timer);
    }
    // In alter mode the whole screen is the control: drag up for more.
    if (altering && effect.alter) {
      const a = effect.alter;
      const span = a.max - a.min;
      const next = s.base + (-dy / (stage.h * 0.55)) * span;
      const snapped = Math.round(next / a.step) * a.step;
      setAlterById((prev) => ({
        ...prev,
        [effect.id]: Math.min(a.max, Math.max(a.min, +snapped.toFixed(4))),
      }));
      setDragging(true);
      setAlterEcho(Date.now());
      setLastInput(Date.now());
    }
  };

  const onUp = (e: React.PointerEvent) => {
    const s = g.current;
    if (s.id !== e.pointerId) return;
    window.clearTimeout(s.timer);
    const dx = e.clientX - s.x;
    const dy = e.clientY - s.y;
    if (!altering && Math.abs(dx) > SWIPE_PX && Math.abs(dx) > Math.abs(dy)) {
      go(dx < 0 ? 1 : -1);
    } else if (altering && !s.moved) {
      // A tap on the image with no drag leaves the mode. Release commits
      // whatever the drag arrived at; there is nothing to confirm.
      setAltering(false);
    } else if (!s.moved) {
      // A plain tap asks for the controls. Nothing is hidden behind a gesture
      // that has to be discovered.
      setEngaged(true);
    }
    setDragging(false);
    s.id = -1;
    setLastInput(Date.now());
  };

  // ── what the chrome is doing right now ────────────────────────────────
  const sinceCut = now - cutAt;
  const sinceInput = now - lastInput;
  const showName = sinceCut < NAME_MS && !altering;
  const showSentence = sinceInput > SENTENCE_MS && !altering
    && job.state === "idle";
  // The readout exists only while the value is being manipulated, and for a
  // moment afterwards so the committed value can be read.
  const showReadout = altering && (dragging || now - alterEcho < 1400);
  useEffect(() => {
    if (sinceCut > ENGAGED_MS) setEngaged(true);
  }, [sinceCut]);

  // ── what the job is doing to the screen ───────────────────────────────
  const working = job.state === "working";
  const result = job.state === "done" ? job : null;
  const resultShown = !!result && resultReady > 0;
  // The finished work is alone for RESULT_HOLD_MS. Nothing is counted down and
  // nothing is announced; the two words simply arrive.
  const showFork = resultShown && now - resultReady > RESULT_HOLD_MS;
  const inspecting = resultShown && inspectAt > 0;
  const handedOver = inspecting && now - inspectAt > INSPECT_HANDOVER_MS;
  // The bridge reads the same footage the treatment was made from, through the
  // perception the whole piece is named for.
  const traceEffect = useMemo(() => effectById("trace"), []);

  const isServer = effect.preview.kind === "server";
  const proxyUrl = preview.url;
  const stillUrl = preview.stillUrl;
  // Three stages, in order of how much the machine has managed to say.
  // Source until it has rendered anything; a real frame of the real effect as
  // soon as one exists; the moving proxy when it arrives. Each hand-over is a
  // hard cut — nothing dissolves.
  const showingSource = isServer && !proxyUrl && !stillUrl;
  const showingStill = isServer && !proxyUrl && !!stillUrl;

  return (
    <main
      style={{
        ...S.page,
        // The one size knob: 1 on a phone, about 1.3 on a laptop, 1.6 at most.
        ["--ui" as string]: String(Math.min(1.6, Math.max(1, 0.78 + stage.w / 2600))),
      }}
    >
      <div
        style={{ ...S.stage, width: stage.w, height: stage.h }}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
        onContextMenu={(e) => e.preventDefault()}
      >
        <input
          ref={captureRef}
          type="file"
          accept="video/*"
          capture="user"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f) void makeRef.current(adoptClip(f), { mirror: true });
          }}
        />
        <input
          ref={fileRef}
          type="file"
          accept="video/*"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (!f) return;
            if (live) { closeCamera(live.stream); setLive(null); }
            void makeRef.current(adoptClip(f));
          }}
        />

        {/* ── the image ─────────────────────────────────────────────── */}
        <div style={{ ...S.frame, transform: live?.facing === "user" ? "scaleX(-1)" : undefined }}>
          <video
            key={live ? "live" : clip}
            ref={videoRef}
            src={live ? undefined : clip}
            muted loop={!live} playsInline autoPlay preload="auto" aria-hidden="true"
            onLoadedMetadata={(e) => { e.currentTarget.playbackRate = rate; }}
            style={{
              ...S.media, ...(framingStyle() as React.CSSProperties),
              // Held, or standing in for a reading that has not arrived, the
              // footage is shown as it is. Otherwise it may lie under the
              // reading as a faint grey ground.
              opacity: showingSource ? 1 : ground,
              filter: showingSource ? "none" : "grayscale(1) contrast(1.05) brightness(0.8)",
            }}
          />

          {showingStill && (
            <img
              key={stillUrl}
              src={stillUrl}
              alt=""
              aria-hidden="true"
              style={{ ...S.media, ...(framingStyle() as React.CSSProperties), opacity: 1 }}
            />
          )}

          {proxyUrl && (
            <video
              key={proxyUrl}
              ref={proxyRef}
              src={proxyUrl}
              muted loop playsInline autoPlay preload="auto" aria-hidden="true"
              style={{ ...S.media, ...(framingStyle() as React.CSSProperties), opacity: 1 }}
            />
          )}

          {/* The outgoing field, decaying in place. Only ever a trace field. */}
          {departing && departing.effect.preview.kind === "tracefield" && (
            <div key={`out-${departing.key}-${source}`} style={{ ...S.layer, opacity: 1 }}>
              <FieldStack
                layers={departing.effect.preview.layers}
                video={getVideo}
                alter={alterById[departing.effect.id] ?? departing.effect.alter?.value ?? 0}
                cellScale={cellScale}
                maxCells={maxCells}
                renderer={renderer}
                runHidden={debug}
              />
            </div>
          )}

          {effect.preview.kind === "tracefield" && !resultShown && (begun || !intro) && (
            <div key={`${effect.id}-${cellScale}-${maxCells}-${source}-${live ? live.facing : clip}`} style={{ ...S.layer, opacity: 1 }}>
              <FieldStack
                ref={stackRef}
                layers={effect.preview.layers}
                video={getVideo}
                alter={alter}
                cellScale={cellScale}
                maxCells={maxCells}
                renderer={renderer}
                runHidden={debug}
              />
            </div>
          )}
        </div>

        {/* ── the opening ─────────────────────────────────────────────
            Laid over the browser, not in front of a loading screen: TRACE is
            already reading underneath, so entering is the cover lifting, not
            a cut to something new. */}
        {intro && (
          <Intro
            width={stage.w}
            height={stage.h}
            cell={cellSize(9, cellScale)}
            video={getVideo}
            reducedMotion={reducedMotion}
            onBegin={() => setBegun(true)}
            onEnter={() => {
              setCutAt(Date.now());
              setLastInput(Date.now());
              setEngaged(false);
            }}
            onDone={() => setIntro(false)}
          />
        )}

        {/* ── chrome ────────────────────────────────────────────────── */}
        {chrome && !resultShown && !intro && (
          <>
            <div style={{ ...S.top, opacity: showName || altering ? 1 : 0 }}>
              <span style={S.index}>
                {String(i + 1).padStart(2, "0")}
                <span style={{ color: "#3a3a37" }}> / </span>
                {String(effects.length).padStart(2, "0")}
              </span>
              <Decode key={`${effect.id}-${cutAt}`} text={effect.name} style={S.name} reducedMotion={reducedMotion} />
            </div>

            <p style={{ ...S.sentence, opacity: showSentence ? 1 : 0 }}>{effect.line}</p>

            {/* One truthful line, outside the image, only when it is real. */}
            {working ? (
              // Brighter than the browsing readout: this one has to stay
              // legible over a field at full density, not a quiet corner.
              <p style={{ ...S.machine, color: "#8d8d86" }}>{phrase(job.p)}</p>
            ) : job.state === "failed" ? (
              <p style={{ ...S.machine, color: "#8d8d86" }}>NOT MADE &mdash; {job.message.toUpperCase()}</p>
            ) : !altering && preview.totalFrames && !proxyUrl ? (
              <p style={S.machine}>
                DERIVING &nbsp;FRAME {preview.frame ?? 0}&mdash;{preview.totalFrames}
              </p>
            ) : !altering && preview.phase === "failed" ? (
              <p style={S.machine}>NO READING &mdash; {preview.error}</p>
            ) : null}

            <div style={{ ...S.bottom, opacity: altering ? 0.45 : 1 }}>
              {working ? (
                // The only thing offered while a file is being made: the way
                // out. Nothing is promised and nothing is estimated.
                <button onClick={stop} style={{ ...S.action, color: "#8d8d86" }}>stop</button>
              ) : live ? (
                // ── LIVE: the perception is running on the visitor ──────
                <>
                  <button onClick={closeLive} style={{ ...S.action, color: "#b4b4ad" }}>close</button>
                  <div style={S.actions}>
                    {!recAt && touchDevice && (
                      <button
                        onClick={() => void startCamera(live.facing === "user" ? "environment" : "user")}
                        style={{ ...S.action, color: "#b4b4ad" }}
                      >
                        flip
                      </button>
                    )}
                    {canRecord() && (
                      <button onClick={() => void toggleRecord()} style={{ ...S.primary, ...(recAt ? S.recording : null) }}>
                        {recAt ? "stop" : "record"}
                      </button>
                    )}
                  </div>
                </>
              ) : (
                <>
                  {effect.alter && (
                    <button
                      onClick={() => { setAltering((v) => !v); setEngaged(true); setLastInput(Date.now()); }}
                      style={{ ...S.action, color: altering ? "#f0f0ec" : "#b4b4ad" }}
                      aria-pressed={altering}
                    >
                      alter
                    </button>
                  )}
                  {!altering && (
                    <div style={S.actions}>
                      {/* The clip they already filmed, in this perception. */}
                      {source === "own" && job.state !== "failed" && (
                        <button onClick={() => void make()} style={{ ...S.action, color: "#b4b4ad" }}>
                          make again
                        </button>
                      )}
                      <button onClick={() => fileRef.current?.click()} style={{ ...S.action, color: "#b4b4ad" }}>
                        upload
                      </button>
                      {/* THE action: film yourself in the perception on screen. */}
                      <button
                        onClick={() => {
                          if (job.state === "failed" && source === "own") { void make(); return; }
                          if (cameraAvailable()) void startCamera("user");
                          else captureRef.current?.click();
                        }}
                        style={S.primary}
                      >
                        {job.state === "failed" && source === "own" ? "try again" : "film"}
                      </button>
                    </div>
                  )}
                </>
              )}
            </div>

            {/* The camera's own readout: what it is doing, in the machine's voice. */}
            {(live || camError) && (
              <p style={{ ...S.machine, color: recAt ? "#f0f0ec" : "#8d8d86" }}>
                {camError
                  ? camError.toUpperCase()
                  : recAt
                    ? `REC\u2003${((now - recAt) / 1000).toFixed(1).padStart(4, "0")}S / ${MAX_RECORD_S}S`
                    : `FILMING IN\u2003${effect.name}`}
              </p>
            )}

            {effect.alter && (
              <div style={{ ...S.alterRail, opacity: showReadout ? 1 : 0 }}>
                <span style={S.alterLabel}>{effect.alter.label}</span>
                <span style={S.alterValue}>{effect.alter.format(alter)}</span>
              </div>
            )}
          </>
        )}

        {/* ── the result ────────────────────────────────────────────────
            The work takes the screen. For the first seconds there is nothing
            else on it at all: no word for what happened, no count of what it
            cost, no row of icons. Then two words, unequal, and the video is
            still the loudest thing in the frame. */}
        {result && (
          <div style={{
            ...S.result,
            opacity: resultShown ? 1 : 0,
            pointerEvents: resultShown ? "auto" : "none",
          }}>
            <video
              key={result.out.url}
              src={result.out.url}
              muted loop playsInline autoPlay preload="auto"
              onLoadedData={() => setResultReady((v) => v || Date.now())}
              style={{
                ...S.media,
                objectFit: "cover",
                opacity: handedOver ? 0 : 1,
                transition: `opacity ${INSPECT_HANDOVER_MS}ms linear`,
              }}
            />

            {/* THE BRIDGE. The treatment gives way and the reading underneath
                it is left running on the same footage — the state the deeper
                work starts from, not a page about the work. */}
            {inspecting && traceEffect?.preview.kind === "tracefield" && (
              <div style={S.layer}>
                <FieldStack
                  layers={traceEffect.preview.layers}
                  video={getVideo}
                  alter={traceEffect.alter?.value ?? 0}
                  cellScale={cellScale}
                  maxCells={maxCells}
                renderer={renderer}
                  runHidden={debug}
                />
              </div>
            )}

            {chrome && resultShown && inspecting && (
              <>
                {/* The treatment that was made, where the perception's name
                    always sits — not stacked into a panel at the bottom. */}
                <div style={{ ...S.top, opacity: handedOver ? 1 : 0, transition: "opacity 420ms linear" }}>
                  <span style={S.name}>{result.effect.name}</span>
                  {result.effect.alter && (
                    <span style={S.index}>
                      {result.effect.alter.label.toUpperCase()}&nbsp;&nbsp;
                      {result.effect.alter.format(result.alter)}
                    </span>
                  )}
                </div>
                {/* And what is being read of it now. One line: this is the way
                    in to the reading, not a page about the file. */}
                <p style={{ ...S.machine, color: "#8d8d86", opacity: handedOver ? 1 : 0, transition: "opacity 420ms linear" }}>
                  READING&nbsp;&nbsp;{(traceEffect?.inspect?.reading ?? "persistence").toUpperCase()}
                </p>
              </>
            )}

            {chrome && resultShown && (
              <div style={{ ...S.bottom, opacity: showFork ? 1 : 0, transition: "opacity 520ms linear" }}>
                <button
                  onClick={() => setInspectAt((v) => (v ? 0 : Date.now()))}
                  style={{ ...S.action, color: "#b4b4ad" }}
                >
                  {inspecting ? "back" : "inspect"}
                </button>
                <div style={S.actions}>
                  {!inspecting && (
                    // Back to the perceptions, with the visitor's clip still
                    // loaded: another treatment of the same footage is one
                    // swipe and "make again" away.
                    <button
                      onClick={() => { setJob({ state: "idle" }); setInspectAt(0); setEngaged(true); setCutAt(Date.now()); }}
                      style={{ ...S.action, color: "#b4b4ad" }}
                    >
                      again
                    </button>
                  )}
                  <button onClick={save} style={S.primary}>save</button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {chrome && debug && (
        <p style={S.stats}>
          {stats.layers}L &middot; {stats.cells} cells &middot; {stats.ms}ms &middot;
          swipe {stats.swipeMs}ms &middot; alter {stats.alterMs}ms &middot;
          {isServer ? ` server ${preview.phase}` : " live"}
          {job.state === "done"
            ? ` · ${job.out.via} ${job.out.ms}ms${job.out.verified === false ? " unverified" : ""}`
            : ""}
        </p>
      )}
    </main>
  );
}

/**
 * The render, in the machine's own vocabulary.
 *
 * Every word here is a phase the pipeline actually reports and every number is
 * a frame it actually counted. There is no percentage because neither engine
 * knows one until it is finished, and a bar drawn from a stopwatch would be a
 * decoration pretending to be a measurement.
 */
function phrase(p: RenderProgress): string {
  const words = p.phase.replace(/_/g, " ").toUpperCase();
  if (p.frame && p.totalFrames) {
    const w = String(p.totalFrames).length;
    return `${words}\u2003FRAME ${String(p.frame).padStart(w, "0")}\u2014${p.totalFrames}`;
  }
  return words;
}

const MONO = '"IBM Plex Mono", ui-monospace, monospace';
const SANS = 'var(--font-grotesk), system-ui, sans-serif';

/*
 * Sizes scale with the screen, within limits: a phone gets the authored type,
 * a monitor gets type that is still readable from arm's length. The edge inset
 * grows the same way, so the composition keeps its proportions.
 */
const EDGE = "clamp(22px, 2.6vw, 56px)";
const L = `calc(${EDGE} + env(safe-area-inset-left))`;
const R = `calc(${EDGE} + env(safe-area-inset-right))`;
const B = (px: number) => `calc(${px}px * var(--ui, 1) + ${EDGE} - 22px + env(safe-area-inset-bottom))`;
/**
 * Type over the field needs separating from it. A halo of black, the colour of
 * the ground, cut out of the glyphs behind — not a box, not a scrim.
 */
const HALO = "0 0 2px #000, 0 0 6px #000, 0 0 14px #000";

const S: Record<string, React.CSSProperties> = {
  page: {
    minHeight: "100dvh", background: "#000", display: "flex", justifyContent: "center", alignItems: "flex-start",
  },
  stage: {
    position: "relative", background: "#000", overflow: "hidden",
    touchAction: "none", userSelect: "none", WebkitUserSelect: "none",
  },
  frame: { position: "absolute", inset: 0, background: "#000", overflow: "hidden" },
  media: { position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "cover", pointerEvents: "none" },
  layer: { position: "absolute", inset: 0 },

  top: {
    position: "absolute", left: L, right: R,
    top: `calc(${EDGE} + env(safe-area-inset-top))`,
    display: "flex", gap: 14, alignItems: "baseline",
    transition: "opacity 160ms linear", pointerEvents: "none", textShadow: HALO,
  },
  index: { font: `400 calc(10px * var(--ui, 1))/1 ${MONO}`, letterSpacing: "0.24em", color: "#8d8d86" },
  name: { font: `500 calc(10px * var(--ui, 1))/1 ${MONO}`, letterSpacing: "0.26em", color: "#f0f0ec" },

  sentence: {
    position: "absolute", left: L, right: R, maxWidth: "26ch",
    bottom: B(96), margin: 0,
    font: `400 calc(17px * var(--ui, 1))/1.3 ${SANS}`, letterSpacing: "-0.01em", color: "#f0f0ec",
    transition: "opacity 420ms linear", pointerEvents: "none", textShadow: HALO, textWrap: "balance",
  },
  machine: {
    position: "absolute", left: L,
    bottom: B(66), margin: 0,
    font: `400 calc(9px * var(--ui, 1))/1 ${MONO}`, letterSpacing: "0.22em", color: "#8d8d86", textShadow: HALO,
  },

  bottom: {
    position: "absolute", left: L, right: R,
    bottom: `calc(${EDGE} + env(safe-area-inset-bottom))`,
    display: "flex", justifyContent: "space-between", alignItems: "center",
  },
  actions: { display: "flex", gap: 18, alignItems: "center" },
  action: {
    background: "none", border: 0, padding: "12px 0", margin: "-12px 0",
    minHeight: 44, cursor: "pointer", font: `400 calc(12px * var(--ui, 1))/1 ${SANS}`,
    textShadow: HALO, whiteSpace: "nowrap",
  },
  /**
   * The one thing on screen that commits to something. A 1px rule and a black
   * ground make it findable over any field without making it a product button.
   */
  primary: {
    background: "#000", border: "1px solid #f0f0ec", color: "#f0f0ec",
    padding: "calc(11px * var(--ui, 1)) calc(16px * var(--ui, 1))", margin: 0, minHeight: 44,
    cursor: "pointer", font: `500 calc(10px * var(--ui, 1))/1 ${MONO}`, letterSpacing: "0.2em",
    textTransform: "uppercase", whiteSpace: "nowrap",
  },

  recording: { background: "#f0f0ec", color: "#000" },

  alterRail: {
    position: "absolute", left: L, right: R,
    bottom: B(62),
    display: "flex", gap: 12, alignItems: "baseline", pointerEvents: "none",
    transition: "opacity 220ms linear", textShadow: HALO,
  },
  alterLabel: { font: `400 calc(9px * var(--ui, 1))/1 ${MONO}`, letterSpacing: "0.22em", textTransform: "uppercase", color: "#8d8d86", flex: "0 0 auto" },
  alterValue: { font: `400 calc(10px * var(--ui, 1))/1 ${MONO}`, color: "#f0f0ec", flex: "0 0 auto", fontVariantNumeric: "tabular-nums" },

  result: { position: "absolute", inset: 0, background: "#000", overflow: "hidden" },
  stats: {
    position: "fixed", left: 10, bottom: 6, margin: 0,
    font: `400 9px/1 ${MONO}`, letterSpacing: "0.16em", color: "#4e4e4a",
  },
};
