"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import type { Compositor } from "@/lib/tracefield/compositor";
import type { Field } from "@/lib/tracefield/field";
import type { Source, SourceContext } from "@/lib/tracefield/sources/types";
import {
  PortraitSource, TextSource,
  MEDIA_RAMP, MEDIA_RAMP_SHORT, TRACE_RAMP_EDGE, type Ramp,
} from "@/lib/tracefield";
import {
  CUTS, CUT_NAMES, SHOT, slotState,
  type CutId, type Scene, type SlotId, type RampId,
} from "./cuts";

/**
 * THE OPENING — isolated prototype.
 *
 * A person moves through the city. Cameras see fragments. The machine holds
 * those fragments after the person leaves. Nothing on this page exists to
 * explain that; it is the only thing the page does.
 *
 * Mobile is the design, not the fallback. Every composition below was chosen
 * at 390x844 first and only then given more room on a desktop.
 *
 * WHY THE VIDEO IS NEVER SEEKED
 * -----------------------------
 * The source is a genuine eight-shot CCTV reel whose own hard cuts fall at
 * 1.46 / 2.79 / 3.96 / 5.29 / 6.50 / 7.62 / 8.75s. It plays start to finish and
 * scenes advance when playback crosses a cut, so the rhythm of the piece is the
 * rhythm of the real edit. Seeking to compose a timeline would stall decoding
 * on mobile and would be a timeline we invented.
 *
 * WHAT MAKES A RESIDUE
 * --------------------
 * A block whose source is switched off keeps rendering its history buffer.
 * That is the whole idea made mechanical: the camera has moved on, the machine
 * still holds the person. No block ever fakes a remnant by replaying old video.
 */

const RAMPS: Record<RampId, Ramp> = {
  media: MEDIA_RAMP,
  "media-short": MEDIA_RAMP_SHORT,
  "trace-edge": TRACE_RAMP_EDGE,
};

/**
 * Tone for CCTV. Isolation is OFF — a street has no backdrop to model.
 *
 * POLARITY IS NEGATIVE HERE, and it is not a stylistic preference.
 *
 * Pedestrians are the darkest thing in a bright street, so a positive rendering
 * draws the road in text and leaves the people as holes in it. Measured on this
 * footage that looks handsome and is useless: a hole has no ink, and history
 * remembers ink. The residue of a positive frame is the CITY — the one thing
 * the piece is not about. Negative makes the person the material, so what the
 * machine keeps after they leave is them.
 *
 * Gamma is doing the other half of the work, and doing it harder than a normal
 * tone curve would. A street has no backdrop to model, so nothing can mask the
 * subject out — but the people ARE the darkest thing in a bright street, and
 * under negative polarity dark is dense. Pushed far enough (measured: the city
 * survives at 2.2, begins to fall away at 3.0, and is gone by 4.2) the curve
 * keeps the pedestrians and drops the road, sky and buildings to blank. The
 * tone curve performs the isolation that a background model cannot.
 */
const BASE = {
  polarity: "negative",
  gamma: 4.2,
  localContrast: 0.6,
  edgeBoost: 0,
  isolate: false,
  autoLevels: true,
  fit: "cover",
} as const;

/**
 * Per-camera exposure. Different lens, different distance, different curve —
 * and, for one camera, a different polarity.
 *
 * The street cameras look down at pedestrians who are darker than the road, so
 * the person is the dark thing and NEGATIVE makes them the ink. The close-up
 * is the opposite situation: a lit face against a bright storefront, where the
 * skin is the brightest thing in frame. Rendered negative it came out as a
 * hole where the face should be — the same hollow-forehead failure the
 * portrait renderer was built to fix — so that one camera reads POSITIVE.
 *
 * This is not an inconsistency to smooth over. Different cameras, different
 * exposures; the piece already says so.
 */
/**
 * The close-up uses a different camera AND a different clip.
 *
 * The CCTV close-up is shot through a storefront: the subject is backlit, the
 * window behind him is the brightest thing in frame, and neither polarity
 * produces a face — negative hollows out the skin, positive inks the window and
 * leaves the head a silhouette. It is a good surveillance image and a bad
 * portrait.
 *
 * `portrait.mp4` is the SAME PERSON (verified frame against frame — same face,
 * hair, wire glasses, black top) on a plain backdrop, which is exactly the
 * material the approved photographic renderer was built for: isolation by mask,
 * positive polarity, auto-levels over subject cells. Narratively it is simply
 * another camera, closer and better lit, which is what the beat calls for.
 */
const PORTRAIT_TREATMENT = {
  polarity: "positive",
  gamma: 0.9,
  localContrast: 0.35,
  edgeBoost: 0,
  isolate: true,
  autoLevels: true,
  fillHoles: true,
  subjectFloor: 0.14,
  // Cropped, not letterboxed. Contained, the head sat at about 60% of the
  // screen width with margins either side, which reads as a portrait on
  // display. This beat is supposed to feel intrusive, so the head fills the
  // width and the frame cuts it.
  fit: "cover",
} as const;

/** Which clip feeds each block. Swapping a source is a one-line change. */
const SOURCE: Record<SlotId, "cctv" | "portrait"> = {
  wide: "cctv", body: "cctv", residue: "cctv", face: "portrait", echo: "portrait",
};

const TONE: Record<SlotId, {
  gamma: number; localContrast: number;
  polarity?: "positive" | "negative";
  motionWeight?: number; motionDecay?: number;
}> = {
  // Wide is hardest: distant figures only, maximum black around them, plus the
  // motion term so the architecture recedes and the pedestrians hold their
  // tone. Only this camera uses motion — the others are already about one
  // person filling the frame, where weighting by movement would just eat them.
  wide:    { gamma: 5.4, localContrast: 0.45, motionWeight: 0.65, motionDecay: 0.94 },
  echo:    { gamma: 0.9, localContrast: 0.35, polarity: "positive" },
  body:    { gamma: 4.8, localContrast: 0.7 },
  residue: { gamma: 4.6, localContrast: 0.5 },
  // The close-up is shot against a bright reflective storefront, so it needs a
  // hard curve too — at 2.6 the whole frame inked in and the face vanished into
  // it. Slightly softer than the street cameras so the head keeps interior
  // modelling instead of collapsing to a silhouette.
  face:    { gamma: 0.9, localContrast: 0.35, polarity: "positive" },
};

type Rect = { x: number; y: number; w: number; h: number };
type Cell = { fontSize: number; lineHeight: number };

/**
 * Fixed rects, so a block never resizes mid-piece and never loses the memory
 * it is holding. Composition changes by which blocks are ON, not by moving them.
 */
const LAYOUT: Record<"mobile" | "desktop", Record<SlotId, { rect: Rect; cell: Cell; fit?: "cover" | "contain" }>> = {
  mobile: {
    // Composition, not a grid.
    //
    // Nothing here shares an edge, a width or a spacing with anything else, and
    // two blocks deliberately run past the viewport so the frame crops them.
    // The earlier version stacked full-width bands, which read as three media
    // modules however good each one was on its own.
    wide:    { rect: { x: 3,   y: 4,  w: 92,  h: 30 }, cell: { fontSize: 6, lineHeight: 7 } },
    // Bleeds off the right edge.
    body:    { rect: { x: 18,  y: 22, w: 92,  h: 48 }, cell: { fontSize: 7, lineHeight: 8 } },
    // Bleeds off BOTH edges and sits low: the viewer is too close to it.
    face:    { rect: { x: -9,  y: 7,  w: 108, h: 86 }, cell: { fontSize: 7, lineHeight: 8 } },
    // Small, high, left — a head remembered from an earlier camera.
    echo:    { rect: { x: 5,   y: 4,  w: 30,  h: 20 }, cell: { fontSize: 5, lineHeight: 6 } },
    // Tiny, low, left — the oldest thing still held.
    residue: { rect: { x: 9,   y: 84, w: 28,  h: 12 }, cell: { fontSize: 6, lineHeight: 7 } },
  },
  desktop: {
    wide:    { rect: { x: 4,  y: 12, w: 26, h: 52 }, cell: { fontSize: 8, lineHeight: 9 } },
    body:    { rect: { x: 46, y: 8,  w: 58, h: 84 }, cell: { fontSize: 9, lineHeight: 10 } },
    face:    { rect: { x: 24, y: 4,  w: 62, h: 92 }, cell: { fontSize: 9, lineHeight: 10 } },
    echo:    { rect: { x: 6,  y: 10, w: 13, h: 26 }, cell: { fontSize: 6, lineHeight: 7 } },
    residue: { rect: { x: 86, y: 68, w: 11, h: 20 }, cell: { fontSize: 6, lineHeight: 7 } },
  },
};

const SLOTS: SlotId[] = ["wide", "body", "residue", "face", "echo"];

/**
 * A tap leaves one mark and nothing else.
 *
 * Written into `current`, so it decays through the same history the imagery
 * uses rather than being animated separately. No trail, no particles — the
 * brief for touch is a single point of evidence that the field then forgets.
 */
class TapSource implements Source {
  readonly id = "tap";
  enabled = true;
  private pts: { col: number; row: number; t: number }[] = [];

  add(colFrac: number, rowFrac: number): void {
    this.pts.push({ col: colFrac, row: rowFrac, t: performance.now() });
    if (this.pts.length > 6) this.pts.shift();
  }

  write(field: Field, _ctx: SourceContext): void {
    const now = performance.now();
    for (let i = this.pts.length - 1; i >= 0; i--) {
      const p = this.pts[i];
      if (now - p.t > 260) { this.pts.splice(i, 1); continue; }
      const c = Math.round(p.col * (field.cols - 1));
      const r = Math.round(p.row * (field.rows - 1));
      field.max(c, r, 1);
      field.setOverride(c, r, "+");
    }
  }
}

interface Runtime {
  comp: Compositor;
  media: PortraitSource;
  text: TextSource;
  tap: TapSource;
  el: HTMLDivElement;
  wasOn: boolean;
}

export default function OpeningFinal() {
  const [bp, setBp] = useState<"mobile" | "desktop" | null>(null);
  // The grid measures a character's advance from the real font. Measuring
  // before the webfont lands caches a fallback advance for the session and
  // every column is then a fraction of a pixel out.
  const [fontsReady, setFontsReady] = useState(false);
  const [cut, setCut] = useState<CutId>("A");
  const [dev, setDev] = useState(false);
  const [sceneName, setSceneName] = useState("");
  const [needsTap, setNeedsTap] = useState(false);
  const [entered, setEntered] = useState(false);

  const stageRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const portraitRef = useRef<HTMLVideoElement | null>(null);
  const rt = useRef<Partial<Record<SlotId, Runtime>>>({});
  const sceneIdx = useRef(0);
  const sceneStart = useRef(0);
  const started = useRef(false);
  /**
   * Which scene React has been told about.
   *
   * The frame loop runs at display rate; pushing scene state into React every
   * frame re-rendered the whole stage sixty times a second for no reason and
   * visibly lagged the scene change itself. React hears about a scene once,
   * when it changes.
   */
  const pushed = useRef(-1);
  /**
   * ?hold=<sceneId>&at=<ms> runs the piece normally until that scene, then
   * stops: playback pauses and, after `at`, every buffer is frozen. Without
   * this a still is whatever the piece happened to be doing when the shutter
   * fired, and no two captures of the same moment agree.
   */
  const hold = useRef<{ id: string; at: number } | null>(null);
  const heldSince = useRef(0);
  /**
   * Cold-start cost, paid during BLACK instead of on a cut.
   *
   * A block's source allocates its canvas and its seven scalar buffers on the
   * first `write`, and the first `drawImage` from a video is the first time
   * that frame is pulled back to the CPU. Both were happening at the exact
   * moment a block became visible. Here every block is stepped once, with the
   * media on, while the screen is still black — then its memory is wiped so
   * nothing of that frame survives into the piece.
   */
  const warmIdx = useRef(0);
  const [marks, setMarks] = useState<Scene["marks"]>([]);

  useEffect(() => {
    const set = () => setBp(window.innerWidth < 900 ? "mobile" : "desktop");
    set();
    const p = new URLSearchParams(window.location.search);
    setDev(p.get("dev") === "1");
    const h = p.get("hold");
    if (h) hold.current = { id: h, at: Number(p.get("at") ?? 600) };
    const c = p.get("cut");
    if (c === "A" || c === "B" || c === "C") setCut(c);
    window.addEventListener("resize", set);
    const fonts = (document as Document & { fonts?: FontFaceSet }).fonts;
    if (fonts) fonts.ready.then(() => setFontsReady(true));
    else setFontsReady(true);
    return () => window.removeEventListener("resize", set);
  }, []);

  // One video for the whole piece. Hidden, but attached — a detached element
  // is not reliably decoded.
  useEffect(() => {
    const v = document.createElement("video");
    v.src = "/lab/cctv.mp4";
    v.muted = true;
    v.playsInline = true;
    v.preload = "auto";
    v.loop = false;
    v.setAttribute("aria-hidden", "true");
    v.style.cssText = "position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;pointer-events:none";
    document.body.appendChild(v);
    videoRef.current = v;

    // The close-up's own camera. Loops on its own; the sequence never seeks it.
    const p = document.createElement("video");
    p.src = "/lab/portrait.mp4";
    p.muted = true;
    p.playsInline = true;
    p.preload = "auto";
    p.loop = true;
    p.setAttribute("aria-hidden", "true");
    p.style.cssText = v.style.cssText;
    document.body.appendChild(p);
    p.play().catch(() => {});
    portraitRef.current = p;

    return () => {
      for (const el of [v, p]) { el.pause(); el.removeAttribute("src"); el.load(); el.remove(); }
    };
  }, []);

  const register = useCallback((id: SlotId, comp: Compositor, el: HTMLDivElement) => {
    const fromPortrait = SOURCE[id] === "portrait";
    const media = new PortraitSource(
      `m-${id}`,
      () => (fromPortrait ? portraitRef.current : videoRef.current),
      (fromPortrait
        ? PORTRAIT_TREATMENT
        : { ...BASE, ...TONE[id], fit: (bp && LAYOUT[bp][id].fit) || BASE.fit }) as never
    );
    const text = new TextSource(`t-${id}`, []);
    const tap = new TapSource();
    comp.add(media).add(text).add(tap);
    rt.current[id] = { comp, media, text, tap, el, wasOn: false };
  }, [bp]);

  /** Restart the piece from black. */
  const restart = useCallback(() => {
    const v = videoRef.current;
    sceneIdx.current = 0;
    sceneStart.current = performance.now();
    pushed.current = -1;
    heldSince.current = 0;
    warmIdx.current = 0;
    started.current = false;
    setEntered(false);
    for (const id of SLOTS) {
      const r = rt.current[id];
      if (!r) continue;
      r.comp.getField().clearHistory();
      r.comp.stop();
      r.wasOn = false;
      r.el.style.opacity = "0";
    }
    if (v) { try { v.pause(); v.currentTime = 0; } catch { /* not seekable yet */ } }
  }, []);

  // The scene machine.
  useEffect(() => {
    if (!bp || !fontsReady) return;
    const scenes = CUTS[cut];
    restart();

    let raf = 0;
    let stopped = false;
    const tick = () => {
      if (!stopped) raf = requestAnimationFrame(tick);
      const v = videoRef.current;
      if (!v) return;
      const now = performance.now();

      // Start playback the moment the first video-driven scene is reached.
      if (!started.current && scenes[sceneIdx.current]?.untilVideo !== undefined) {
        started.current = true;
        v.play().then(() => setNeedsTap(false)).catch(() => setNeedsTap(true));
      }

      // Drain every scene whose condition is already satisfied.
      //
      // Advancing at most one scene per frame quietly desynchronised the piece
      // from the footage: a frame that arrives late leaves the machine behind
      // the video and it never catches up, so a shot boundary can pass with the
      // wrong scene still on screen.
      let guard = 0;
      while (guard++ <= scenes.length) {
        if (sceneIdx.current >= scenes.length - 1) break;
        const sc = scenes[sceneIdx.current];
        if (hold.current !== null && sc.id === hold.current.id) break;
        const done =
          sc.untilVideo !== undefined
            ? v.currentTime >= sc.untilVideo || v.ended
            : sc.ms !== undefined && now - sceneStart.current >= sc.ms;
        if (!done) break;
        sceneIdx.current++;
        sceneStart.current = now;
      }

      const cur = scenes[Math.min(sceneIdx.current, scenes.length - 1)];

      // Pay the cold start while the screen is black — ONE block per frame.
      //
      // Warming all four in a single frame cost ~900ms in that frame, which is
      // simply the hitch moved rather than removed. The first step of a block
      // is expensive because it allocates its buffers and, mostly, because the
      // first `drawImage` from a video forces a decoded frame to the CPU.
      if (warmIdx.current < SLOTS.length && v.readyState >= 2) {
        const r = rt.current[SLOTS[warmIdx.current]];
        warmIdx.current++;
        // Never warm a block that is already on screen — stopping it would
        // freeze a visible field.
        if (r && !r.wasOn) {
          r.media.enabled = true;
          r.comp.step(performance.now());
          r.media.enabled = false;
          r.comp.getField().clearHistory();
          r.comp.stop();
        }
      }
      if (hold.current !== null && cur.id === hold.current.id) {
        // `at` chooses how far INTO the shot the still is taken: the scene runs
        // for that long, then playback pauses and the buffers settle.
        if (!heldSince.current) heldSince.current = now;
        if (now - heldSince.current > (hold.current?.at ?? 0) && !v.paused) v.pause();
      }

      // React hears about a scene once, when it changes — never per frame.
      const i = Math.min(sceneIdx.current, scenes.length - 1);
      if (pushed.current !== i) {
        pushed.current = i;
        setSceneName(cur.id);
        setMarks(cur.marks ?? []);
        if (cur.id === "entry") setEntered(true);
      }

      // Once held, every compositor stops — including the hidden ones. Leaving
      // their loops running kept the page painting forever, and a page that
      // never produces a stable frame cannot be photographed.
      const frozen =
        heldSince.current > 0 &&
        now - heldSince.current > (hold.current?.at ?? 0) + 350;
      if (frozen) {
        stopped = true;
        for (const id of SLOTS) rt.current[id]?.comp.stop();
        return;
      }

      for (const id of SLOTS) {
        const r = rt.current[id];
        if (!r) continue;
        const st = slotState(cur, id);

        // A block RUNS if it is visible or sampling; it is only frozen when it
        // is neither. That is what lets a small block quietly accumulate a
        // memory during an earlier scene and arrive already holding it.
        const active = st.on || st.source;
        if (active && !r.wasOn && st.resetOnEnter) r.comp.getField().clearHistory();

        // A hidden block does no work at all.
        //
        // Every compositor was looping for the whole piece, building a string
        // for each of its rows on every frame whether or not anything could see
        // it. With four blocks and usually one on screen that was most of the
        // frame budget spent on invisible content, and the allocation churn
        // showed up as multi-hundred-millisecond collections.
        //
        // Stopping is also exactly the freeze a hidden block wants: the history
        // buffer stays untouched until it is shown again.
        if (active && !r.wasOn) r.comp.start();
        else if (!active && r.wasOn) r.comp.stop();

        r.wasOn = active;
        r.el.style.opacity = st.on ? "1" : "0";
        r.media.enabled = st.source;
        r.text.set(st.on ? st.labels ?? [] : []);

        if (!active) {
          // A hidden block must KEEP what it was holding. historyMs of 0 makes
          // the compositor copy `current` straight into `history` every frame,
          // and with the source disabled `current` is all zeros — so a block
          // that went dark was having its memory erased, and every residue
          // came back empty. A very long half-life freezes the buffer instead.
          r.comp.historyMs = 1e9;
          r.comp.historyDiffusion = 0;
          continue;
        }

        r.comp.historyMs = st.historyMs;
        r.comp.historyDiffusion = st.diffusion;
        r.comp.historyFloor = st.floor ?? 0;
        if (st.ramp) r.comp.ramp = RAMPS[st.ramp];
        if (st.localContrast !== undefined || st.gamma !== undefined) {
          r.media.configure({
            localContrast: st.localContrast ?? TONE[id].localContrast,
            gamma: st.gamma ?? TONE[id].gamma,
          });
        }
      }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bp, fontsReady, cut, restart]);

  // A tap registers one point of evidence in whichever block is under it.
  const onPointer = useCallback((e: React.PointerEvent) => {
    if (needsTap) {
      videoRef.current?.play().then(() => setNeedsTap(false)).catch(() => {});
      return;
    }
    for (const id of SLOTS) {
      const r = rt.current[id];
      if (!r || r.el.style.opacity === "0") continue;
      const b = r.el.getBoundingClientRect();
      if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) continue;
      r.tap.add((e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height);
    }
  }, [needsTap]);

  return (
    <main
      className="relative h-dvh w-screen overflow-hidden bg-ink"
      onPointerDown={onPointer}
      style={{ touchAction: "manipulation" }}
    >
      <div
        ref={stageRef}
        className="absolute inset-0"
        style={{
          paddingTop: "env(safe-area-inset-top)",
          paddingBottom: "env(safe-area-inset-bottom)",
          paddingLeft: "env(safe-area-inset-left)",
          paddingRight: "env(safe-area-inset-right)",
        }}
      >
        <div className="relative h-full w-full">
          {bp && fontsReady && SLOTS.map((id) => {
            const { rect, cell } = LAYOUT[bp][id];
            return (
              <Block
                key={`${bp}-${id}`}
                id={id}
                rect={rect}
                cell={cell}
                onReady={register}
              />
            );
          })}

          {marks?.map((m) => (
            <span
              key={m.text + m.x + m.y}
              className={
                m.kind === "machine"
                  ? "pointer-events-none absolute font-mono text-[11px] uppercase tracking-[0.3em] text-grey-2"
                  : "pointer-events-none absolute text-[15px] lowercase tracking-[0.01em] text-white"
              }
              style={{
                left: m.align === "right" ? undefined : `${m.x}%`,
                right: m.align === "right" ? `${m.x}%` : undefined,
                top: `${m.y}%`,
              }}
            >
              {m.text}
            </span>
          ))}

          {entered && (
            <button
              onClick={restart}
              className="absolute font-mono text-[13px] lowercase tracking-[0.18em] text-grey-1 transition-colors hover:text-white"
              style={{ left: "7%", top: "76%" }}
            >
              enter
            </button>
          )}

          {needsTap && (
            <span className="pointer-events-none absolute left-[7%] top-[50%] font-mono text-[12px] lowercase tracking-[0.2em] text-grey-2">
              tap to begin
            </span>
          )}
        </div>
      </div>

      {dev && (
        <div className="absolute bottom-2 left-2 z-50 flex items-center gap-2 font-mono text-[10px] tracking-[0.16em] text-grey-2">
          {(["A", "B", "C"] as CutId[]).map((c) => (
            <button
              key={c}
              onClick={() => setCut(c)}
              className={c === cut ? "text-white" : "text-grey-3 hover:text-grey-1"}
            >
              {c} {CUT_NAMES[c]}
            </button>
          ))}
          <button onClick={restart} className="text-grey-3 hover:text-white">REPLAY</button>
          <span className="text-grey-3">· {sceneName}</span>
        </div>
      )}
    </main>
  );
}

function Block({
  id, rect, cell, onReady,
}: {
  id: SlotId;
  rect: Rect;
  cell: Cell;
  onReady: (id: SlotId, comp: Compositor, el: HTMLDivElement) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  return (
    <div
      ref={ref}
      className="absolute"
      style={{
        left: `${rect.x}%`, top: `${rect.y}%`,
        width: `${rect.w}%`, height: `${rect.h}%`,
        opacity: 0,
      }}
    >
      <TraceField
        ramp={MEDIA_RAMP}
        historyMs={0}
        grid={{ ...cell, letterSpacing: 0, maxCells: 16000 }}
        style={{ width: "100%", height: "100%" }}
        pauseOffscreen={false}
        label={`camera field ${id}`}
        setup={(c) => { if (ref.current) onReady(id, c, ref.current); }}
      />
    </div>
  );
}
