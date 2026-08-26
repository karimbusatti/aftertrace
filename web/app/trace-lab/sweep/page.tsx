"use client";

import { useEffect, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import {
  PortraitSource, MediaSource, MEDIA_RAMP, MEDIA_RAMP_SHORT,
  TRACE_RAMP, TRACE_RAMP_EDGE, type Ramp,
} from "@/lib/tracefield";
import { LabFrame, createLabVideo, destroyLabVideo } from "../lab-ui";

/**
 * Parameter sweep.
 *
 * Sixteen genuinely different information-preservation strategies on the same
 * frozen frame, not sixteen small nudges. Each tile states the strategy it is
 * testing so the comparison is arguable.
 *
 * All tiles are frozen at the same source timestamp, so any difference between
 * them is caused by the treatment and never by the subject having moved.
 *
 * The tile grid is deliberately fixed in pixels rather than fluid: comparing
 * treatments only means anything if every tile has an identical cell count.
 */

const FREEZE_AT = 0.4;   // front-on, eyes open

// ~8px cells give roughly 95 x 50 in the tile box below — enough that a face
// is a face, few enough that sixteen live fields share one page.
const TILE_GRID = { fontSize: 8, lineHeight: 9, letterSpacing: 0, maxCells: 8000 };
const TILE_STYLE = { width: 460, height: 450 } as const;

type Opts = Record<string, unknown>;

function tile(video: () => HTMLVideoElement | null, ramp: Ramp, opts: Opts, legacy = false) {
  return (
    <TraceField
      ramp={ramp}
      historyMs={0}
      grid={TILE_GRID}
      style={TILE_STYLE}
      pauseOffscreen={false}
      setup={(c) => {
        c.add(
          legacy
            ? new MediaSource("m", video, opts as never)
            : new PortraitSource("p", video, opts as never)
        );
      }}
    />
  );
}

/** Best-known base, so single-variable tiles differ in exactly one thing. */
const BASE = {
  polarity: "positive",
  gamma: 0.9,
  localContrast: 0.35,
  edgeBoost: 0,
  isolate: true,
  autoLevels: true,
  fillHoles: true,
  subjectFloor: 0.1,
  fit: "contain",
} as const;

type Variant = { key: string; label: string; hypothesis: string; node: (v: () => HTMLVideoElement | null) => React.ReactNode };

const VARIANTS: Variant[] = [
  { key: "01", label: "01 negative · no isolate", hypothesis: "the rejected look, reproduced as a baseline",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, polarity: "negative", isolate: false, autoLevels: false, localContrast: 0 }) },
  { key: "02", label: "02 positive · no isolate", hypothesis: "polarity flipped, nothing else — ink follows light",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, isolate: false, autoLevels: false, localContrast: 0 }) },
  { key: "03", label: "03 + isolate", hypothesis: "does the backdrop leave without taking the face?",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, autoLevels: false, fillHoles: false, localContrast: 0 }) },
  { key: "04", label: "04 + fill holes", hypothesis: "closes skin that matches the wall's luminance",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, autoLevels: false, localContrast: 0 }) },
  { key: "05", label: "05 + auto-levels", hypothesis: "stretch the subject's own range — mask makes this possible",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, localContrast: 0 }) },
  { key: "06", label: "06 negative at best settings", hypothesis: "polarity control: is positive actually better?",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, polarity: "negative" }) },
  { key: "07", label: "07 local contrast 0", hypothesis: "flat tone — how much does a face need shaping?",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, localContrast: 0 }) },
  { key: "08", label: "08 local contrast 0.35", hypothesis: "eyes and mouth recovered without grain",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE }) },
  { key: "09", label: "09 local contrast 0.8", hypothesis: "over-driven — where does skin turn to noise?",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, localContrast: 0.8 }) },
  { key: "10", label: "10 gamma 0.65", hypothesis: "lift: more ink overall, shadow detail kept",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, gamma: 0.65 }) },
  { key: "11", label: "11 gamma 1.35", hypothesis: "crush: figure emerges from black, loses the shirt",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, gamma: 1.35 }) },
  { key: "12", label: "12 subject floor 0", hypothesis: "no lift — does the black shirt disappear?",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, subjectFloor: 0 }) },
  { key: "13", label: "13 subject floor 0.28", hypothesis: "strong lift — body present, contrast flattened?",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, subjectFloor: 0.28 }) },
  { key: "14", label: "14 edge-dominant", hypothesis: "the mannequin failure mode, on purpose",
    node: (v) => tile(v, MEDIA_RAMP, { ...BASE, edgeBoost: 0.8, localContrast: 0.15 }) },
  { key: "15", label: "15 short media ramp", hypothesis: "12 steps instead of 20 — is 20 needed?",
    node: (v) => tile(v, MEDIA_RAMP_SHORT, { ...BASE }) },
  { key: "16", label: "16 trace ramp on appearance", hypothesis: "can the evidence vocabulary carry a face?",
    node: (v) => tile(v, TRACE_RAMP, { ...BASE }) },
  { key: "17", label: "17 old evidence source", hypothesis: "the current human-sparse treatment, for reference",
    node: (v) => tile(v, TRACE_RAMP_EDGE, { floor: 0.3, gamma: 1.7, edgeBoost: 0.55, gain: 1.25, fit: "contain" }, true) },
];

export default function Sweep() {
  const ref = useRef<HTMLVideoElement | null>(null);
  useEffect(() => {
    // One paused element at a fixed time: every tile samples the same frame.
    const v = createLabVideo("/lab/portrait.mp4", { loop: false, startAt: FREEZE_AT });
    const hold = () => { v.pause(); try { v.currentTime = FREEZE_AT; } catch { /* not seekable */ } };
    v.addEventListener("loadeddata", hold, { once: true });
    v.addEventListener("seeked", () => v.pause());
    ref.current = v;
    return () => { destroyLabVideo(ref.current); ref.current = null; };
  }, []);

  return (
    <LabFrame
      state="Parameter sweep"
      note={`Same frozen frame (t=${FREEZE_AT}s). Every tile is an identical grid; only the treatment changes.`}
    >
      <div className="flex flex-wrap gap-x-6 gap-y-8 px-5 py-6">
        {VARIANTS.map((v) => (
          <figure key={v.key} style={{ width: TILE_STYLE.width }}>
            <figcaption className="mb-2">
              <span className="font-mono text-[10px] uppercase tracking-[0.16em]">{v.label}</span>
              <span className="mt-1 block font-mono text-[10px] text-grey-3">{v.hypothesis}</span>
            </figcaption>
            {v.node(() => ref.current)}
          </figure>
        ))}
      </div>
    </LabFrame>
  );
}
