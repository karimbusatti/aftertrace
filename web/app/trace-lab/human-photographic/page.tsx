"use client";

import { TraceField } from "@/components/TraceField/TraceField";
import {
  PortraitSource, MEDIA_RAMP, MEDIA_RAMP_SHORT, TRACE_RAMP, type Ramp,
} from "@/lib/tracefield";
import { LabFrame, useLabVideo } from "../lab-ui";

/**
 * The photographic human.
 *
 * Four renderings of the same footage, in the order the argument runs: the
 * medium, the person, the person isolated, and the person as machine memory.
 * Below them, a resolution ladder that answers "how few cells can still hold a
 * face" with pictures instead of an opinion.
 *
 * Selected treatment, from /trace-lab/sweep:
 *
 *   polarity       positive — glyphs are white on black, so ink must follow
 *                  light. The negative rendered a hollow forehead and glowing
 *                  hair, which is most of why the old output read as a robot.
 *   isolate        mask from a per-row background model, never a brightness
 *                  threshold, so removing the wall costs no facial mid-tone.
 *   auto-levels    percentiles taken over subject cells only.
 *   local contrast 0.35 — recovers eyes and mouth; 0.8 turns skin to noise.
 *   ramp           MEDIA_RAMP, 19 measured steps.
 *   edge           0. Edges are what made the mannequin.
 */

const SELECTED = {
  polarity: "positive",
  gamma: 0.9,
  localContrast: 0.35,
  edgeBoost: 0,
  isolate: true,
  autoLevels: true,
  fillHoles: true,
  subjectFloor: 0.14,
  fit: "contain",
} as const;

/**
 * Cell width measures ~0.605 x font-size in IBM Plex Mono, and line height is
 * held at ~1.87 x cell width so the subject's proportions never change between
 * rungs. Only the number of cells changes.
 */
const RUNGS = [
  { cols: 50, fontSize: 20, lineHeight: 23 },
  { cols: 70, fontSize: 14, lineHeight: 16 },
  { cols: 90, fontSize: 11, lineHeight: 12 },
  { cols: 110, fontSize: 9, lineHeight: 10 },
  { cols: 140, fontSize: 7, lineHeight: 8 },
];

const BOX = { width: 600, height: 580 } as const;
const GRID_110 = { fontSize: 9, lineHeight: 10, letterSpacing: 0, maxCells: 9000 };

function Panel({
  n, title, note, children,
}: { n: string; title: string; note: string; children: React.ReactNode }) {
  return (
    <figure style={{ width: BOX.width }}>
      <figcaption className="mb-2">
        <span className="font-mono text-[10px] uppercase tracking-[0.16em]">{n} {title}</span>
        <span className="mt-1 block font-mono text-[10px] text-grey-3">{note}</span>
      </figcaption>
      {children}
    </figure>
  );
}

function Field({
  video, ramp, opts, historyMs = 0, grid = GRID_110,
}: {
  video: () => HTMLVideoElement | null;
  ramp: Ramp;
  opts: Record<string, unknown>;
  historyMs?: number;
  grid?: typeof GRID_110;
}) {
  return (
    <TraceField
      ramp={ramp}
      historyMs={historyMs}
      grid={grid}
      style={BOX}
      pauseOffscreen={false}
      setup={(c) => { c.add(new PortraitSource("p", video, opts as never)); }}
    />
  );
}

export default function HumanPhotographic() {
  const ref = useLabVideo("/lab/portrait.mp4");
  const v = () => ref.current;

  return (
    <LabFrame
      state="Photographic human"
      note="Real footage. Appearance and evidence are separate channels; isolation is a mask, not a threshold."
    >
      <div className="flex flex-wrap gap-x-8 gap-y-10 px-5 py-6">
        <Panel n="01" title="raw text" note="the medium itself — every cell of the frame, backdrop included">
          <Field video={v} ramp={MEDIA_RAMP}
            opts={{ ...SELECTED, isolate: false, autoLevels: false, localContrast: 0, gamma: 1 }} />
        </Panel>

        <Panel n="02" title="full human" note="shaped for tone, backdrop still present">
          <Field video={v} ramp={MEDIA_RAMP} opts={{ ...SELECTED, isolate: false }} />
        </Panel>

        <Panel n="03" title="isolated human" note="the selected treatment — mask removes the wall, face keeps its range">
          <Field video={v} ramp={MEDIA_RAMP} opts={SELECTED} />
        </Panel>

        <Panel n="04" title="trace human" note="the same person through the evidence vocabulary, with 900ms of memory">
          <Field video={v} ramp={TRACE_RAMP} opts={SELECTED} historyMs={900} />
        </Panel>
      </div>

      <h2 className="border-y border-line px-5 py-3 font-mono text-[10px] uppercase tracking-[0.28em]">
        Resolution ladder — how few cells still hold a face
      </h2>
      <p className="px-5 py-2 font-mono text-[10px] text-grey-2">
        Identical treatment and identical proportions at every rung. Only the cell count changes.
      </p>
      <div className="flex flex-wrap gap-x-8 gap-y-10 px-5 py-6">
        {RUNGS.map((r) => (
          <Panel key={r.cols} n={`${r.cols}`} title="cells wide"
            note={`${r.fontSize}px cell · ${r.cols < 70 ? "short ramp" : "full ramp"}`}>
            <Field
              video={v}
              ramp={r.cols < 70 ? MEDIA_RAMP_SHORT : MEDIA_RAMP}
              opts={SELECTED}
              grid={{ fontSize: r.fontSize, lineHeight: r.lineHeight, letterSpacing: 0, maxCells: 12000 }}
            />
          </Panel>
        ))}
      </div>
    </LabFrame>
  );
}
