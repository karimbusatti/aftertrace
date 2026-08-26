"use client";

import { useEffect, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import {
  MediaSource, TextSource, TRACE_RAMP_EDGE, TRACE_RAMP_SHORT,
} from "@/lib/tracefield";
import { LabFrame, createLabVideo, destroyLabVideo } from "../lab-ui";

/**
 * 09 — MULTI-BLOCK TEMPORAL COMPOSITION.
 *
 * Fragmentation through TIME rather than collage.
 *
 * Four independent fields, all reading the SAME subject, each holding a
 * different offset into the clip and its own memory setting. The composition
 * is not one body sliced up — it is one body at four moments, coexisting.
 * Editorial whitespace does the rest.
 *
 * Each block gets its own <video> element so the offsets are genuinely
 * different points in the footage, not the same frame repeated.
 */

interface BlockSpec {
  key: string;
  offset: number;      // seconds into the clip
  historyMs: number;
  rate: number;
  label: string;
  sub?: string;
  className: string;
  floor: number;
  gamma: number;
  edge: number;
  short?: boolean;
}

const BLOCKS: BlockSpec[] = [
  {
    key: "current", offset: 4.2, historyMs: 700, rate: 1,
    label: "CURRENT", className: "col-span-12 md:col-span-6 md:col-start-2",
    floor: 0.28, gamma: 1.6, edge: 0.5,
  },
  {
    key: "minus", offset: 3.0, historyMs: 1400, rate: 1,
    label: "−1200MS", sub: "RESIDUE", className: "col-span-4 md:col-span-2 md:col-start-1",
    floor: 0.4, gamma: 2.0, edge: 0.55, short: true,
  },
  {
    key: "lost", offset: 6.4, historyMs: 1800, rate: 1,
    label: "NO CONTACT", className: "col-span-4 md:col-span-2 md:col-start-10",
    floor: 0.46, gamma: 2.2, edge: 0.6, short: true,
  },
  {
    key: "reacq", offset: 7.4, historyMs: 500, rate: 1,
    label: "CONTACT", className: "col-span-6 md:col-span-3 md:col-start-7",
    floor: 0.34, gamma: 1.7, edge: 0.5,
  },
];

function Block({ spec }: { spec: BlockSpec }) {
  const videoRef = useRef<HTMLVideoElement | null>(null);

  // Each block owns its own element so the offsets are genuinely different
  // moments of the same clip, not one frame shared four ways.
  useEffect(() => {
    videoRef.current = createLabVideo("/lab/subject.mp4", {
      rate: spec.rate, startAt: spec.offset,
    });
    return () => { destroyLabVideo(videoRef.current); videoRef.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className={spec.className}>
      <TraceField
        ramp={spec.short ? TRACE_RAMP_SHORT : TRACE_RAMP_EDGE}
        historyMs={spec.historyMs}
        grid={{ maxCells: 4200 }}
        style={{ height: spec.short ? "34vh" : "52vh" }}
        label={`${spec.label} — same subject, offset ${spec.offset}s`}
        setup={(c) => {
          c.add(new MediaSource("subject", () => videoRef.current, {
            floor: spec.floor, gamma: spec.gamma, edgeBoost: spec.edge,
            gain: 1.2, fit: "contain",
          }));
          c.add(new TextSource("labels", [
            { text: spec.label, x: 0.0, y: 0.03, weight: 0.85, clearBehind: true },
            ...(spec.sub ? [{ text: spec.sub, x: 0.0, y: 0.09, weight: 0.4 }] : []),
          ]));
        }}
      />
    </div>
  );
}

export default function Composition() {
  return (
    <LabFrame
      state="09 Multi-block temporal"
      note="Four fields, one subject, four moments. Fragmentation through time — not a sliced body, and not collage. Whitespace is load-bearing."
    >
      <div className="grid grid-cols-12 items-end gap-x-4 gap-y-16 px-5 py-16">
        {BLOCKS.map((b) => (
          <Block key={b.key} spec={b} />
        ))}
      </div>
    </LabFrame>
  );
}
