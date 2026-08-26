"use client";

import { useCallback, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import { MediaSource, TextSource, TRACE_RAMP_EDGE } from "@/lib/tracefield";
import type { Compositor } from "@/lib/tracefield/compositor";
import { LabFrame, Stats, useLabVideo } from "../lab-ui";

/**
 * 04 — HUMAN, SPARSE.
 *
 * The background is discarded rather than dimmed. What survives is the
 * silhouette and the strongest internal structure, so the figure sits in real
 * emptiness instead of a grey wash.
 *
 * This is the mode the production work should lean on: it composes, it leaves
 * room for labels, and it does not read as an ASCII converter.
 */
export default function HumanSparse() {
  const ref = useRef<Compositor | null>(null);
  const get = useCallback(() => ref.current, []);
  const video = useLabVideo("/lab/subject.mp4");

  return (
    <LabFrame
      state="04 Human · sparse"
      note="floor 0.30 · gamma 1.7 · edgeBoost 0.55 — ground discarded, contour and internal structure retained. Edge-weighted ramp."
    >
      <Stats get={get} />
      <TraceField
        ramp={TRACE_RAMP_EDGE}
        historyMs={0}
        style={{ height: "78vh" }}
        label="Figure rendered as a sparse character field"
        setup={(c) => {
          ref.current = c;
          c.add(new MediaSource("subject", () => video.current, {
              floor: 0.3, gamma: 1.7, edgeBoost: 0.55, gain: 1.25, fit: "contain",
            }));
          c.add(new TextSource("labels", [
            { text: "SPARSE", x: 0.02, y: 0.05, weight: 0.9 },
            { text: "GROUND DISCARDED", x: 0.02, y: 0.09, weight: 0.4 },
          ]));
        }}
      />
    </LabFrame>
  );
}
