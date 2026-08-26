"use client";

import { useCallback, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import { MediaSource, TextSource, TRACE_RAMP_EDGE } from "@/lib/tracefield";
import type { Compositor } from "@/lib/tracefield/compositor";
import { LabFrame, Stats, useLabVideo } from "../lab-ui";

/**
 * 05 — HUMAN TURNING.
 *
 * The subject rotates from front-on toward profile between 1.5s and 3.5s of
 * the test clip. Slowed to 0.5x so the silhouette change is legible: the body
 * narrows, internal tone flattens, and the ramp has progressively less to
 * describe. Rotation is carried entirely by the footage — nothing in the
 * engine knows the subject is turning.
 */
export default function HumanTurning() {
  const ref = useRef<Compositor | null>(null);
  const get = useCallback(() => ref.current, []);
  const video = useLabVideo("/lab/subject.mp4", { rate: 0.5 });

  return (
    <LabFrame
      state="05 Human · turning"
      note="0.5x playback. Silhouette narrows front-on to profile; density falls with it. Rotation comes from the source, not the engine."
    >
      <Stats get={get} />
      <TraceField
        ramp={TRACE_RAMP_EDGE}
        historyMs={220}
        style={{ height: "78vh" }}
        label="Figure turning, rendered as characters"
        setup={(c) => {
          ref.current = c;
          c.add(new MediaSource("subject", () => video.current, {
              floor: 0.26, gamma: 1.55, edgeBoost: 0.5, gain: 1.2, fit: "contain",
            }));
          c.add(new TextSource("labels", [
            { text: "ORIENTATION CHANGING", x: 0.02, y: 0.05, weight: 0.55 },
          ]));
        }}
      />
    </LabFrame>
  );
}
