"use client";

import { useCallback, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import { MediaSource, TextSource, TRACE_RAMP } from "@/lib/tracefield";
import type { Compositor } from "@/lib/tracefield/compositor";
import { LabFrame, Stats, useLabVideo } from "../lab-ui";

/**
 * 03 — HUMAN, FULL FIELD.
 *
 * Every cell carries a glyph. The machine-sees-everything state: no negative
 * space, tone described edge to edge. Useful as a contrast against 04, and as
 * the moment where observation feels total.
 *
 * floor: 0 keeps every cell; gamma near 1 preserves the ground.
 */
export default function HumanFull() {
  const ref = useRef<Compositor | null>(null);
  const get = useCallback(() => ref.current, []);
  const video = useLabVideo("/lab/subject.mp4");

  return (
    <LabFrame
      state="03 Human · full field"
      note="floor 0 · gamma 1.0 · edgeBoost 0.25 — every cell occupied. Original generated footage."
    >
      <Stats get={get} />
      <TraceField
        ramp={TRACE_RAMP}
        historyMs={0}
        style={{ height: "78vh" }}
        label="Figure rendered as a fully occupied character field"
        setup={(c) => {
          ref.current = c;
          c.add(new MediaSource("subject", () => video.current, {
              floor: 0, gamma: 1.0, edgeBoost: 0.25, gain: 1.05, fit: "contain",
            }));
          c.add(new TextSource("labels", [
            { text: "FULL FIELD", x: 0.02, y: 0.05, weight: 0.9, clearBehind: true },
          ]));
        }}
      />
    </LabFrame>
  );
}
