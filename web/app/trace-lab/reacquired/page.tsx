"use client";

import { useCallback, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import {
  MediaSource, TextSource, TrackerSource, TRACE_RAMP_EDGE,
} from "@/lib/tracefield";
import type { Compositor } from "@/lib/tracefield/compositor";
import { LabFrame, Stats, useLabVideo } from "../lab-ui";

/**
 * 07 — TRACK LOST.
 *
 * The test clip walks the figure behind an occluding column at ~6s. Evidence
 * genuinely falls below threshold and the tracker's lock genuinely breaks —
 * LOST is an event produced by the footage, not a caption on a timer. Memory
 * keeps the last pose visible after the subject is gone, which is precisely
 * the state the project is named after.
 */
export default function Reacquired() {
  const ref = useRef<Compositor | null>(null);
  const get = useCallback(() => ref.current, []);
  const video = useLabVideo("/lab/subject.mp4", { rate: 1.0 });

  return (
    <LabFrame
      state="08 Track reacquired"
      note="The same clip, held past the occluder. The subject re-emerges, coverage recovers, and the tracker establishes a NEW id — it has no re-identification and does not pretend otherwise."
    >
      <Stats get={get} />
      <TraceField
        ramp={TRACE_RAMP_EDGE}
        historyMs={1400}
        style={{ height: "74vh" }}
        label="Figure re-emerging, track reacquired"
        setup={(c) => {
          ref.current = c;
          c.add(new MediaSource("subject", () => video.current, {
              floor: 0.3, gamma: 1.6, edgeBoost: 0.5, gain: 1.2, fit: "contain",
            }));

          const tracker = new TrackerSource("tracker", { threshold: 0.34, patience: 6 });
          c.add(tracker);

          const labels = new TextSource("labels", []);
          c.add(labels);

          // Labels are rebuilt from the tracker's real state each frame. They
          // are written into the grid by TextSource, never rendered as DOM.
          const sync: import("@/lib/tracefield").Source = {
            id: "label-sync",
            write() {
              const s = tracker.state;
              const id = String(s.trackId).padStart(2, "0");
              labels.set([
                { text: s.locked ? (s.trackId > 1 ? `TRACK ${id} / REACQUIRED` : `TRACK ${id}`) : `TRACK ${id} / LOST`,
                  x: 0.02, y: 0.05, weight: 0.95, clearBehind: true },
                { text: s.locked ? `HELD ${s.heldFrames}` : `LAST SEEN ${s.lostFrames}F AGO`,
                  x: 0.02, y: 0.09, weight: 0.5, clearBehind: true },
                ...(s.locked && s.col >= 0
                  ? [{ text: "+", x: s.col / Math.max(1, c.getGrid().cols - 1),
                       y: s.row / Math.max(1, c.getGrid().rows - 1), weight: 1 } as const]
                  : []),
              ]);
            },
          };
          c.add(sync);
        }}
      />
    </LabFrame>
  );
}
