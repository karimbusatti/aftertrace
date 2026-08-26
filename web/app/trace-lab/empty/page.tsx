"use client";

import { useCallback, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import { NoiseSource, TextSource } from "@/lib/tracefield";
import type { Compositor } from "@/lib/tracefield/compositor";
import { LabFrame, Stats } from "../lab-ui";

/**
 * 01 — EMPTY.
 *
 * The instrument is on and registering almost nothing. This is the baseline
 * the whole system is measured against: if this state is not quiet, nothing
 * built on top of it will be.
 */
export default function Empty() {
  const ref = useRef<Compositor | null>(null);
  const get = useCallback(() => ref.current, []);

  return (
    <LabFrame
      state="01 Empty"
      note="Ambient contact only. ~4 cells in 1000 lit, at the bottom of the ramp. One label written into the grid."
    >
      <Stats get={get} />
      <TraceField
        historyMs={700}
        style={{ height: "78vh" }}
        label="Empty field with ambient machine contact"
        setup={(c) => {
          ref.current = c;
          c.add(new NoiseSource("ambient", { density: 0.004, rate: 5, intensity: 0.28 }));
          c.add(
            new TextSource("labels", [
              { text: "FIELD ACTIVE", x: 0.02, y: 0.06, weight: 0.5 },
              { text: "NO SUBJECT", x: 0.02, y: 0.11, weight: 0.35 },
            ])
          );
        }}
      />
    </LabFrame>
  );
}
