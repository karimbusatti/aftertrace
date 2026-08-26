"use client";

import { useCallback, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import { NoiseSource, PointerSource, TextSource } from "@/lib/tracefield";
import type { Compositor } from "@/lib/tracefield/compositor";
import { LabFrame, Stats } from "../lab-ui";

/**
 * 02 — POINTER.
 *
 * Contact enters history like any other evidence, so movement leaves a
 * decaying record rather than a trail drawn for its own sake. The cursor is
 * never decorated and nothing floats above the field.
 */
export default function Pointer() {
  const ref = useRef<Compositor | null>(null);
  const get = useCallback(() => ref.current, []);

  return (
    <LabFrame
      state="02 Pointer"
      note="Move across the field. Contact decays on the same 900ms half-life the body uses — the residue is the same mechanism, not a separate effect."
    >
      <Stats get={get} />
      <TraceField
        historyMs={900}
        style={{ height: "78vh", cursor: "crosshair" }}
        label="Field reacting to pointer contact"
        setup={(c) => {
          ref.current = c;
          const pointer = new PointerSource("pointer", { radius: 2.6, strength: 0.9 });
          pointer.attach(c.getHost());
          c.add(new NoiseSource("ambient", { density: 0.003, rate: 4, intensity: 0.25 }));
          c.add(pointer);
          c.add(
            new TextSource("labels", [
              { text: "CONTACT", x: 0.02, y: 0.06, weight: 0.5 },
            ])
          );
          return () => pointer.dispose();
        }}
      />
    </LabFrame>
  );
}
