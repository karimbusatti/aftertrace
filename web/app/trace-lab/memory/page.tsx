"use client";

import { useCallback, useRef, useState } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import { MediaSource, TextSource, TRACE_RAMP_EDGE } from "@/lib/tracefield";
import type { Compositor } from "@/lib/tracefield/compositor";
import { LabFrame, Stats, useLabVideo } from "../lab-ui";

/**
 * 06 — TEMPORAL MEMORY.
 *
 * The distinctive behaviour. Sampling each frame independently gives a moving
 * picture made of characters, which is a filter. Keeping a decaying record of
 * what was held gives machine memory: the subject walks on and part of their
 * representation stays where they were.
 *
 * Four half-lives are switchable so the difference is arguable rather than
 * asserted. See the report for which was chosen and why.
 */

const SETTINGS = [
  { ms: 250, note: "barely a smear — reads as latency, not memory" },
  { ms: 500, note: "a short tail; the pose is gone before it registers" },
  { ms: 900, note: "previous position still legible as a body" },
  { ms: 1500, note: "several poses coexist; starts to congest" },
];

export default function Memory() {
  const ref = useRef<Compositor | null>(null);
  const get = useCallback(() => ref.current, []);
  const video = useLabVideo("/lab/subject.mp4", { rate: 0.75 });
  const [ms, setMs] = useState(900);

  const apply = (next: number) => {
    setMs(next);
    const c = ref.current;
    if (c) {
      c.historyMs = next;
      c.getField().clearHistory();
    }
  };

  return (
    <LabFrame
      state="06 Temporal memory"
      note="history = max(current, history × decay). Evidence never dims while still observed; only time removes it."
    >
      <div className="flex flex-wrap items-center gap-2 px-5 py-2">
        {SETTINGS.map((s) => (
          <button
            key={s.ms}
            onClick={() => apply(s.ms)}
            className={`border px-3 py-2 font-mono text-[10px] tracking-[0.14em] transition-colors ${
              ms === s.ms
                ? "border-white bg-white text-ink"
                : "border-line text-grey-1 hover:border-white/50 hover:text-white"
            }`}
          >
            {s.ms}ms
          </button>
        ))}
        <span className="ml-2 font-mono text-[10px] text-grey-2">
          {SETTINGS.find((s) => s.ms === ms)?.note}
        </span>
      </div>
      <Stats get={get} />
      <TraceField
        ramp={TRACE_RAMP_EDGE}
        historyMs={900}
        style={{ height: "72vh" }}
        label="Figure with decaying temporal residue"
        setup={(c) => {
          ref.current = c;
          c.add(new MediaSource("subject", () => video.current, {
              floor: 0.3, gamma: 1.65, edgeBoost: 0.5, gain: 1.2, fit: "contain",
            }));
          c.add(new TextSource("labels", [
            { text: "MEMORY ACTIVE", x: 0.02, y: 0.05, weight: 0.6 },
          ]));
        }}
      />
    </LabFrame>
  );
}
