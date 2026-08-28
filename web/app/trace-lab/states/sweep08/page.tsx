"use client";

import { Temporal } from "../compositions";

/**
 * State 08, six source times, everything else identical.
 *
 * Only the dominant body's frame changes: geometry, crop, tone, type and the
 * two smaller temporal fragments are held constant, so the comparison is about
 * the moment and nothing else.
 */
const TIMES = [1800, 2100, 2400, 5600, 5900, 6200];

export default function Sweep08() {
  return (
    <main style={{ background: "#000", display: "flex", gap: 12, padding: 12 }}>
      {TIMES.map((t) => (
        <figure key={t} style={{ margin: 0, width: 390 }}>
          <figcaption
            style={{
              font: "400 10px/1 var(--font-mono), monospace",
              letterSpacing: "0.24em", color: "#8d8d84", padding: "0 0 8px 2px",
            }}
          >
            {t} MS
          </figcaption>
          <div style={{ position: "relative", width: 390, height: 844, background: "#000", overflow: "hidden" }}>
            <Temporal bodyFreeze={t} />
          </div>
        </figure>
      ))}
    </main>
  );
}
