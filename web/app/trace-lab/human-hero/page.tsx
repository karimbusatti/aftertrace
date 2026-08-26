"use client";

import { useEffect, useRef, useState } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import { Compositor } from "@/lib/tracefield/compositor";
import { PortraitSource, MEDIA_RAMP } from "@/lib/tracefield";
import { createLabVideo, destroyLabVideo } from "../lab-ui";

/**
 * The acceptance test.
 *
 * Nothing on this page except the rendered person on black — no chrome, no
 * labels, no grid, no source video. If the figure here does not read as a
 * human being, the treatment is not finished, and no amount of surrounding
 * design will rescue it.
 *
 * Press S to toggle the stats line; it is hidden by default so the screenshot
 * is genuinely person-only.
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

export default function HumanHero() {
  const vid = useRef<HTMLVideoElement | null>(null);
  const comp = useRef<Compositor | null>(null);
  const [stats, setStats] = useState<string | null>(null);
  const [show, setShow] = useState(false);

  useEffect(() => {
    vid.current = createLabVideo("/lab/portrait.mp4");
    return () => { destroyLabVideo(vid.current); vid.current = null; };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "s" || e.key === "S") setShow((v) => !v); };
    window.addEventListener("keydown", onKey);
    const id = setInterval(() => {
      const c = comp.current;
      if (!c) return;
      setStats(`${c.stats.cells} cells · ${Math.round(c.stats.fps)} fps · ${c.stats.frameMs.toFixed(2)} ms · ${c.stats.writes} writes`);
    }, 500);
    return () => { window.removeEventListener("keydown", onKey); clearInterval(id); };
  }, []);

  return (
    <main className="relative flex min-h-dvh items-center justify-center bg-ink">
      <TraceField
        ramp={MEDIA_RAMP}
        historyMs={0}
        grid={{ fontSize: 9, lineHeight: 10, letterSpacing: 0, maxCells: 17000 }}
        style={{ width: "min(96vw, 1000px)", height: "96dvh" }}
        pauseOffscreen={false}
        label="A person rendered as characters"
        setup={(c) => {
          comp.current = c;
          c.add(new PortraitSource("p", () => vid.current, SELECTED as never));
        }}
      />
      {show && stats && (
        <p className="pointer-events-none absolute bottom-2 left-3 font-mono text-[10px] text-grey-3">
          {stats}
        </p>
      )}
    </main>
  );
}
