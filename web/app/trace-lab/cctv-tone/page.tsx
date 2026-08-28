"use client";

import { useEffect, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import { PortraitSource, MEDIA_RAMP, MEDIA_RAMP_SHORT, type Ramp } from "@/lib/tracefield";
import { LabFrame } from "../lab-ui";

/**
 * Scene 01 study — making the city read before the person.
 *
 * The opening field was too texture-forward: buildings, road markings and
 * parked cars carried the same ink as pedestrians, so the image read as noise
 * with a person hidden somewhere in it rather than as a city someone is
 * walking through.
 *
 * Motion energy is the only signal that separates the two without a model, and
 * it needs real playback to exist — a frozen frame has no motion at all — so
 * the clip loops inside shot 1 for the whole study.
 */

const SHOT1_END = 1.30;
const BOX = { width: 330, height: 300 } as const;
const GRID = { fontSize: 6, lineHeight: 7, letterSpacing: 0, maxCells: 12000 };

type V = {
  label: string; note: string; ramp: Ramp;
  o: Record<string, unknown>;
};

const BASE = {
  polarity: "negative", edgeBoost: 0, isolate: false,
  autoLevels: true, fit: "cover",
} as const;

const VARIANTS: V[] = [
  { label: "01 current", note: "no motion term — the before", ramp: MEDIA_RAMP,
    o: { ...BASE, gamma: 5.0, localContrast: 0.45, motionWeight: 0 } },
  { label: "02 motion 0.40", note: "gentle — city still dominant", ramp: MEDIA_RAMP,
    o: { ...BASE, gamma: 5.0, localContrast: 0.45, motionWeight: 0.4 } },
  { label: "03 motion 0.60", note: "static keeps 40% of its tone", ramp: MEDIA_RAMP,
    o: { ...BASE, gamma: 5.0, localContrast: 0.45, motionWeight: 0.6 } },
  { label: "04 motion 0.75", note: "strong — is the city still legible?", ramp: MEDIA_RAMP,
    o: { ...BASE, gamma: 5.0, localContrast: 0.45, motionWeight: 0.75 } },
  { label: "05 motion 0.60 · γ5.6", note: "more black around the movers", ramp: MEDIA_RAMP,
    o: { ...BASE, gamma: 5.6, localContrast: 0.4, motionWeight: 0.6 } },
  { label: "06 motion 0.60 · short ramp", note: "fewer city glyph levels", ramp: MEDIA_RAMP_SHORT,
    o: { ...BASE, gamma: 5.0, localContrast: 0.45, motionWeight: 0.6 } },
  { label: "07 motion 0.60 · slow decay", note: "movers leave a longer wake", ramp: MEDIA_RAMP,
    o: { ...BASE, gamma: 5.0, localContrast: 0.45, motionWeight: 0.6, motionDecay: 0.97 } },
  { label: "08 motion 0.90", note: "over-driven — a spotlight, not surveillance", ramp: MEDIA_RAMP,
    o: { ...BASE, gamma: 5.0, localContrast: 0.45, motionWeight: 0.9 } },
];

export default function Scene01Study() {
  const vid = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    const v = document.createElement("video");
    v.src = "/lab/cctv.mp4";
    v.muted = true; v.playsInline = true; v.preload = "auto"; v.loop = false;
    v.setAttribute("aria-hidden", "true");
    v.style.cssText =
      "position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;pointer-events:none";
    document.body.appendChild(v);
    v.play().catch(() => {});
    vid.current = v;
    // Play once through shot 1 and stop.
    //
    // Looping back to the start was worse than useless: the jump from 1.4s to
    // 0.05s is an enormous inter-frame difference, so every loop re-lit the
    // whole frame as "motion" and the study measured the seek, not the street.
    // Pausing instead freezes the field with its motion state already settled.
    let raf = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      if (v.currentTime >= SHOT1_END && !v.paused) v.pause();
    };
    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      v.pause(); v.removeAttribute("src"); v.load(); v.remove();
    };
  }, []);

  return (
    <LabFrame
      state="Scene 01 study"
      note="Shot 1, looping. Motion energy weights the field so the city quiets and the movers keep their tone."
    >
      <div className="flex flex-wrap gap-x-5 gap-y-6 px-5 py-5">
        {VARIANTS.map((v) => (
          <figure key={v.label} style={{ width: BOX.width }}>
            <figcaption className="mb-1 font-mono text-[10px] uppercase tracking-[0.16em]">
              {v.label}
              <span className="ml-2 normal-case tracking-normal text-grey-3">{v.note}</span>
            </figcaption>
            <TraceField
              ramp={v.ramp}
              historyMs={0}
              grid={GRID}
              style={BOX}
              pauseOffscreen={false}
              setup={(c) => { c.add(new PortraitSource("p", () => vid.current, v.o as never)); }}
            />
          </figure>
        ))}
      </div>
    </LabFrame>
  );
}
