"use client";

import { useEffect, useRef, useState } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import { Compositor } from "@/lib/tracefield/compositor";
import { PortraitSource, MEDIA_RAMP } from "@/lib/tracefield";
import { LabFrame, createLabVideo, destroyLabVideo } from "../lab-ui";

/**
 * The full tracking cycle, on real footage.
 *
 *   CONTACT      the machine sees a person and writes them sharply
 *   HELD         observation continues; memory reinforces what is seen
 *   DEGRADING    observation stops; memory loses DETAIL before it loses mass
 *   LOST         almost nothing survives
 *   REACQUIRING  intermittent contact; the figure reassembles in fragments
 *
 * The interesting state is DEGRADING. Fading history by a scalar would dim the
 * whole person evenly, which reads as a dimmer switch. Here memory also
 * diffuses, so eyelids and nostrils stop being separable from the skin around
 * them while the mass of a head is still clearly a head. Forgetting a face and
 * turning a face down are different pictures, and only one of them is true.
 *
 * Nothing here is simulated on a timer inside the renderer: the source is
 * genuinely switched off, and what remains on screen is genuinely the decayed
 * contents of the history buffer.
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

type Phase = {
  name: string;
  ms: number;
  note: string;
  /** null = source off, number = duty cycle 0..1 of intermittent contact. */
  contact: number | null;
  historyMs: number;
  diffusion: number;
};

const PHASES: Phase[] = [
  { name: "CONTACT", ms: 2200, contact: 1, historyMs: 240, diffusion: 0,
    note: "a person enters the frame and is written sharply" },
  { name: "HELD", ms: 2600, contact: 1, historyMs: 900, diffusion: 0,
    note: "observation continues — memory reinforces what is still visible" },
  { name: "DEGRADING", ms: 3000, contact: null, historyMs: 900, diffusion: 0.16,
    note: "observation has stopped — fine detail dissolves first, mass persists" },
  { name: "LOST", ms: 1600, contact: null, historyMs: 340, diffusion: 0.22,
    note: "almost nothing survives; what remains is not identifiable" },
  { name: "REACQUIRING", ms: 2600, contact: 0.45, historyMs: 700, diffusion: 0.05,
    note: "intermittent contact — the figure reassembles in fragments" },
];

const TOTAL = PHASES.reduce((s, p) => s + p.ms, 0);

export default function HumanTransition() {
  const vid = useRef<HTMLVideoElement | null>(null);
  const comp = useRef<Compositor | null>(null);
  const src = useRef<PortraitSource | null>(null);
  const [phase, setPhase] = useState(0);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    vid.current = createLabVideo("/lab/portrait.mp4");
    return () => { destroyLabVideo(vid.current); vid.current = null; };
  }, []);

  useEffect(() => {
    let raf = 0;
    const t0 = performance.now();
    // ?hold=DEGRADING runs the cycle normally until that phase is reached and
    // then stops advancing, so a capture is repeatable.
    //
    // It cannot simply start in the held phase: DEGRADING and LOST show what
    // is LEFT of an observation, so the earlier phases have to run first to
    // put something in the history buffer. Freezing on arrival keeps the
    // buffer real — memory goes on decaying and diffusing for as long as the
    // page is open — while the phase itself never moves on.
    const held = new URLSearchParams(window.location.search).get("hold");
    const heldIdx = held ? PHASES.findIndex((q) => q.name === held.toUpperCase()) : -1;
    // &at=1200 additionally arrests the buffer 1200ms into the held phase, so
    // a mid-decay frame can be photographed. Without it the memory keeps
    // fading for as long as the tab is open and every capture is a different
    // depth of forgetting.
    const atParam = new URLSearchParams(window.location.search).get("at");
    const arrestAfter = atParam ? Number(atParam) : NaN;
    let frozen = false;
    let frozenAt = 0;
    const tick = () => {
      const t = (performance.now() - t0) % TOTAL;
      let acc = 0, idx = 0;
      for (let i = 0; i < PHASES.length; i++) {
        if (t < acc + PHASES[i].ms) { idx = i; break; }
        acc += PHASES[i].ms;
      }
      if (heldIdx >= 0) {
        if (idx === heldIdx && !frozen) { frozen = true; frozenAt = performance.now(); }
        if (frozen) {
          idx = heldIdx;
          acc = 0;
          for (let i = 0; i < heldIdx; i++) acc += PHASES[i].ms;
        }
      }
      const p = PHASES[idx];
      const c = comp.current, s = src.current;
      const arrested =
        frozen && isFinite(arrestAfter) && performance.now() - frozenAt > arrestAfter;
      if (c && s) {
        // A very long half-life leaves history untouched frame to frame, which
        // is what "arrested" means: the buffer stops evolving but is otherwise
        // exactly the memory the earlier phases produced.
        c.historyMs = arrested ? 1e9 : p.historyMs;
        c.historyDiffusion = arrested ? 0 : p.diffusion;
        if (p.contact === null) s.enabled = false;
        else if (p.contact >= 1) s.enabled = true;
        else {
          // Intermittent contact at ~7Hz, with the duty cycle ramping up
          // across the phase so reacquisition builds rather than snaps on.
          const local = frozen ? 1 : (t - acc) / p.ms;
          const duty = p.contact * (0.35 + 0.65 * local);
          s.enabled = ((performance.now() / 140) % 1) < duty;
        }
      }
      setPhase(idx);
      setElapsed(frozen ? p.ms : t - acc);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  const p = PHASES[phase];

  return (
    <LabFrame
      state="Human transition"
      note="One field, one real subject. The source is genuinely switched off during DEGRADING and LOST — what you see is the history buffer."
    >
      <div className="flex flex-wrap items-baseline gap-x-4 px-5 py-3">
        {PHASES.map((q, i) => (
          <span key={q.name}
            className={`font-mono text-[10px] tracking-[0.18em] ${i === phase ? "text-white" : "text-grey-3"}`}>
            {q.name}
          </span>
        ))}
      </div>
      <p className="px-5 pb-2 font-mono text-[10px] text-grey-2">
        {p.note} · half-life {p.historyMs}ms · diffusion {p.diffusion}
      </p>
      <div className="mx-5 mb-3 h-px bg-line">
        <div className="h-px bg-white" style={{ width: `${(elapsed / p.ms) * 100}%` }} />
      </div>

      <div className="flex justify-center px-5 pb-10">
        <TraceField
          ramp={MEDIA_RAMP}
          historyMs={900}
          historyDiffusion={0}
          grid={{ fontSize: 9, lineHeight: 10, letterSpacing: 0, maxCells: 14000 }}
          style={{ width: 820, height: 760 }}
          pauseOffscreen={false}
          label="A person being tracked, held, forgotten and reacquired"
          setup={(c) => {
            comp.current = c;
            const s = new PortraitSource("p", () => vid.current, SELECTED as never);
            src.current = s;
            c.add(s);
          }}
        />
      </div>
    </LabFrame>
  );
}
