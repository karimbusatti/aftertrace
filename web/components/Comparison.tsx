"use client";

import { useCallback, useEffect, useRef, useState } from "react";

/**
 * HUMAN ↔ MACHINE.
 *
 * The same moment, twice: what the camera recorded on the left, what the
 * machine made of it on the right, split by a divider you drag. This is the
 * comparison the whole project exists to make, so it gets the largest surface
 * and the most careful implementation.
 *
 * Two things matter and are easy to get wrong:
 *
 * 1. Synchronisation. Two <video> elements drift — different decode timing,
 *    different keyframes. The original is the clock; the machine copy is
 *    corrected toward it whenever it slips past a threshold. Correcting every
 *    frame would stutter, so we only intervene when the gap is visible.
 *
 * 2. Input. Pointer events cover mouse, touch and pen with one path, and
 *    setPointerCapture keeps the drag alive when the finger leaves the element.
 *
 * Press and hold anywhere reveals the human view entirely — the secondary
 * gesture, and the one people tend to find by accident.
 */

const DRIFT_TOLERANCE = 0.08; // seconds before we correct the follower

interface ComparisonProps {
  humanSrc: string;
  machineSrc: string;
  /** Shown in the corner label under MACHINE. */
  effectName: string;
}

export function Comparison({ humanSrc, machineSrc, effectName }: ComparisonProps) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const humanRef = useRef<HTMLVideoElement>(null);
  const machineRef = useRef<HTMLVideoElement>(null);

  const [pos, setPos] = useState(50);
  const [dragging, setDragging] = useState(false);
  const [holding, setHolding] = useState(false);
  const [hintSeen, setHintSeen] = useState(false);

  // Keep the two elements aligned. The original is the reference clock.
  useEffect(() => {
    const human = humanRef.current;
    const machine = machineRef.current;
    if (!human || !machine) return;

    const sync = () => {
      if (machine.readyState < 2 || human.readyState < 2) return;
      const drift = Math.abs(machine.currentTime - human.currentTime);
      if (drift > DRIFT_TOLERANCE) machine.currentTime = human.currentTime;
    };

    const startBoth = () => {
      machine.play().catch(() => {});
      human.play().catch(() => {});
    };

    human.addEventListener("timeupdate", sync);
    human.addEventListener("play", startBoth);
    human.addEventListener("pause", () => machine.pause());
    human.addEventListener("seeked", () => {
      machine.currentTime = human.currentTime;
    });

    return () => {
      human.removeEventListener("timeupdate", sync);
      human.removeEventListener("play", startBoth);
    };
  }, [humanSrc, machineSrc]);

  const setFromClientX = useCallback((clientX: number) => {
    const el = wrapRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const next = ((clientX - r.left) / r.width) * 100;
    setPos(Math.max(0, Math.min(100, next)));
  }, []);

  const onPointerDown = (e: React.PointerEvent) => {
    // A press on the handle drags. A press anywhere else reveals the human
    // view for as long as it is held.
    const onHandle = (e.target as HTMLElement).dataset.handle === "true";
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    setHintSeen(true);
    if (onHandle) {
      setDragging(true);
      setFromClientX(e.clientX);
    } else {
      setHolding(true);
    }
  };

  const onPointerMove = (e: React.PointerEvent) => {
    if (dragging) setFromClientX(e.clientX);
  };

  const endGesture = (e: React.PointerEvent) => {
    (e.currentTarget as HTMLElement).releasePointerCapture?.(e.pointerId);
    setDragging(false);
    setHolding(false);
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    const step = e.shiftKey ? 10 : 2;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setPos((p) => Math.max(0, p - step));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setPos((p) => Math.min(100, p + step));
    } else if (e.key === "Home") {
      e.preventDefault();
      setPos(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setPos(100);
    }
  };

  // While holding, the machine layer is clipped away entirely.
  const clipFrom = holding ? 100 : pos;

  return (
    <div className="select-none">
      <div
        ref={wrapRef}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endGesture}
        onPointerCancel={endGesture}
        className="relative touch-none bg-ink"
      >
        {/* HUMAN — the reference layer, and the element that defines the box. */}
        <video
          ref={humanRef}
          src={humanSrc}
          autoPlay
          loop
          muted
          playsInline
          className="block max-h-[78vh] w-full bg-ink object-contain"
        />

        {/* MACHINE — overlaid, revealed from the divider rightward. */}
        <div
          className="absolute inset-0"
          style={{
            clipPath: `inset(0 0 0 ${clipFrom}%)`,
            transition: holding ? "clip-path 260ms var(--ease-mech)" : "none",
          }}
        >
          <video
            ref={machineRef}
            src={machineSrc}
            autoPlay
            loop
            muted
            playsInline
            className="absolute inset-0 h-full w-full bg-ink object-contain"
          />
        </div>

        {/* Divider */}
        <div
          className="pointer-events-none absolute inset-y-0 w-px bg-white/70"
          style={{
            left: `${clipFrom}%`,
            opacity: holding ? 0 : 1,
            transition: holding ? "opacity 200ms" : "none",
          }}
        />

        {/* Handle — the only draggable target, and the keyboard control. */}
        <div
          data-handle="true"
          role="slider"
          tabIndex={0}
          aria-label="Reveal machine interpretation. Left and right arrows adjust."
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(pos)}
          aria-valuetext={`${Math.round(pos)}% machine`}
          onKeyDown={onKeyDown}
          className="absolute top-1/2 z-10 flex h-11 w-11 -translate-x-1/2 -translate-y-1/2
                     cursor-ew-resize items-center justify-center
                     focus-visible:outline focus-visible:outline-2 focus-visible:outline-white"
          style={{ left: `${clipFrom}%`, opacity: holding ? 0 : 1 }}
        >
          <span
            data-handle="true"
            className="pointer-events-none block h-11 w-11 border border-white/70 bg-ink/60"
          />
          <span
            data-handle="true"
            aria-hidden
            className="pointer-events-none absolute font-mono text-[9px] tracking-[0.1em] text-white"
          >
            ↔
          </span>
        </div>

        {/* Corner labels */}
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-28 bg-gradient-to-t from-ink via-ink/70 to-transparent" />
        <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between p-4 md:p-5">
          <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-white">
            Human
          </p>
          <p className="text-right font-mono text-[10px] uppercase tracking-[0.22em] text-white">
            Machine
            <span className="mt-1 block text-grey-1">{effectName}</span>
          </p>
        </div>
      </div>

      <p
        className={`meta mt-3 px-6 transition-opacity duration-500 md:px-10 ${
          hintSeen ? "opacity-0" : "opacity-100"
        }`}
      >
        Drag the divider · press and hold for the human view
      </p>
    </div>
  );
}
