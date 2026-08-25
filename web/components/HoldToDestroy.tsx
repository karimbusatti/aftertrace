"use client";

import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Destruction should take a moment of intent.
 *
 * A press that has to be held, with the fill showing how much longer. Releasing
 * early cancels and the fill retreats — nothing is destroyed by a slip. The
 * hold is not theatre: it is the same weight the action deserves, and it makes
 * the moment of deletion something you feel rather than something you click
 * past.
 *
 * Keyboard users get the same behaviour by holding Enter or Space.
 */

const HOLD_MS = 1100;

export function HoldToDestroy({
  onComplete,
  disabled,
  label = "Hold to destroy",
  busyLabel = "Destroying…",
}: {
  onComplete: () => void;
  disabled?: boolean;
  label?: string;
  busyLabel?: string;
}) {
  const [progress, setProgress] = useState(0);
  const [busy, setBusy] = useState(false);
  const rafRef = useRef<number | null>(null);
  const startRef = useRef<number | null>(null);
  const firedRef = useRef(false);
  const reducedRef = useRef(false);

  useEffect(() => {
    reducedRef.current = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  const stop = useCallback(() => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    startRef.current = null;
    if (!firedRef.current) setProgress(0);
  }, []);

  const begin = useCallback(() => {
    if (disabled || busy || firedRef.current) return;

    const tick = (now: number) => {
      if (startRef.current === null) startRef.current = now;
      const p = Math.min(1, (now - startRef.current) / HOLD_MS);
      setProgress(p);
      if (p >= 1) {
        firedRef.current = true;
        setBusy(true);
        stop();
        onComplete();
        return;
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  }, [disabled, busy, onComplete, stop]);

  return (
    <button
      type="button"
      disabled={disabled || busy}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        begin();
      }}
      onPointerUp={stop}
      onPointerCancel={stop}
      onPointerLeave={stop}
      onKeyDown={(e) => {
        if ((e.key === "Enter" || e.key === " ") && !e.repeat) {
          e.preventDefault();
          begin();
        }
      }}
      onKeyUp={(e) => {
        if (e.key === "Enter" || e.key === " ") stop();
      }}
      onBlur={stop}
      aria-label={`${label}. Press and hold to confirm.`}
      className="relative w-full touch-none overflow-hidden border border-line px-6 py-4
                 font-mono text-[11px] uppercase tracking-[0.18em]
                 transition-colors duration-200
                 hover:border-alert disabled:cursor-not-allowed disabled:opacity-50
                 sm:w-auto"
    >
      {/* The fill is the timer. It only exists while the press is held. */}
      <span
        aria-hidden
        className="absolute inset-y-0 left-0 bg-alert"
        style={{
          width: `${progress * 100}%`,
          transition: progress === 0 ? "width 220ms var(--ease-mech)" : "none",
        }}
      />
      <span className="relative">{busy ? busyLabel : label}</span>
    </button>
  );
}
