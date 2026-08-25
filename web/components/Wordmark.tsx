"use client";

import { useEffect, useRef, useState } from "react";

/**
 * The wordmark leaves a trace.
 *
 * On pointer movement across it, a duplicate of the word stays behind for a
 * moment and fades — the project's whole idea compressed into the one element
 * that appears on every screen. It only reacts to movement, so it is still by
 * default and most people will discover it rather than be shown it.
 *
 * Deliberately not animated on a loop, and disabled entirely under
 * prefers-reduced-motion and on touch, where there is no hover to discover.
 */

interface Ghost {
  id: number;
  dx: number;
  dy: number;
}

const GHOST_MS = 620;

export function Wordmark({ text = "Aftertrace" }: { text?: string }) {
  const [ghosts, setGhosts] = useState<Ghost[]>([]);
  const enabledRef = useRef(false);
  const lastRef = useRef(0);
  const seqRef = useRef(0);

  useEffect(() => {
    enabledRef.current =
      window.matchMedia("(pointer: fine)").matches &&
      !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }, []);

  const onMove = (e: React.PointerEvent<HTMLSpanElement>) => {
    if (!enabledRef.current) return;
    const now = performance.now();
    // Throttle: one trace per 90ms, so a fast sweep leaves a few marks, not
    // a smear.
    if (now - lastRef.current < 90) return;
    lastRef.current = now;

    const r = e.currentTarget.getBoundingClientRect();
    // Offset is derived from where the pointer is within the word, so the
    // trace follows the direction of travel rather than jittering randomly.
    const dx = ((e.clientX - r.left) / r.width - 0.5) * 10;
    const dy = ((e.clientY - r.top) / r.height - 0.5) * 5;

    const id = ++seqRef.current;
    setGhosts((g) => [...g.slice(-3), { id, dx, dy }]);
    setTimeout(
      () => setGhosts((g) => g.filter((x) => x.id !== id)),
      GHOST_MS
    );
  };

  return (
    <span
      onPointerMove={onMove}
      className="relative inline-block font-mono text-xs uppercase tracking-[0.32em]"
    >
      {ghosts.map((g) => (
        <span
          key={g.id}
          aria-hidden
          className="pointer-events-none absolute inset-0 whitespace-nowrap text-white"
          style={{
            transform: `translate(${g.dx}px, ${g.dy}px)`,
            animation: `wordmark-decay ${GHOST_MS}ms var(--ease-mech) forwards`,
          }}
        >
          {text}
        </span>
      ))}
      <span className="relative">{text}</span>
    </span>
  );
}
