"use client";

import { useEffect, useRef, useState } from "react";

/**
 * The opening move: the interface quietly demonstrates that it is watching.
 *
 * A small coordinate readout follows the pointer with deliberate latency, and
 * previous positions persist briefly as decaying marks. That is the whole
 * premise of the project stated as an interaction rather than a paragraph —
 * something is noticing your movement, and it keeps a short memory of it.
 *
 * Restraint is the point. No targeting reticles, no "TARGET ACQUIRED", no red.
 * A 1px mark, two numbers, and a lag you feel more than see.
 *
 * Everything is drawn to a canvas and driven by a single rAF loop, so it costs
 * one composited layer rather than a React render per mouse event.
 */

interface Trace {
  x: number;
  y: number;
  born: number;
}

const TRAIL_MS = 900;
const MAX_TRACES = 28;
/** How much of the remaining distance the marker closes per frame. */
const FOLLOW = 0.12;

export function Observer() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [active, setActive] = useState(false);
  const [label, setLabel] = useState({ x: 0, y: 0, visible: false });
  // The coordinate readout belongs to the opening. Past the first screen it
  // would sit on top of real content — it collided with the effect
  // descriptions — so it recedes once the premise has landed. The 1px lock
  // keeps following, because that costs nothing and obscures nothing.
  const [inOpening, setInOpening] = useState(true);

  useEffect(() => {
    const onScroll = () => setInOpening(window.scrollY < window.innerHeight * 0.7);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    // Pointer observation is a desktop idea. On touch there is no persistent
    // cursor to observe, and faking one would be noise.
    const fine = window.matchMedia("(pointer: fine)").matches;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!fine || reduced) return;

    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let raf = 0;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    // Target = true pointer. Eased = what the machine has caught up to.
    const target = { x: -1, y: -1 };
    const eased = { x: -1, y: -1 };
    let traces: Trace[] = [];
    let lastSample = 0;
    let seen = false;

    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(window.innerWidth * dpr);
      canvas.height = Math.floor(window.innerHeight * dpr);
      canvas.style.width = `${window.innerWidth}px`;
      canvas.style.height = `${window.innerHeight}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener("resize", resize);

    const onMove = (e: PointerEvent) => {
      target.x = e.clientX;
      target.y = e.clientY;
      if (!seen) {
        seen = true;
        eased.x = e.clientX;
        eased.y = e.clientY;
        setActive(true);
      }
    };
    const onLeave = () => setActive(false);
    const onEnter = () => seen && setActive(true);

    window.addEventListener("pointermove", onMove, { passive: true });
    document.addEventListener("pointerleave", onLeave);
    document.addEventListener("pointerenter", onEnter);

    const draw = (now: number) => {
      raf = requestAnimationFrame(draw);
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      if (!seen) return;

      // The lag is the message: the machine is a step behind what you did.
      eased.x += (target.x - eased.x) * FOLLOW;
      eased.y += (target.y - eased.y) * FOLLOW;

      // Sample the true path, not the eased one — these are where you were.
      if (now - lastSample > 55) {
        lastSample = now;
        traces.push({ x: target.x, y: target.y, born: now });
        if (traces.length > MAX_TRACES) traces.shift();
      }
      traces = traces.filter((t) => now - t.born < TRAIL_MS);

      // Decaying record of previous positions.
      for (const t of traces) {
        const age = (now - t.born) / TRAIL_MS;
        const alpha = (1 - age) * 0.42;
        ctx.fillStyle = `rgba(255,255,255,${alpha})`;
        ctx.fillRect(Math.round(t.x), Math.round(t.y), 1, 1);
      }

      // Current lock: an open bracket pair, 1px, no fill.
      const x = Math.round(eased.x);
      const y = Math.round(eased.y);
      const r = 11;
      ctx.strokeStyle = "rgba(255,255,255,0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      // corners only — reads as a measurement, not a crosshair
      ctx.moveTo(x - r, y - r + 4); ctx.lineTo(x - r, y - r); ctx.lineTo(x - r + 4, y - r);
      ctx.moveTo(x + r - 4, y - r); ctx.lineTo(x + r, y - r); ctx.lineTo(x + r, y - r + 4);
      ctx.moveTo(x + r, y + r - 4); ctx.lineTo(x + r, y + r); ctx.lineTo(x + r - 4, y + r);
      ctx.moveTo(x - r + 4, y + r); ctx.lineTo(x - r, y + r); ctx.lineTo(x - r, y + r - 4);
      ctx.stroke();

      setLabel((prev) =>
        prev.x === x && prev.y === y && prev.visible
          ? prev
          : { x, y, visible: true }
      );
    };
    raf = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", onMove);
      document.removeEventListener("pointerleave", onLeave);
      document.removeEventListener("pointerenter", onEnter);
    };
  }, []);

  return (
    <>
      <canvas
        ref={canvasRef}
        aria-hidden
        className={`pointer-events-none fixed inset-0 z-40 transition-opacity duration-500 ${
          active ? "opacity-100" : "opacity-0"
        }`}
      />
      {/*
        The readout sits in a fixed corner rather than chasing the cursor —
        a instrument panel reporting on you, not a tooltip attached to you.
      */}
      <div
        aria-hidden
        className={`pointer-events-none fixed bottom-4 right-4 z-40 hidden text-right transition-opacity duration-500 md:block ${
          active && label.visible && inOpening ? "opacity-100" : "opacity-0"
        }`}
      >
        <p className="font-mono text-[10px] uppercase leading-relaxed tracking-[0.22em] text-grey-3">
          PTR_001
        </p>
        <p className="font-mono text-[10px] tabular-nums leading-relaxed tracking-[0.18em] text-grey-2">
          x {String(label.x).padStart(4, "0")}
          <br />
          y {String(label.y).padStart(4, "0")}
        </p>
      </div>
    </>
  );
}
