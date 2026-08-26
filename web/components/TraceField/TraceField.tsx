"use client";

import { useEffect, useRef } from "react";
import { Compositor, type CompositorOptions } from "@/lib/tracefield/compositor";

/**
 * React wrapper. It owns the host element and nothing else.
 *
 * There is no per-frame React state anywhere in this component. `setup` runs
 * once when the compositor is created and hands the caller imperative control;
 * from then on the frame loop writes into the host element directly. A field of
 * 12,000 cells as React nodes would be a non-starter, and even one state update
 * per frame would put the reconciler on the hot path for no benefit.
 */

export interface TraceFieldProps extends CompositorOptions {
  /** Register sources and keep any references you need. */
  setup?: (c: Compositor) => void | (() => void);
  className?: string;
  style?: React.CSSProperties;
  /** Pause when scrolled out of view. Default true. */
  pauseOffscreen?: boolean;
  /** Skip the loop entirely and draw one frame. */
  staticFrame?: boolean;
  label?: string;
}

export function TraceField({
  setup,
  className,
  style,
  pauseOffscreen = true,
  staticFrame = false,
  label,
  ...options
}: TraceFieldProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const compRef = useRef<Compositor | null>(null);

  // Deliberately runs once. Options are read at construction; changing them
  // later is done through the Compositor instance handed to `setup`, not by
  // tearing the field down and rebuilding its buffers.
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const comp = new Compositor(host, options);
    compRef.current = comp;
    const teardown = setup?.(comp);

    if (staticFrame) {
      comp.step(performance.now());
    } else {
      comp.start();
    }

    const ro = new ResizeObserver(() => {
      comp.resize();
      if (staticFrame) comp.step(performance.now());
    });
    ro.observe(host);

    let io: IntersectionObserver | null = null;
    if (pauseOffscreen && !staticFrame && typeof IntersectionObserver !== "undefined") {
      io = new IntersectionObserver(
        ([e]) => (e.isIntersecting ? comp.start() : comp.stop()),
        { rootMargin: "120px", threshold: 0.01 }
      );
      io.observe(host);
    }

    const onVisibility = () => {
      if (staticFrame) return;
      if (document.hidden) comp.stop();
      else comp.start();
    };
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      io?.disconnect();
      ro.disconnect();
      if (typeof teardown === "function") teardown();
      comp.destroy();
      compRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div
      ref={hostRef}
      className={className}
      style={{ overflow: "hidden", ...style }}
      role={label ? "img" : undefined}
      aria-label={label}
    />
  );
}
