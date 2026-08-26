"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import type { Compositor } from "@/lib/tracefield/compositor";

/**
 * Developer-only chrome for the trace lab. Deliberately plain: this is an
 * instrument bench, not a designed page. Nothing here ships.
 */

import { LAB_STATES } from "./lab-states";

export function LabFrame({
  state,
  note,
  children,
}: {
  state: string;
  note?: string;
  children: React.ReactNode;
}) {
  return (
    <main className="min-h-dvh bg-ink">
      <header className="flex flex-wrap items-baseline justify-between gap-3 border-b border-line px-5 py-3">
        <span className="font-mono text-[10px] uppercase tracking-[0.28em]">
          Trace lab · {state}
        </span>
        <nav className="flex flex-wrap gap-x-3 gap-y-1">
          {LAB_STATES.map((s) => (
            <Link
              key={s.slug}
              href={`/trace-lab/${s.slug}`}
              className="font-mono text-[10px] tracking-[0.14em] text-grey-2 transition-colors hover:text-white"
            >
              {s.id}
            </Link>
          ))}
          <Link
            href="/trace-lab/benchmark"
            className="font-mono text-[10px] tracking-[0.14em] text-grey-2 transition-colors hover:text-white"
          >
            BENCH
          </Link>
        </nav>
      </header>
      {note && (
        <p className="border-b border-line-soft px-5 py-2 font-mono text-[10px] leading-relaxed text-grey-2">
          {note}
        </p>
      )}
      {children}
    </main>
  );
}

/** Live readout of compositor stats, updated off the render path. */
export function Stats({ get }: { get: () => Compositor | null }) {
  const [s, setS] = useState({ fps: 0, frameMs: 0, writes: 0, cells: 0 });
  useEffect(() => {
    const id = setInterval(() => {
      const c = get();
      if (!c) return;
      setS({
        fps: Math.round(c.stats.fps),
        frameMs: +c.stats.frameMs.toFixed(2),
        writes: c.stats.writes,
        cells: c.stats.cells,
      });
    }, 500);
    return () => clearInterval(id);
  }, [get]);

  return (
    <p className="px-5 py-2 font-mono text-[10px] tracking-[0.14em] text-grey-2">
      {s.cells} cells · {s.fps} fps · {s.frameMs}ms/frame · {s.writes} dom writes
    </p>
  );
}

/**
 * A video element the lab controls directly. Kept out of the layout because
 * the field is the output — the source is only ever a frame provider.
 */
/**
 * Create a frame-source video for a field.
 *
 * The element is attached to the document but visually hidden. A fully
 * detached <video> is not reliably decoded — Chrome would report readyState 0
 * indefinitely and every drawImage produced an empty frame, so the field
 * rendered labels and nothing else. Keeping it in the tree, 1px and
 * transparent, makes decoding deterministic without showing the source.
 */
export function createLabVideo(
  src: string,
  opts: { rate?: number; loop?: boolean; startAt?: number } = {}
): HTMLVideoElement {
  const v = document.createElement("video");
  v.src = src;
  v.muted = true;
  v.loop = opts.loop ?? true;
  v.playsInline = true;
  v.preload = "auto";
  v.setAttribute("aria-hidden", "true");
  v.style.cssText =
    "position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;pointer-events:none";
  if (opts.rate) v.playbackRate = opts.rate;
  document.body.appendChild(v);

  const begin = () => {
    if (opts.startAt !== undefined) {
      try { v.currentTime = opts.startAt; } catch { /* not seekable yet */ }
    }
    if (opts.rate) v.playbackRate = opts.rate;
    v.play().catch(() => {});
  };
  if (v.readyState >= 1) begin();
  else v.addEventListener("loadedmetadata", begin, { once: true });

  return v;
}

export function destroyLabVideo(v: HTMLVideoElement | null): void {
  if (!v) return;
  v.pause();
  v.removeAttribute("src");
  v.load();
  v.remove();
}

export function useLabVideo(
  src: string,
  opts: { rate?: number; loop?: boolean; startAt?: number } = {}
) {
  const ref = useRef<HTMLVideoElement | null>(null);
  useEffect(() => {
    ref.current = createLabVideo(src, opts);
    return () => {
      destroyLabVideo(ref.current);
      ref.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return ref;
}
