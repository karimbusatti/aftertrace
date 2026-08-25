"use client";

import { useEffect, useState } from "react";
import type { RenderProgress } from "@/lib/api";
import { contextNotes } from "@/lib/copy";

/**
 * Watching the machine work.
 *
 * Every number here is reported by the pipeline: current frame, total frames,
 * live tracks, features held by the analyser. When a value has not been
 * measured yet it shows as dashes rather than a zero or an estimate, and the
 * phase changes only when the backend genuinely enters that phase.
 *
 * The bar is the one place a proportion appears, and it is a true ratio of
 * frames completed — not a timer pretending to be one.
 */

const PHASE_LABEL: Record<RenderProgress["phase"], string> = {
  queued: "Queued",
  preparing: "Reading clip",
  analysing_audio: "Analysing audio",
  rendering: "Rendering",
  encoding: "Encoding",
  done: "Complete",
  error: "Failed",
};

function Readout({ label, value }: { label: string; value: string }) {
  return (
    <div className="border-t border-line-faint pt-3">
      <p className="font-mono text-lg tabular-nums leading-none md:text-xl">
        {value}
      </p>
      <p className="meta-label mt-2.5">{label}</p>
    </div>
  );
}

export function Working({ progress }: { progress: RenderProgress | null }) {
  const [noteIndex, setNoteIndex] = useState(() =>
    Math.floor(Math.random() * contextNotes.length)
  );

  useEffect(() => {
    const id = setInterval(
      () => setNoteIndex((i) => (i + 1) % contextNotes.length),
      9000
    );
    return () => clearInterval(id);
  }, []);

  const frame = progress?.frame ?? null;
  const total = progress?.total_frames ?? null;
  const ratio = frame !== null && total ? Math.min(frame / total, 1) : null;
  const note = contextNotes[noteIndex];
  const phase = progress?.phase ?? "queued";

  const dash = "—";

  return (
    <section
      className="relative overflow-hidden border-t border-line"
      aria-live="polite"
      aria-busy="true"
    >
      {/* One scan line, only while working. */}
      <div
        aria-hidden
        className="pointer-events-none absolute inset-x-0 top-0 h-px
                   bg-gradient-to-r from-transparent via-white/50 to-transparent
                   animate-scan"
      />

      <div className="px-6 py-14 md:px-10 md:py-20">
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <p className="meta-label">{PHASE_LABEL[phase]}</p>
          <p className="font-mono text-[10px] tabular-nums tracking-[0.2em] text-grey-2">
            {(progress?.elapsed_seconds ?? 0).toFixed(1)}s
          </p>
        </div>

        {/* Frame counter is the headline: the machine's actual position. */}
        <p className="mt-8 font-mono text-5xl tabular-nums tracking-tightest md:text-7xl">
          {frame !== null ? String(frame).padStart(3, "0") : dash}
          <span className="text-grey-3">
            {" / "}
            {total !== null ? String(total).padStart(3, "0") : dash}
          </span>
        </p>
        <p className="meta-label mt-4">Frames</p>

        {/* True completion ratio, or nothing at all. */}
        <div className="mt-10 h-px w-full max-w-2xl bg-line-faint">
          {ratio !== null && (
            <div
              className="h-px bg-white transition-[width] duration-500 ease-mech"
              style={{ width: `${ratio * 100}%` }}
            />
          )}
        </div>

        <div className="mt-12 grid max-w-3xl grid-cols-2 gap-x-8 gap-y-6 md:grid-cols-3 md:gap-x-12">
          <Readout
            label="Tracks active"
            value={progress?.tracks_active !== null && progress?.tracks_active !== undefined
              ? String(progress.tracks_active)
              : dash}
          />
          <Readout
            label="Features held"
            value={progress?.features_held !== null && progress?.features_held !== undefined
              ? String(progress.features_held)
              : dash}
          />
          <Readout
            label="Completed"
            value={ratio !== null ? `${Math.floor(ratio * 100)}%` : dash}
          />
        </div>

        <div className="mt-16 max-w-xl border-t border-line-soft pt-6">
          <p className="meta-label">External context, not this clip</p>
          <p
            key={noteIndex}
            className="animate-fade mt-4 text-sm leading-relaxed text-grey-1"
          >
            {note.text}
          </p>
          <p className="meta mt-3 text-grey-3">{note.source}</p>
        </div>
      </div>
    </section>
  );
}
