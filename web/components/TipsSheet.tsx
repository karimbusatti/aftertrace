"use client";

import { useEffect, useRef } from "react";
import { tipsSections, methodology, contextNotes } from "@/lib/copy";
import type { SourceAnalysis } from "@/lib/api";

interface TipsSheetProps {
  isOpen: boolean;
  onClose: () => void;
  /** Present only after a render, so section one can be specific. */
  analysis?: SourceAnalysis | null;
}

const IMPACT: Record<string, string> = {
  high: "High",
  medium: "Medium",
  low: "Low",
};

function Section({
  index,
  title,
  children,
}: {
  index: string;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="border-t border-line pt-8">
      <div className="flex items-baseline gap-4">
        <span className="meta-label">{index}</span>
        <h3 className="text-2xl font-semibold tracking-tightest md:text-3xl">
          {title}
        </h3>
      </div>
      <div className="mt-6">{children}</div>
    </section>
  );
}

export function TipsSheet({ isOpen, onClose, analysis }: TipsSheetProps) {
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const restoreRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    restoreRef.current = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
        return;
      }
      if (e.key !== "Tab" || !panelRef.current) return;
      const f = panelRef.current.querySelectorAll<HTMLElement>(
        'button, a[href], [tabindex]:not([tabindex="-1"])'
      );
      if (!f.length) return;
      const first = f[0];
      const last = f[f.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };

    document.addEventListener("keydown", onKeyDown);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = prev;
      restoreRef.current?.focus?.();
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50">
      <div className="absolute inset-0 bg-ink/90" onClick={onClose} aria-hidden />

      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-label="What this showed, and what it didn't"
        className="absolute inset-y-0 right-0 flex w-full max-w-3xl flex-col border-l border-line bg-ink"
      >
        <div className="flex items-baseline justify-between border-b border-line px-6 py-5 md:px-10">
          <h2 className="font-mono text-xs uppercase tracking-[0.28em]">
            What this showed
          </h2>
          <button
            ref={closeRef}
            onClick={onClose}
            className="meta transition-colors duration-200 hover:text-white"
          >
            Close
          </button>
        </div>

        <div className="flex-1 space-y-12 overflow-y-auto px-6 py-10 pb-[max(2.5rem,env(safe-area-inset-bottom))] md:px-10">
          {/* 01 — what this run actually measured ------------------------- */}
          <Section index="01" title="What this experiment showed">
            {analysis ? (
              <>
                <p className="max-w-xl text-sm leading-relaxed text-grey-1">
                  On your clip, generic corner features could be followed for a
                  median of {analysis.median_track_seconds.toFixed(2)} seconds,
                  with the single longest track lasting{" "}
                  {analysis.longest_track_seconds.toFixed(2)} seconds.{" "}
                  {Math.round(analysis.long_track_ratio * 100)}% of tracks
                  survived beyond {analysis.timeline_reference_seconds} seconds.
                </p>
                <p className="mt-4 max-w-xl text-sm leading-relaxed text-grey-1">
                  {analysis.face_detection_ran &&
                  analysis.peak_faces_visible !== null
                    ? `A face was visible in ${Math.round(
                        (analysis.face_visible_ratio ?? 0) * 100
                      )}% of frames, with at most ${
                        analysis.peak_faces_visible
                      } visible at once. No identity was computed from it.`
                    : "The effect you chose does not run face detection, so nothing about faces was measured in this run."}
                </p>
              </>
            ) : (
              <p className="max-w-xl text-sm leading-relaxed text-grey-1">
                Render a clip and this section will describe what was measured
                in that specific run.
              </p>
            )}
            <p className="meta mt-5 max-w-xl leading-relaxed">
              That is the entire finding. It says how followable the footage was,
              not who is in it.
            </p>
          </Section>

          {/* 02 — the wider field, clearly separated --------------------- */}
          <Section index="02" title="Beyond Aftertrace">
            <p className="max-w-xl text-sm leading-relaxed text-grey-1">
              None of the following was demonstrated by this tool. It is context
              about what the field can do, with sources.
            </p>
            <ul className="mt-6">
              {contextNotes.map((n) => (
                <li key={n.text} className="border-t border-line-faint py-4">
                  <p className="max-w-2xl text-sm leading-relaxed text-grey-1">
                    {n.text}
                  </p>
                  <p className="meta mt-2 text-grey-3">{n.source}</p>
                </li>
              ))}
            </ul>
          </Section>

          {/* 03 — practical -------------------------------------------- */}
          <Section index="03" title="Practical privacy">
            <div className="space-y-10">
              {tipsSections.map((s) => (
                <div key={s.id}>
                  <h4 className="font-mono text-[11px] uppercase tracking-[0.2em]">
                    {s.title}
                  </h4>
                  <p className="mt-2 max-w-xl text-sm leading-relaxed text-grey-2">
                    {s.intro}
                  </p>
                  <ul className="mt-4">
                    {s.tips.map((tip) => (
                      <li
                        key={tip.text}
                        className="grid grid-cols-[4.5rem_1fr] gap-4 border-t border-line-faint py-3.5"
                      >
                        <span className="meta-label pt-1">
                          {IMPACT[tip.impact]}
                        </span>
                        <span className="text-sm leading-relaxed text-grey-1">
                          {tip.text}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          </Section>

          {/* 04 — method ------------------------------------------------ */}
          <Section index="04" title="Methodology">
            <p className="max-w-xl text-sm leading-relaxed text-grey-1">
              {methodology.summary}
            </p>
            <div className="mt-8 grid gap-8 sm:grid-cols-2">
              <div>
                <p className="meta-label">Measured</p>
                <ul className="mt-3 space-y-2">
                  {methodology.measures.map((m) => (
                    <li key={m} className="text-xs leading-relaxed text-grey-1">
                      {m}
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <p className="meta-label">Not measured</p>
                <ul className="mt-3 space-y-2">
                  {methodology.doesNotMeasure.map((m) => (
                    <li key={m} className="text-xs leading-relaxed text-grey-2">
                      {m}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
            <p className="meta mt-6 max-w-xl leading-relaxed">
              {methodology.caveat}
            </p>
          </Section>
        </div>
      </div>
    </div>
  );
}
