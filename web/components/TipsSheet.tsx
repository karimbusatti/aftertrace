"use client";

import { useEffect, useRef } from "react";
import { tipsSections, miscCopy } from "@/lib/copy";

interface TipsSheetProps {
  isOpen: boolean;
  onClose: () => void;
}

const IMPACT_LABEL: Record<string, string> = {
  high: "High",
  medium: "Medium",
  low: "Low",
};

export function TipsSheet({ isOpen, onClose }: TipsSheetProps) {
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!isOpen) return;

    restoreFocusRef.current = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
        return;
      }
      // Keep focus inside the dialog while it is open.
      if (e.key !== "Tab" || !panelRef.current) return;
      const focusable = panelRef.current.querySelectorAll<HTMLElement>(
        'button, a[href], [tabindex]:not([tabindex="-1"])'
      );
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };

    document.addEventListener("keydown", onKeyDown);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = previousOverflow;
      restoreFocusRef.current?.focus?.();
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50">
      <div
        className="absolute inset-0 bg-ink/90"
        onClick={onClose}
        aria-hidden
      />

      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-label={miscCopy.tipsSheetTitle}
        className="absolute inset-y-0 right-0 flex w-full max-w-2xl flex-col
                   border-l border-line bg-ink"
      >
        <div className="flex items-baseline justify-between border-b border-line px-6 py-5 md:px-8">
          <h2 className="font-mono text-xs uppercase tracking-[0.28em]">
            {miscCopy.tipsSheetTitle}
          </h2>
          <button
            ref={closeRef}
            onClick={onClose}
            className="meta transition-colors duration-200 hover:text-white"
          >
            Close
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-10 md:px-8">
          <p className="max-w-lg text-sm leading-relaxed text-grey-1">
            General guidance on reducing what cameras and image pipelines can
            take from you. This is background reading, not a finding about your
            clip.
          </p>

          <div className="mt-12 space-y-14">
            {tipsSections.map((section) => (
              <section key={section.id}>
                <h3 className="text-2xl font-semibold tracking-tightest">
                  {section.title}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-grey-2">
                  {section.intro}
                </p>

                <ul className="mt-6">
                  {section.tips.map((tip) => (
                    <li
                      key={tip.text}
                      className="grid grid-cols-[4.5rem_1fr] gap-4 border-t border-line-soft py-4"
                    >
                      <span className="meta-label pt-1">
                        {IMPACT_LABEL[tip.impact]}
                      </span>
                      <span className="text-sm leading-relaxed text-grey-1">
                        {tip.text}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
