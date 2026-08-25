"use client";

import { useEffect, type RefObject } from "react";

/**
 * Only decode video that is actually on screen.
 *
 * The page can legitimately hold several looping clips at once — the effect
 * browser preview, the user's own clip in the instrument, and both halves of
 * the comparison. Measured five decoding simultaneously, which is wasteful on
 * a laptop and meaningfully bad for battery and thermals on a phone.
 *
 * An IntersectionObserver pauses anything scrolled away and resumes it when it
 * returns. Playback position is preserved, so nothing restarts.
 */
export function useVisiblePlayback(
  ref: RefObject<HTMLVideoElement>,
  enabled = true
) {
  useEffect(() => {
    const el = ref.current;
    if (!el || !enabled || typeof IntersectionObserver === "undefined") return;

    // Tracks whether *we* paused it, so we never fight a deliberate user pause.
    let pausedByUs = false;

    const io = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          if (pausedByUs) {
            pausedByUs = false;
            el.play().catch(() => {});
          }
        } else if (!el.paused) {
          pausedByUs = true;
          el.pause();
        }
      },
      { rootMargin: "100px", threshold: 0.01 }
    );

    io.observe(el);
    return () => io.disconnect();
  }, [ref, enabled]);
}
