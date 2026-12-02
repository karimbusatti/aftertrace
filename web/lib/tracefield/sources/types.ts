import type { Field } from "../field";
import type { GridMetrics } from "../grid";

export interface SourceContext {
  grid: GridMetrics;
  /** Seconds since the compositor started. */
  time: number;
  /** Seconds since the previous frame. */
  dt: number;
  /**
   * The caller guarantees a NEW decoded frame is available for this step.
   *
   * Sources that read pixels normally have to infer this for themselves,
   * because on screen the field runs at display rate and the footage does not:
   * re-deriving luminance from a frame already analysed is waste, and taking a
   * temporal difference against an identical frame reports "nothing moved".
   * The signal they use for that is `requestVideoFrameCallback`, which is
   * ASYNCHRONOUS — it fires when the browser gets round to it.
   *
   * An export drives the frames itself: it seeks, waits for the decoder, and
   * steps exactly once. Whether a callback happened to fire in between is pure
   * timing, and letting it decide meant a source could reuse the previous
   * frame's luminance in one run and not in the next. Two exports of the same
   * clip then differed on tens of thousands of pixels.
   *
   * So when the caller knows, it says so, and no source guesses.
   */
  fresh?: boolean;
}

/**
 * Anything that can write into the field.
 *
 * Sources never own the buffer and never allocate one. They receive the field
 * and write into it, so the compositor can run any number of them at a fixed
 * memory cost.
 */
export interface Source {
  readonly id: string;
  /** False to skip without removing — cheaper than rebuilding the list. */
  enabled?: boolean;
  write(field: Field, ctx: SourceContext): void;
  dispose?(): void;
}
