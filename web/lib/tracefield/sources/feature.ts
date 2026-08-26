import type { Field } from "../field";
import type { Source, SourceContext } from "./types";

/**
 * Real measured persistence, drawn as a field.
 *
 * Consumes `analysis.timeline` exactly as the backend emits it — the same
 * buckets the result panel already charts. Each bucket carries two measured
 * quantities:
 *
 *   hold  features held at that moment, as a fraction of capacity
 *   age   how long they had survived, against the reference window
 *
 * Time runs left to right across the grid, so the horizontal axis is the clip
 * and the vertical extent is how much was being held. Nothing here is
 * invented: if a bucket is empty the column is empty, and a gap in the data
 * shows as a gap in the field.
 *
 * This is the source that makes density mean something true. Everywhere else
 * density is derived from a picture; here it is derived from measurement.
 */

export interface TimelineBucket {
  t: number;
  hold: number;
  age: number;
}

export interface FeatureSourceOptions {
  /** Seconds of clip covered. Defaults to the last bucket's timestamp. */
  duration?: number;
  /** Playhead in seconds. Columns past it stay empty. */
  playhead?: number;
  /** Reveal progressively rather than drawing the whole timeline at once. */
  progressive?: boolean;
  /** Vertical share of the grid the field may occupy. Default 0.72. */
  extent?: number;
  /** Weight of `age` against `hold` in the drawn intensity. Default 0.45. */
  ageWeight?: number;
  /** Anchor the field to the bottom of its extent. Default true. */
  baseline?: boolean;
}

export class FeatureSource implements Source {
  readonly id: string;
  enabled = true;

  private buckets: TimelineBucket[];
  private opts: Required<FeatureSourceOptions>;

  constructor(id: string, buckets: TimelineBucket[], opts: FeatureSourceOptions = {}) {
    this.id = id;
    this.buckets = buckets;
    this.opts = {
      duration: opts.duration ?? (buckets.length ? buckets[buckets.length - 1].t : 1),
      playhead: opts.playhead ?? Infinity,
      progressive: opts.progressive ?? false,
      extent: opts.extent ?? 0.72,
      ageWeight: opts.ageWeight ?? 0.45,
      baseline: opts.baseline ?? true,
    };
  }

  setTimeline(buckets: TimelineBucket[]): void {
    this.buckets = buckets;
    this.opts.duration = buckets.length ? buckets[buckets.length - 1].t : 1;
  }

  setPlayhead(seconds: number): void {
    this.opts.playhead = seconds;
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled || this.buckets.length === 0) return;

    const { cols, rows } = field;
    const { duration, playhead, progressive, extent, ageWeight, baseline } = this.opts;
    const usableRows = Math.max(1, Math.round(rows * extent));
    const bottom = baseline ? rows - 1 : Math.round((rows + usableRows) / 2) - 1;

    for (let c = 0; c < cols; c++) {
      const tAt = (c / Math.max(1, cols - 1)) * duration;
      if (progressive && tAt > playhead) continue;

      // Nearest bucket. Interpolating would invent values between real
      // measurements, so we do not.
      let nearest = this.buckets[0];
      let best = Infinity;
      for (const b of this.buckets) {
        const d = Math.abs(b.t - tAt);
        if (d < best) { best = d; nearest = b; }
      }

      const hold = Math.max(0, Math.min(1, nearest.hold));
      const age = Math.max(0, Math.min(1, nearest.age));
      if (hold <= 0) continue;

      const columnHeight = Math.round(hold * usableRows);
      const strength = Math.min(1, hold * (1 - ageWeight) + age * ageWeight);

      for (let i = 0; i < columnHeight; i++) {
        const r = bottom - i;
        if (r < 0) break;
        // Taper toward the top so the column reads as evidence thinning out
        // rather than as a solid bar chart.
        const up = i / Math.max(1, columnHeight);
        field.max(c, r, strength * (1 - up * 0.55));
      }
    }
  }
}
