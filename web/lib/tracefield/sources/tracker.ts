import type { Field } from "../field";
import type { Source, SourceContext } from "./types";

/**
 * A minimal tracker that runs on the field itself.
 *
 * It reads the evidence the media source just wrote, finds the centroid and
 * extent of the strongest region, and reports whether it currently has a lock.
 * That makes LOST and REACQUIRED *events*, produced by the subject actually
 * being occluded, rather than captions played back on a timer.
 *
 * It is deliberately crude — a centroid and a bounding extent, no identity, no
 * re-identification. It knows that something is there and roughly where. When
 * the test subject walks behind the column, evidence drops below threshold and
 * the lock genuinely breaks.
 *
 * What it draws is restrained on purpose: corner ticks at the extent and a
 * centroid mark. No filled rectangle, no crosshair, no red.
 */

export interface TrackerState {
  locked: boolean;
  /** Grid coordinates of the centroid, or -1 when unlocked. */
  col: number;
  row: number;
  /** Frames the current lock has survived. */
  heldFrames: number;
  /** Frames since the lock broke. */
  lostFrames: number;
  /** Increments each time a lock is established. */
  trackId: number;
  everLocked: boolean;
}

export interface TrackerOptions {
  /** Cell intensity that counts as evidence. */
  threshold?: number;
  /** Share of cells that must be above threshold to hold a lock. */
  minCoverage?: number;
  /** Frames below threshold before declaring loss. */
  patience?: number;
  /** Draw the extent ticks and centroid. */
  draw?: boolean;
}

export class TrackerSource implements Source {
  readonly id: string;
  enabled = true;

  readonly state: TrackerState = {
    locked: false, col: -1, row: -1,
    heldFrames: 0, lostFrames: 0, trackId: 0, everLocked: false,
  };

  private opts: Required<TrackerOptions>;
  private smCol = -1;
  private smRow = -1;

  constructor(id: string, opts: TrackerOptions = {}) {
    this.id = id;
    this.opts = {
      threshold: opts.threshold ?? 0.34,
      minCoverage: opts.minCoverage ?? 0.012,
      patience: opts.patience ?? 6,
      draw: opts.draw ?? true,
    };
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;

    const { cols, rows, current } = field;
    const { threshold } = this.opts;

    let sum = 0, sumC = 0, sumR = 0, count = 0;
    let minC = cols, maxC = -1, minR = rows, maxR = -1;

    // Read `current`, not `history` — the tracker must respond to what is
    // being observed now, otherwise memory would keep the lock alive after
    // the subject has gone, which is the opposite of the point.
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const v = current[off + c];
        if (v < threshold) continue;
        sum += v; sumC += c * v; sumR += r * v; count++;
        if (c < minC) minC = c;
        if (c > maxC) maxC = c;
        if (r < minR) minR = r;
        if (r > maxR) maxR = r;
      }
    }

    const coverage = count / field.size;
    const s = this.state;

    if (coverage >= this.opts.minCoverage && sum > 0) {
      const cx = sumC / sum;
      const cy = sumR / sum;

      // Ease the centroid so the mark trails the subject slightly instead of
      // jittering cell to cell.
      if (!s.locked || this.smCol < 0) { this.smCol = cx; this.smRow = cy; }
      else { this.smCol += (cx - this.smCol) * 0.25; this.smRow += (cy - this.smRow) * 0.25; }

      if (!s.locked) {
        s.locked = true;
        s.trackId++;
        s.everLocked = true;
        s.heldFrames = 0;
      }
      s.heldFrames++;
      s.lostFrames = 0;
      s.col = Math.round(this.smCol);
      s.row = Math.round(this.smRow);

      if (this.opts.draw && maxC > minC) {
        this.drawExtent(field, minC, minR, maxC, maxR);
      }
    } else {
      if (s.locked) {
        s.lostFrames++;
        if (s.lostFrames > this.opts.patience) {
          s.locked = false;
          s.heldFrames = 0;
          s.col = s.row = -1;
          this.smCol = this.smRow = -1;
        }
      } else if (s.everLocked) {
        s.lostFrames++;
      }
    }
  }

  /** Corner ticks only — enough to say "bounded", not a CCTV rectangle. */
  private drawExtent(field: Field, x0: number, y0: number, x1: number, y1: number): void {
    const w = 0.55;
    const corners: [number, number, string, string][] = [
      [x0, y0, "[", "]"],
      [x1, y0, "]", "["],
      [x0, y1, "[", "]"],
      [x1, y1, "]", "["],
    ];
    for (const [cx, cy, ch] of corners) {
      field.setOverride(cx, cy, ch);
      field.max(cx, cy, w);
    }
  }
}
