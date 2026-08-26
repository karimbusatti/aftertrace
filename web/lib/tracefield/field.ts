/**
 * The field: what the machine currently believes, plus what it remembers.
 *
 * Two parallel buffers, both preallocated and reused for the lifetime of the
 * field. Nothing in here allocates per frame.
 *
 *   current  what sources wrote this frame
 *   history  what has been held, decaying over time
 *
 * The history buffer is the point of the whole engine. Sampling each video
 * frame independently gives you a moving picture made of characters, which is
 * a filter. Keeping a decaying record of what was there gives you machine
 * memory — the subject moves on and part of their representation stays behind.
 *
 * A third buffer carries literal glyph overrides so labels can be written into
 * the same material as the imagery, rather than floating above it in the DOM.
 */

export const NO_OVERRIDE = -1;

export class Field {
  readonly cols: number;
  readonly rows: number;
  readonly size: number;

  /** Evidence written this frame, 0..1. */
  readonly current: Float32Array;
  /** Decaying record of evidence, 0..1. */
  readonly history: Float32Array;
  /** Char codes that bypass the ramp; NO_OVERRIDE elsewhere. */
  readonly override: Int16Array;

  constructor(cols: number, rows: number) {
    this.cols = cols;
    this.rows = rows;
    this.size = cols * rows;
    this.current = new Float32Array(this.size);
    this.history = new Float32Array(this.size);
    this.override = new Int16Array(this.size).fill(NO_OVERRIDE);
  }

  /** Clear the per-frame buffers. History deliberately survives. */
  beginFrame(): void {
    this.current.fill(0);
    this.override.fill(NO_OVERRIDE);
  }

  clearHistory(): void {
    this.history.fill(0);
  }

  index(col: number, row: number): number {
    return row * this.cols + col;
  }

  add(col: number, row: number, value: number): void {
    if (col < 0 || row < 0 || col >= this.cols || row >= this.rows) return;
    const i = row * this.cols + col;
    const v = this.current[i] + value;
    this.current[i] = v > 1 ? 1 : v;
  }

  /** Write only if brighter — used where sources should not sum into mush. */
  max(col: number, row: number, value: number): void {
    if (col < 0 || row < 0 || col >= this.cols || row >= this.rows) return;
    const i = row * this.cols + col;
    if (value > this.current[i]) this.current[i] = value > 1 ? 1 : value;
  }

  setOverride(col: number, row: number, char: string): void {
    if (col < 0 || row < 0 || col >= this.cols || row >= this.rows) return;
    this.override[row * this.cols + col] = char.charCodeAt(0);
  }

  /**
   * Fold this frame into memory.
   *
   * `history = max(current, history * decay)` — evidence never dims while it
   * is still being observed, and fades on its own schedule once it is not.
   * Tried a lerp toward current instead; it produced an even smear that read
   * as motion blur rather than as a record, because it pulled bright history
   * DOWN as soon as the subject left. Taking the max keeps the strongest thing
   * ever seen at that cell and lets only time remove it.
   */
  commit(decayPerFrame: number): void {
    const { current, history, size } = this;
    for (let i = 0; i < size; i++) {
      const faded = history[i] * decayPerFrame;
      const cur = current[i];
      history[i] = cur > faded ? cur : faded;
    }
  }
}

/**
 * Convert a half-life in milliseconds into a per-frame multiplier.
 *
 * Expressing decay as a half-life keeps it frame-rate independent: the same
 * setting looks the same at 60fps and at 30fps, which a raw per-frame constant
 * would not.
 */
export function decayForHalfLife(halfLifeMs: number, frameMs: number): number {
  if (halfLifeMs <= 0) return 0;
  return Math.pow(0.5, frameMs / halfLifeMs);
}
