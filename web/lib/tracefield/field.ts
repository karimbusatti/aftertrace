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

  /**
   * APPEARANCE — what the subject looks like at this cell, 0..1.
   *
   * Kept separate from `current` on purpose. Forcing one scalar to carry both
   * "how the person looks" and "how long the machine held this" produced a
   * contour drawing: isolating the subject meant raising a threshold, and
   * raising the threshold deleted the interior tone that makes a face a face.
   *
   * Appearance is photographic. Evidence is temporal. They are different
   * quantities and the renderer combines them at the end.
   */
  readonly appearance: Float32Array;
  /** How much this cell belongs to the subject rather than the ground, 0..1. */
  readonly mask: Float32Array;

  /** Scratch for diffusion. Allocated once; never resized inside a frame. */
  private readonly scratch: Float32Array;

  constructor(cols: number, rows: number) {
    this.cols = cols;
    this.rows = rows;
    this.size = cols * rows;
    this.current = new Float32Array(this.size);
    this.history = new Float32Array(this.size);
    this.override = new Int16Array(this.size).fill(NO_OVERRIDE);
    this.appearance = new Float32Array(this.size);
    this.mask = new Float32Array(this.size);
    this.scratch = new Float32Array(this.size);
  }

  /** Clear the per-frame buffers. History deliberately survives. */
  beginFrame(): void {
    this.current.fill(0);
    this.appearance.fill(0);
    this.mask.fill(0);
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
  commit(decayPerFrame: number, diffusion = 0, floor = 0): void {
    const { current, history, size } = this;
    for (let i = 0; i < size; i++) {
      const faded = history[i] * decayPerFrame;
      const cur = current[i];
      history[i] = cur > faded ? cur : faded;
    }
    if (diffusion > 0) this.diffuse(diffusion);
    if (floor > 0) this.erode(floor);
  }

  /**
   * Let a trace lose its rectangle.
   *
   * A block that has been looking at video has SOME history in every cell it
   * covers, so a fading memory fades as a rectangle — and a rectangle exposes
   * the media container, which is the one thing a piece of evidence must never
   * look like.
   *
   * Cutting everything below a persistence floor leaves only what the machine
   * held strongly, which is the subject rather than the frame around it. The
   * neighbour test then removes isolated survivors, so the boundary that
   * remains is ragged and follows the subject: there is no top, bottom, left or
   * right to it. This is derived entirely from the temporal buffer — nothing
   * here is drawn, masked or shaped by hand.
   */
  private erode(floor: number): void {
    const { history, scratch, cols, rows } = this;
    scratch.set(history);
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const i = off + c;
        const h = scratch[i];
        if (h <= 0) continue;
        if (h < floor) { history[i] = 0; continue; }
        // Survivors need company: a lone strong cell is noise, not structure.
        let n = 0;
        if (c > 0 && scratch[i - 1] >= floor) n++;
        if (c < cols - 1 && scratch[i + 1] >= floor) n++;
        if (r > 0 && scratch[i - cols] >= floor) n++;
        if (r < rows - 1 && scratch[i + cols] >= floor) n++;
        if (n < 2) history[i] = 0;
      }
    }
  }

  /**
   * Let memory lose its detail before it loses its mass.
   *
   * Fading history by a scalar dims a face uniformly, which reads as the
   * screen being turned down rather than as forgetting. Real degradation loses
   * the fine distinctions first: an eyelid stops being separable from a cheek
   * long before the head stops being a head.
   *
   * Blending each remembered cell toward its four-neighbour mean does exactly
   * that — high spatial frequencies decay fastest under repeated diffusion,
   * low ones persist. The weight is scaled by `1 - current`, so anything the
   * machine is looking at RIGHT NOW stays sharp and only unobserved memory
   * softens. That distinction is the whole point: observation is crisp,
   * recollection is not.
   */
  private diffuse(amount: number): void {
    const { history, current, scratch, cols, rows } = this;
    scratch.set(history);
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const i = off + c;
        const h = scratch[i];
        if (h <= 0.0005) continue;
        const l = c > 0 ? scratch[i - 1] : h;
        const rt = c < cols - 1 ? scratch[i + 1] : h;
        const u = r > 0 ? scratch[i - cols] : h;
        const d = r < rows - 1 ? scratch[i + cols] : h;
        const mean = (l + rt + u + d) * 0.25;
        const w = amount * (1 - current[i]);
        history[i] = h + (mean - h) * (w > 0 ? w : 0);
      }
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
