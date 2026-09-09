import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "./reader";

/**
 * ECHO — several real moments, held at once.
 *
 * Distinct from TRACE, and the distinction is the whole reason it exists.
 * TRACE keeps a machine REPRESENTATION that decays: one buffer, one quantity,
 * softening over time. ECHO keeps actual earlier observations — separate
 * frames, sampled at genuinely different moments, coexisting in one image.
 *
 * These are not opacity ghosts. An opacity ghost is the same picture printed
 * faintly, and it says nothing except "this was here". A real past frame is a
 * different pose: the arm is somewhere else, the head is turned differently,
 * the foot is down instead of up.
 *
 * WHAT IS STORED
 * --------------
 * Per decoded frame, one `pose` field: tone gated by that frame's own motion.
 * The gate is what stops a street from stacking four identical photographs of
 * a building on top of each other. A facade contributes nothing to any slice
 * because it was not moving in any of them; a person contributes to all four
 * because they were moving in all four, and they were somewhere different each
 * time.
 *
 * THREE STUDIES
 *   slices    N real frames at radically different scales — now, a third of a
 *             second, a second and a half, five seconds — composited by max.
 *             Age costs weight, nothing else. Every slice is a true photograph.
 *   degrade   the same slices, but age costs a KIND of information rather than
 *             an amount: the newest keeps photographic tone, the middle keeps
 *             only its structure, the oldest keeps only its mass. Forgetting
 *             is not dimming, it is losing categories of detail in order.
 *   comb      the slices are interleaved SPATIALLY rather than stacked, in
 *             horizontal bands of increasing age. One body is cut through time
 *             from top to bottom, so walking shears the figure apart.
 */

export type EchoVariant = "slices" | "degrade" | "comb";

export interface EchoOptions {
  variant?: EchoVariant;
  /**
   * Slice ages in decoded frames, newest first. Deliberately non-linear: a
   * geometric spread makes the difference between slices legible, where an
   * even spread makes four near-identical poses.
   */
  ages?: number[];
  /** Weight of each slice, aligned with `ages`. */
  weights?: number[];
  /** Motion below this contributes nothing to a pose. */
  gate?: number;
  gamma?: number;
  gain?: number;
  floor?: number;
  /** `comb`: number of horizontal bands. */
  bands?: number;
}

const DEFAULT_AGES = [0, 8, 34, 108];
const DEFAULT_WEIGHTS = [1, 0.62, 0.4, 0.26];

export class EchoSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private o: Required<EchoOptions>;

  /** Ring of past pose fields. */
  private ring: Float32Array[] = [];
  private head = -1;
  private filled = 0;
  private n = 0;
  private depth = 0;

  constructor(id: string, reader: FrameReader, opts: EchoOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.o = {
      variant: opts.variant ?? "slices",
      ages: opts.ages ?? DEFAULT_AGES,
      weights: opts.weights ?? DEFAULT_WEIGHTS,
      gate: opts.gate ?? 0.12,
      gamma: opts.gamma ?? 0.95,
      gain: opts.gain ?? 1.35,
      floor: opts.floor ?? 0.09,
      bands: opts.bands ?? 7,
    };
  }

  configure(opts: EchoOptions): void {
    Object.assign(this.o, opts);
  }

  private ensure(size: number): void {
    const depth = Math.max(...this.o.ages) + 2;
    if (this.n === size && this.depth === depth) return;
    this.ring = [];
    for (let i = 0; i < depth; i++) this.ring.push(new Float32Array(size));
    this.n = size;
    this.depth = depth;
    this.head = -1;
    this.filled = 0;
  }

  /** Record this decoded frame's pose. */
  private record(): void {
    const rd = this.reader;
    const { gate, gamma, gain } = this.o;
    this.head = (this.head + 1) % this.depth;
    const buf = this.ring[this.head];
    buf.fill(0);
    for (let i = 0; i < buf.length; i++) {
      if (!rd.inside[i]) continue;
      const m = rd.motion[i];
      if (m < gate) continue;
      const t = Math.pow(rd.lum[i], gamma) * gain;
      // The gate is soft above threshold, so a body slowing down thins out
      // rather than being cut off at a hard edge.
      const g = Math.min(1, (m - gate) / 0.28);
      const v = t * g;
      buf[i] = v > 1 ? 1 : v;
    }
    if (this.filled < this.depth) this.filled++;
  }

  private slice(age: number): Float32Array | null {
    if (this.head < 0 || age >= this.filled) return null;
    return this.ring[(this.head - age + this.depth * 2) % this.depth];
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    this.ensure(field.size);
    if (rd.advanced) this.record();
    if (this.head < 0) return;

    const { variant, ages, weights, floor, bands } = this.o;
    const cols = field.cols;
    const rows = field.rows;

    if (variant === "comb") {
      const bandH = Math.max(1, Math.ceil(rows / bands));
      for (let b = 0; b < bands; b++) {
        const age = ages[Math.min(ages.length - 1, Math.round((b / Math.max(1, bands - 1)) * (ages.length - 1)))];
        const buf = this.slice(age);
        if (!buf) continue;
        const r0 = b * bandH;
        const r1 = Math.min(rows, r0 + bandH);
        for (let r = r0; r < r1; r++) {
          const off = r * cols;
          for (let c = 0; c < cols; c++) {
            const v = buf[off + c];
            if (v < floor) continue;
            field.max(c, r, v);
          }
        }
      }
      return;
    }

    for (let s = 0; s < ages.length; s++) {
      const buf = this.slice(ages[s]);
      if (!buf) continue;
      const w = weights[Math.min(s, weights.length - 1)];

      if (variant === "slices" || s === 0) {
        for (let i = 0; i < buf.length; i++) {
          const v = buf[i] * w;
          if (v < floor) continue;
          field.max(i % cols, (i / cols) | 0, v);
        }
        continue;
      }

      // degrade — each older slice keeps a different CATEGORY of information.
      if (s === 1) {
        // structure only: the gradient of the past pose. Tone is gone, the
        // edges that describe the shape remain.
        for (let r = 1; r < rows - 1; r++) {
          const off = r * cols;
          for (let c = 1; c < cols - 1; c++) {
            const i = off + c;
            if (buf[i] <= 0) continue;
            const gx = buf[i + 1] - buf[i - 1];
            const gy = buf[i + cols] - buf[i - cols];
            const m = Math.min(1, Math.sqrt(gx * gx + gy * gy) * 2.4) * w * 1.25;
            if (m < floor) continue;
            field.max(c, r, m);
          }
        }
      } else {
        // mass only: presence, at one flat weight. The pose has stopped being
        // a picture and become an area the machine once occupied.
        const flat = w;
        const thresh = 0.22;
        for (let i = 0; i < buf.length; i++) {
          if (buf[i] < thresh) continue;
          // Hash dropout thins the mass so an old pose reads as a remembered
          // region rather than as a solid stencil sitting behind the subject.
          if (((i * 2246822519) >>> 0) / 4294967296 > 0.55) continue;
          field.max(i % cols, (i / cols) | 0, flat);
        }
      }
    }
  }

  dispose(): void {
    this.ring = [];
    this.n = 0;
    this.depth = 0;
    this.head = -1;
    this.filled = 0;
  }
}
