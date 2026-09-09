import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "../lab/reader";

/**
 * ECHO, composed rather than stacked.
 *
 * The lab study proved the idea — four genuinely different moments coexisting,
 * not one picture printed faintly four times — and then drew all four into the
 * same buffer at the same grain, where they averaged into a single busy image.
 * Coexisting is not composition.
 *
 * Here each age is a SEPARATE FIELD with its own grain, its own material and
 * its own grey, stacked in the browser. Age therefore occupies space
 * differently, which is the thing the brief asked for and the thing a single
 * field cannot do:
 *
 *   now         fine grain, photographic tone. The observation, in full.
 *   recent      medium grain, structure only. Tone is gone; the edges that
 *               describe the pose remain.
 *   old         coarse grain, mass. Quantised into blocks — literally fewer,
 *               bigger units of information, which is what forgetting is.
 *   forgotten   coarsest grain, fragments. Most of the mass has gone; what is
 *               left is present and unreadable.
 *
 * Coarse quantisation as a stand-in for information loss is not a metaphor
 * here: a 3x3 block genuinely carries a ninth of what nine cells carried. The
 * older layer knows less because it is stored in fewer numbers.
 *
 * WHAT IS STORED
 * Per decoded frame, one pose: tone gated by that frame's own motion. The gate
 * is what stops four identical photographs of a building stacking up — a facade
 * was not moving in any of them, so it contributes to none.
 */

export type EchoMaterial = "photographic" | "structure" | "mass" | "fragment";

export interface EchoLayerOptions {
  /** Age of this layer in decoded frames. 0 is the live observation. */
  age?: number;
  material?: EchoMaterial;
  /** Block size for `mass` and `fragment`, in cells. */
  block?: number;
  /** Share of blocks kept by `fragment`. */
  survival?: number;
  /** Motion below this contributes nothing to a pose. */
  gate?: number;
  /**
   * Largest share of the frame this layer may record, 0 disables.
   *
   * A fixed motion gate makes a layer's density depend on how busy the shot
   * is, and on a crowded crossing every layer admitted nearly everything —
   * four ages averaging into one texture, which is the failure this whole
   * composition exists to avoid. Capping the share keeps each age a figure.
   */
  keep?: number;
  gamma?: number;
  gain?: number;
  floor?: number;
}

export class EchoLayerSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private o: Required<EchoLayerOptions>;
  private ring: Float32Array[] = [];
  private head = -1;
  private filled = 0;
  private n = 0;
  private depth = 0;
  private mhist = new Int32Array(64);

  constructor(id: string, reader: FrameReader, opts: EchoLayerOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.o = {
      age: opts.age ?? 0,
      material: opts.material ?? "photographic",
      block: opts.block ?? 2,
      survival: opts.survival ?? 0.32,
      gate: opts.gate ?? 0.12,
      keep: opts.keep ?? 0,
      gamma: opts.gamma ?? 0.95,
      gain: opts.gain ?? 1.4,
      floor: opts.floor ?? 0.08,
    };
  }

  configure(opts: EchoLayerOptions): void {
    const wasAge = this.o.age;
    Object.assign(this.o, opts);
    if (this.o.age !== wasAge) { this.ring = []; this.n = 0; this.depth = 0; this.head = -1; this.filled = 0; }
  }

  private ensure(size: number): void {
    const depth = this.o.age + 2;
    if (this.n === size && this.depth === depth) return;
    this.ring = [];
    for (let i = 0; i < depth; i++) this.ring.push(new Float32Array(size));
    this.n = size;
    this.depth = depth;
    this.head = -1;
    this.filled = 0;
  }

  private record(): void {
    const rd = this.reader;
    const { gamma, gain, keep } = this.o;
    let gate = this.o.gate;
    if (keep > 0) {
      const h = this.mhist;
      h.fill(0);
      let n = 0;
      for (let i = 0; i < rd.motion.length; i++) {
        if (!rd.inside[i]) continue;
        h[Math.min(63, (rd.motion[i] * 63) | 0)]++;
        n++;
      }
      if (n > 32) {
        const target = n * (1 - keep);
        let acc = 0, bin = 0;
        for (; bin < 64; bin++) { acc += h[bin]; if (acc >= target) break; }
        const pct = bin / 63;
        if (pct > gate) gate = pct;
      }
    }
    this.head = (this.head + 1) % this.depth;
    const buf = this.ring[this.head];
    buf.fill(0);
    for (let i = 0; i < buf.length; i++) {
      if (!rd.inside[i]) continue;
      const m = rd.motion[i];
      if (m < gate) continue;
      const t = Math.pow(rd.lum[i], gamma) * gain;
      const g = Math.min(1, (m - gate) / 0.28);
      const v = t * g;
      buf[i] = v > 1 ? 1 : v;
    }
    if (this.filled < this.depth) this.filled++;
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    this.ensure(field.size);
    if (rd.advanced) this.record();
    if (this.head < 0) return;

    const { age, material, block, survival, floor } = this.o;
    if (age >= this.filled) return;
    const buf = this.ring[(this.head - age + this.depth * 2) % this.depth];
    const cols = field.cols;
    const rows = field.rows;

    if (material === "photographic") {
      for (let i = 0; i < buf.length; i++) {
        const v = buf[i];
        if (v < floor) continue;
        field.max(i % cols, (i / cols) | 0, v);
      }
      return;
    }

    if (material === "structure") {
      // The gradient of the past pose. Tone has gone; what is left is the
      // boundary information that still describes a shape.
      for (let r = 1; r < rows - 1; r++) {
        const off = r * cols;
        for (let c = 1; c < cols - 1; c++) {
          const i = off + c;
          if (buf[i] <= 0) continue;
          const gx = buf[i + 1] - buf[i - 1];
          const gy = buf[i + cols] - buf[i - cols];
          const m = Math.min(1, Math.sqrt(gx * gx + gy * gy) * 3.2);
          if (m < floor) continue;
          field.max(c, r, m);
        }
      }
      return;
    }

    // mass / fragment — quantise into blocks, then either keep all of them or
    // keep a stable hashed subset.
    const k = Math.max(1, block | 0);
    for (let br = 0; br < rows; br += k) {
      for (let bc = 0; bc < cols; bc += k) {
        let sum = 0, n = 0;
        for (let r = br; r < br + k && r < rows; r++) {
          const off = r * cols;
          for (let c = bc; c < bc + k && c < cols; c++) { sum += buf[off + c]; n++; }
        }
        if (!n) continue;
        const mean = sum / n;
        if (mean < floor) continue;

        if (material === "fragment") {
          // A stable hash, so a fragment stays where it is instead of
          // sparkling — a memory that flickers reads as noise, not as loss.
          const h = (((br * 73856093) ^ (bc * 19349663)) >>> 0) / 4294967296;
          if (h > survival) continue;
        }

        const v = Math.min(1, material === "mass" ? mean * 1.25 : 0.85);
        for (let r = br; r < br + k && r < rows; r++) {
          for (let c = bc; c < bc + k && c < cols; c++) field.max(c, r, v);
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
