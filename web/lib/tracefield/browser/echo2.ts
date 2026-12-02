import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "../lab/reader";

/**
 * ECHO, recomposed.
 *
 * The study's verdict was that ECHO's four layers were individually correct and
 * compositionally unresolved, and that the fix was not a parameter. It was
 * right. The first version drew four ages into identical registration at four
 * grains and let them average; the ages were different materials in the same
 * place, which is four exposures, not four memories.
 *
 * What was missing is that MOVEMENT SHOULD AUTHOR THE PLACEMENT. These three
 * compositions each give the ages a different spatial relationship, and each
 * one is derived from something the machine actually measured.
 *
 *   TERRITORY  ages are exclusive. A cell belongs to the youngest observation
 *              that has anything to say there, and older ages are drawn only
 *              on ground the present has vacated. The frame becomes a partition
 *              by time, so a walking body leaves a wake of progressively cruder
 *              material behind it along the path it actually took — and the
 *              ordering is readable without a single label, because the
 *              material degrades in one direction.
 *
 *   DRIFT      older ages are anchored in the WORLD, not in the frame. The
 *              per-frame global shift is measured and accumulated, and an old
 *              observation is drawn at the place it occupied in the scene
 *              rather than the place it occupied in the picture. When the
 *              camera pans, memory stays behind and slides out of shot.
 *
 *   SURVIVAL   an age survives only where it was corroborated. Each step back
 *              in time erodes what is left, so old observations lose their
 *              extremities before their mass and the oldest is a handful of
 *              fragments in a mostly black frame. Radically asymmetric ages,
 *              on purpose: nothing here is evenly spaced.
 *
 * All three read from the same store: one pose per decoded frame, tone gated by
 * that frame's own motion, which is what stops a facade contributing to any age.
 */

export type EchoComposition = "territory" | "drift" | "survival";
export type EchoMaterial2 = "photographic" | "structure" | "mass" | "fragment";

export interface EchoCompositionOptions {
  composition?: EchoComposition;
  /** This layer's age, in decoded frames. */
  age?: number;
  /** Ages younger than this one. `territory` yields to all of them. */
  younger?: number[];
  material?: EchoMaterial2;
  /** Block size for `mass` and `fragment`, in cells. */
  block?: number;
  /** `survival`: erosion passes applied to this age. */
  erode?: number;
  /** `fragment`: share of blocks kept. */
  survival?: number;
  gate?: number;
  /** Largest share of the frame this layer may record. 0 disables. */
  keep?: number;
  /** Empty the store when the shot changes. */
  cutReset?: boolean;
  gamma?: number;
  gain?: number;
  floor?: number;
}

/** Search radius for the global-shift estimate, in cells. */
const SHIFT_R = 3;

/**
 * Mean absolute inter-frame luminance difference that means the shot changed.
 *
 * Measured on the production clip: ordinary hand-held motion sits well under
 * 0.06, the four hard cuts spike past 0.15.
 */
export const CUT_THRESHOLD = 0.12;

export class EchoCompositionSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private o: Required<EchoCompositionOptions>;

  private ring: Float32Array[] = [];
  /** Cumulative global shift at each ring slot, in cells. */
  private shiftX: Float32Array = new Float32Array(0);
  private shiftY: Float32Array = new Float32Array(0);
  private head = -1;
  private filled = 0;
  private n = 0;
  private depth = 0;

  private scratch = new Float32Array(0);
  private mhist = new Int32Array(64);
  private curX = 0;
  private curY = 0;
  /** Cuts seen since construction. Read by the bench. */
  cuts = 0;

  constructor(id: string, reader: FrameReader, opts: EchoCompositionOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.o = {
      composition: opts.composition ?? "territory",
      age: opts.age ?? 0,
      younger: opts.younger ?? [],
      material: opts.material ?? "photographic",
      block: opts.block ?? 2,
      erode: opts.erode ?? 0,
      survival: opts.survival ?? 0.3,
      gate: opts.gate ?? 0.14,
      keep: opts.keep ?? 0,
      cutReset: opts.cutReset ?? true,
      gamma: opts.gamma ?? 0.95,
      gain: opts.gain ?? 1.35,
      floor: opts.floor ?? 0.1,
    };
  }

  configure(opts: EchoCompositionOptions): void {
    const wasAge = this.o.age;
    Object.assign(this.o, opts);
    if (this.o.age !== wasAge) this.reset();
  }

  private reset(): void {
    this.ring = [];
    this.n = 0;
    this.depth = 0;
    this.head = -1;
    this.filled = 0;
  }

  private ensure(size: number): void {
    const need = Math.max(this.o.age, ...this.o.younger, 0) + 2;
    if (this.n === size && this.depth === need) return;
    this.ring = [];
    for (let i = 0; i < need; i++) this.ring.push(new Float32Array(size));
    this.shiftX = new Float32Array(need);
    this.shiftY = new Float32Array(need);
    this.scratch = new Float32Array(size);
    this.n = size;
    this.depth = need;
    this.head = -1;
    this.filled = 0;
    this.curX = 0;
    this.curY = 0;
  }

  /**
   * Integer global shift between the previous decoded frame and this one.
   *
   * Sum of absolute differences over a subsampled grid, minimised over a small
   * search window. Crude, cheap and sufficient: the purpose is to know roughly
   * how far the picture moved so that memory can be held in world coordinates,
   * and a cell of error there is invisible.
   */
  private estimateShift(): void {
    const rd = this.reader;
    const { lum, prev, cols } = rd;
    const x0 = rd.x0 + SHIFT_R, x1 = rd.x1 - SHIFT_R;
    const y0 = rd.y0 + SHIFT_R, y1 = rd.y1 - SHIFT_R;
    if (x1 - x0 < 8 || y1 - y0 < 8) return;

    let bestS = Infinity, bx = 0, by = 0;
    for (let dy = -SHIFT_R; dy <= SHIFT_R; dy++) {
      for (let dx = -SHIFT_R; dx <= SHIFT_R; dx++) {
        let sum = 0, n = 0;
        for (let r = y0; r < y1; r += 2) {
          const off = r * cols;
          const offp = (r + dy) * cols + dx;
          for (let c = x0; c < x1; c += 2) {
            sum += Math.abs(lum[off + c] - prev[offp + c]);
            n++;
          }
        }
        const s = sum / Math.max(1, n);
        if (s < bestS) { bestS = s; bx = dx; by = dy; }
      }
    }
    this.curX += bx;
    this.curY += by;
  }

  /**
   * A cut is not a memory boundary the machine can ignore.
   *
   * ECHO's premise is four observations of one event. When the footage cuts,
   * the older ages are holding a DIFFERENT SHOT, and compositing them is not
   * four memories of anything — it is two unrelated pictures on top of each
   * other, which is exactly what the study saw and called debris. Mean absolute
   * inter-frame difference over the drawn image is a sufficient detector: a cut
   * moves it an order of magnitude beyond anything camera motion produces.
   *
   * On a cut the store is emptied, because the machine genuinely has no history
   * of what it is now looking at.
   */
  private isCut(): boolean {
    const rd = this.reader;
    let sum = 0, n = 0;
    for (let i = 0; i < rd.lum.length; i++) {
      if (!rd.inside[i]) continue;
      sum += Math.abs(rd.lum[i] - rd.prev[i]);
      n++;
    }
    return n > 32 && sum / n > CUT_THRESHOLD;
  }

  private record(): void {
    const rd = this.reader;
    if (this.o.cutReset && this.filled > 1 && this.isCut()) {
      for (const b of this.ring) b.fill(0);
      this.filled = 1;
      this.head = 0;
      this.curX = 0;
      this.curY = 0;
      this.cuts++;
    }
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

    if (this.o.composition === "drift") this.estimateShift();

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
    this.shiftX[this.head] = this.curX;
    this.shiftY[this.head] = this.curY;
    if (this.filled < this.depth) this.filled++;
  }

  private slot(age: number): number {
    return (this.head - age + this.depth * 2) % this.depth;
  }

  /** Erode `passes` times into scratch, so an old age loses its edges first. */
  private erodeInto(src: Float32Array, cols: number, rows: number, passes: number): Float32Array {
    if (passes <= 0) return src;
    const a = this.scratch;
    a.set(src);
    for (let p = 0; p < passes; p++) {
      for (let r = 0; r < rows; r++) {
        const off = r * cols;
        for (let c = 0; c < cols; c++) {
          const i = off + c;
          if (a[i] <= 0) continue;
          const l = c > 0 ? a[i - 1] : 0;
          const rt = c < cols - 1 ? a[i + 1] : 0;
          const u = r > 0 ? a[i - cols] : 0;
          const d = r < rows - 1 ? a[i + cols] : 0;
          // A cell with fewer than three occupied neighbours was never
          // corroborated by anything around it, and is the first thing a
          // failing memory loses.
          let n = 0;
          if (l > 0) n++; if (rt > 0) n++; if (u > 0) n++; if (d > 0) n++;
          if (n < 3) a[i] = 0;
        }
      }
    }
    return a;
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    this.ensure(field.size);
    if (rd.advanced) this.record();
    if (this.head < 0) return;

    const { composition, age, younger, material, block, survival, floor, erode } = this.o;
    if (age >= this.filled) return;

    const cols = field.cols;
    const rows = field.rows;
    let buf = this.ring[this.slot(age)];

    if (composition === "survival" && erode > 0) {
      buf = this.erodeInto(buf, cols, rows, erode);
    }

    // TERRITORY — yield every cell that a younger observation can speak for.
    let claimed: Float32Array | null = null;
    if (composition === "territory" && younger.length) {
      const c0 = this.scratch;
      c0.fill(0);
      for (const y of younger) {
        if (y >= this.filled) continue;
        const yb = this.ring[this.slot(y)];
        for (let i = 0; i < c0.length; i++) if (yb[i] > floor) c0[i] = 1;
      }
      claimed = c0;
    }

    // DRIFT — where this observation sits in the world rather than the frame.
    let ox = 0, oy = 0;
    if (composition === "drift") {
      ox = Math.round(this.shiftX[this.slot(age)] - this.curX);
      oy = Math.round(this.shiftY[this.slot(age)] - this.curY);
    }

    const put = (c: number, r: number, v: number) => {
      const dc = c + ox, dr = r + oy;
      if (dc < 0 || dr < 0 || dc >= cols || dr >= rows) return;   // cropped out of frame
      if (claimed && claimed[r * cols + c]) return;
      field.max(dc, dr, v);
    };

    if (material === "photographic") {
      for (let i = 0; i < buf.length; i++) {
        const v = buf[i];
        if (v < floor) continue;
        put(i % cols, (i / cols) | 0, v);
      }
      return;
    }

    if (material === "structure") {
      for (let r = 1; r < rows - 1; r++) {
        const off = r * cols;
        for (let c = 1; c < cols - 1; c++) {
          const i = off + c;
          if (buf[i] <= 0) continue;
          const gx = buf[i + 1] - buf[i - 1];
          const gy = buf[i + cols] - buf[i - cols];
          const m = Math.min(1, Math.sqrt(gx * gx + gy * gy) * 3.2);
          if (m < floor) continue;
          put(c, r, m);
        }
      }
      return;
    }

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
          const h = (((br * 73856093) ^ (bc * 19349663)) >>> 0) / 4294967296;
          if (h > survival) continue;
        }
        const v = Math.min(1, material === "mass" ? mean * 1.3 : 0.9);
        for (let r = br; r < br + k && r < rows; r++) {
          for (let c = bc; c < bc + k && c < cols; c++) put(c, r, v);
        }
      }
    }
  }

  dispose(): void {
    this.reset();
    this.scratch = new Float32Array(0);
    this.shiftX = this.shiftY = new Float32Array(0);
  }
}
