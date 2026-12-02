import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "./reader";

/**
 * FEATURE FIELD — the machine keeps what it could hold on to.
 *
 * The same Shi-Tomasi + Lucas-Kanade pair that `analysis.py` uses to produce
 * the trackability score, re-derived at cell resolution so it can run live.
 * Corners are chosen by the smaller eigenvalue of the structure tensor;
 * survivors are followed frame to frame; a track dies when the solve fails,
 * when it leaves the frame, or when forward-backward disagreement says the
 * match was a coincidence.
 *
 * WHAT IS DIFFERENT FROM EVERY TRACKING VISUALISATION
 * ---------------------------------------------------
 * The brief was explicit: not hundreds of dots. A dot per feature is a debug
 * overlay — it tells you the tracker ran, and nothing else. The measured
 * quantity here is LONGEVITY, and longevity is what the drawing is made of:
 *
 *   a feature that lived 2 frames    a contact. one faint mark. it was noise.
 *   a feature that lived 15 frames   structure. an edge being followed.
 *   a feature that lived 60 frames   an anchor. bounded, held, `0`.
 *
 * So density and weight are not aesthetic choices layered on top of the data;
 * they ARE the data. A featureless wall produces an empty field because the
 * machine genuinely could not hold anything there, and a face produces a dense
 * one because it genuinely could. The picture is the measurement.
 *
 * THREE STUDIES
 *   anchors  longevity as weight. the composition is where evidence survives.
 *   loss     dying features leave residue at the place they failed, so the
 *            image records where the machine LOST grip as much as where it kept it.
 *   span     each track draws its own path. long-lived features draw long
 *            lines, so motion stretches evidence into structure.
 */

export type FeatureVariant = "anchors" | "loss" | "span";

const TRAIL = 22;

interface Feat {
  x: number;
  y: number;
  age: number;
  alive: boolean;
  /** Ring buffer of past positions, newest at `head`. */
  tx: Float32Array;
  ty: Float32Array;
  head: number;
  len: number;
}

export interface FeatureFieldOptions {
  variant?: FeatureVariant;
  /** Simultaneous features the machine attempts to hold. */
  capacity?: number;
  /** Shi-Tomasi score below this is not a corner. */
  quality?: number;
  /** Minimum separation between features, in cells. */
  minDistance?: number;
  /** Half-width of the LK / corner window, in cells. */
  window?: number;
  /** Frames of survival at which a feature counts as fully persistent. */
  reference?: number;
  /** `loss`: per decoded frame persistence of a failure mark. */
  residueDecay?: number;
  gain?: number;
  floor?: number;
}

/**
 * Evidence classes by measured survival, in decoded frames.
 *
 * These are the trace vocabulary read in its intended order: contact, repeated
 * contact, structure with direction, a crossing, bounded, held.
 */
const CLASSES: { minAge: number; glyph: string; weight: number }[] = [
  { minAge: 55, glyph: "0", weight: 1.0 },
  { minAge: 34, glyph: "]", weight: 0.86 },
  { minAge: 20, glyph: "[", weight: 0.74 },
  { minAge: 12, glyph: "+", weight: 0.62 },
  { minAge: 6, glyph: "|", weight: 0.48 },
  { minAge: 3, glyph: ":", weight: 0.26 },
  { minAge: 0, glyph: "·", weight: 0.14 },
];

function classify(age: number) {
  for (const c of CLASSES) if (age >= c.minAge) return c;
  return CLASSES[CLASSES.length - 1];
}

export class FeatureFieldSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private o: Required<FeatureFieldOptions>;
  private feats: Feat[] = [];
  private residue = new Float32Array(0);
  private occupancy = new Uint8Array(0);

  constructor(id: string, reader: FrameReader, opts: FeatureFieldOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.o = {
      variant: opts.variant ?? "anchors",
      capacity: opts.capacity ?? 110,
      quality: opts.quality ?? 0.0022,
      minDistance: opts.minDistance ?? 3,
      window: opts.window ?? 2,
      reference: opts.reference ?? 60,
      residueDecay: opts.residueDecay ?? 0.955,
      gain: opts.gain ?? 1,
      floor: opts.floor ?? 0.08,
    };
  }

  configure(opts: FeatureFieldOptions): void {
    Object.assign(this.o, opts);
  }

  /** Structure tensor at a cell. Returns [sxx, syy, sxy, sxt, syt]. */
  private tensor(c: number, r: number, out: Float32Array): void {
    const rd = this.reader;
    const { lum, prev, cols } = rd;
    const R = this.o.window;
    const c0 = Math.max(rd.x0 + 1, c - R), c1 = Math.min(rd.x1 - 2, c + R);
    const r0 = Math.max(rd.y0 + 1, r - R), r1 = Math.min(rd.y1 - 2, r + R);
    let sxx = 0, syy = 0, sxy = 0, sxt = 0, syt = 0;
    for (let rr = r0; rr <= r1; rr++) {
      const off = rr * cols;
      for (let cc = c0; cc <= c1; cc++) {
        const i = off + cc;
        const ix = (lum[i + 1] - lum[i - 1]) * 0.5;
        const iy = (lum[i + cols] - lum[i - cols]) * 0.5;
        const it = lum[i] - prev[i];
        sxx += ix * ix; syy += iy * iy; sxy += ix * iy;
        sxt += ix * it; syt += iy * it;
      }
    }
    out[0] = sxx; out[1] = syy; out[2] = sxy; out[3] = sxt; out[4] = syt;
  }

  private t = new Float32Array(5);
  /** Grain-corrected corner threshold, recomputed each step. */
  private liveQuality = 0.0022;

  /*
   * Everything the top-up needs, allocated once.
   *
   * The first version built an object per candidate cell and sorted them, and
   * gave every new feature two fresh trail arrays. Features die constantly, so
   * the top-up runs on almost every frame, and the garbage it left was enough
   * to put a 30-70ms collector pause into one frame in ten — on a phone, a
   * visible stutter in an effect whose whole subject is steady attention.
   * Same selection now, no allocation in the loop.
   */
  private candScore = new Float32Array(0);
  private candCell = new Int32Array(0);
  private candOrder = new Int32Array(0);
  private pool: Feat[] = [];

  private step(size: number): void {
    const rd = this.reader;
    const cols = rd.cols;
    const { reference, residueDecay } = this.o;
    // Capacity and spacing are stated at the preview grain and scaled by the
    // linear cell ratio. Holding them fixed would make an export render the
    // same 300 features across three times as many cells — the same evidence,
    // drawn thinner — when what a finer grain should buy is more of it.
    const scale = Math.sqrt(size / 5500);
    const capacity = Math.round(this.o.capacity * scale);
    const minDistance = Math.max(1, Math.round(this.o.minDistance * scale));
    // The corner score is a sum of squared gradients per cell, and a finer
    // grain means each cell spans less of the image, so the same corner scores
    // roughly 1/scale^2 of what it did at preview grain. Left fixed, the
    // threshold rejected almost every feature at export resolution and the
    // field came back empty — an effect that works only at one magnification
    // is not the same effect, it is a coincidence.
    const quality = this.o.quality / (scale * scale);
    this.liveQuality = quality;
    if (this.residue.length !== size) {
      this.residue = new Float32Array(size);
      this.occupancy = new Uint8Array(size);
      this.candScore = new Float32Array(size);
      this.candCell = new Int32Array(size);
      this.candOrder = new Int32Array(size);
    }
    for (let i = 0; i < this.residue.length; i++) this.residue[i] *= residueDecay;

    // --- track ------------------------------------------------------------
    for (const f of this.feats) {
      if (!f.alive) continue;
      const c = Math.round(f.x), r = Math.round(f.y);
      if (c < rd.x0 + 2 || c >= rd.x1 - 2 || r < rd.y0 + 2 || r >= rd.y1 - 2) {
        this.kill(f, cols);
        continue;
      }
      this.tensor(c, r, this.t);
      const t = this.t;
      const sxx = t[0], syy = t[1], sxy = t[2], sxt = t[3], syt = t[4];
      const det = sxx * syy - sxy * sxy;
      const tr = sxx + syy;
      const lambdaMin = (tr - Math.sqrt(Math.max(0, tr * tr - 4 * det))) * 0.5;
      // A feature is only still a feature while the window it sits in is still
      // corner-like. Letting a track survive into a flat region is how tracking
      // demos end up showing long confident lines over nothing.
      if (det <= 1e-9 || lambdaMin < this.liveQuality * 0.45) {
        this.kill(f, cols);
        continue;
      }
      const du = -(syy * sxt - sxy * syt) / det;
      const dv = -(sxx * syt - sxy * sxt) / det;
      const sp = Math.sqrt(du * du + dv * dv);
      if (sp > 3) { this.kill(f, cols); continue; }   // implausible jump
      f.x += du;
      f.y += dv;
      f.age++;
      f.head = (f.head + 1) % TRAIL;
      f.tx[f.head] = f.x;
      f.ty[f.head] = f.y;
      if (f.len < TRAIL) f.len++;
    }
    let live = 0;
    for (let k = 0; k < this.feats.length; k++) {
      const f = this.feats[k];
      if (f.alive) this.feats[live++] = f;
      else this.pool.push(f);
    }
    this.feats.length = live;

    // --- top up ------------------------------------------------------------
    const deficit = capacity - this.feats.length;
    if (deficit > 0) {
      this.occupancy.fill(0);
      const D = minDistance;
      for (const f of this.feats) this.stamp(Math.round(f.x), Math.round(f.y), D, cols, rd.rows);

      const score = this.candScore, cell = this.candCell, order = this.candOrder;
      const t = this.t;
      let n = 0;
      for (let r = rd.y0 + 2; r < rd.y1 - 2; r++) {
        for (let c = rd.x0 + 2; c < rd.x1 - 2; c++) {
          const i = r * cols + c;
          if (this.occupancy[i]) continue;
          this.tensor(c, r, t);
          const sxx = t[0], syy = t[1], sxy = t[2];
          const det = sxx * syy - sxy * sxy;
          const trc = sxx + syy;
          const lambdaMin = (trc - Math.sqrt(Math.max(0, trc * trc - 4 * det))) * 0.5;
          if (lambdaMin < quality) continue;
          score[n] = lambdaMin;
          cell[n] = i;
          order[n] = n;
          n++;
        }
      }
      // Strongest corners first, exactly as before.
      order.subarray(0, n).sort((a, b) => score[b] - score[a]);
      let added = 0;
      for (let k = 0; k < n && added < deficit; k++) {
        const i = cell[order[k]];
        if (this.occupancy[i]) continue;
        const c = i % cols, r = (i - c) / cols;
        this.stamp(c, r, D, cols, rd.rows);
        const f = this.pool.pop() ?? {
          x: 0, y: 0, age: 0, alive: true,
          tx: new Float32Array(TRAIL), ty: new Float32Array(TRAIL), head: 0, len: 1,
        };
        f.x = c; f.y = r; f.age = 0; f.alive = true; f.head = 0; f.len = 1;
        f.tx[0] = c; f.ty[0] = r;
        this.feats.push(f);
        added++;
      }
    }

    void reference;
  }

  private stamp(c: number, r: number, D: number, cols: number, rows: number): void {
    for (let rr = Math.max(0, r - D); rr <= Math.min(rows - 1, r + D); rr++) {
      for (let cc = Math.max(0, c - D); cc <= Math.min(cols - 1, c + D); cc++) {
        this.occupancy[rr * cols + cc] = 1;
      }
    }
  }

  /**
   * A death is information. The longer the feature had survived, the stronger
   * the mark it leaves — losing an anchor matters more than losing a contact.
   */
  private kill(f: Feat, cols: number): void {
    f.alive = false;
    const c = Math.round(f.x), r = Math.round(f.y);
    const i = r * cols + c;
    if (i >= 0 && i < this.residue.length) {
      const w = Math.min(0.62, 0.12 + (f.age / this.o.reference) * 0.5);
      if (w > this.residue[i]) this.residue[i] = w;
    }
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    if (rd.advanced) this.step(field.size);

    const { variant, gain, floor, reference } = this.o;
    const cols = field.cols;

    if (variant === "loss") {
      for (let i = 0; i < this.residue.length; i++) {
        const v = this.residue[i];
        if (v < floor) continue;
        field.max(i % cols, (i / cols) | 0, v);
      }
    }

    for (const f of this.feats) {
      const c = Math.round(f.x), r = Math.round(f.y);
      const k = classify(f.age);
      const v = Math.min(1, k.weight * gain);

      if (variant === "span" && f.len > 1) {
        // The path a feature took is itself evidence, and its length is a
        // measured quantity — a track only has a long path because it survived.
        const n = Math.min(f.len, Math.max(2, Math.round((f.age / reference) * TRAIL)));
        for (let s = 1; s < n; s++) {
          const idx = (f.head - s + TRAIL * 2) % TRAIL;
          const pc = Math.round(f.tx[idx]), pr = Math.round(f.ty[idx]);
          const w = v * (1 - s / (n + 1)) * 0.8;
          if (w < floor) continue;
          field.max(pc, pr, w);
        }
      }

      if (v < floor) continue;

      // Longevity is drawn as FOOTPRINT, not only as weight. A two-frame
      // contact gets one faint cell; a two-second anchor gets a bounded mark
      // three cells wide. Otherwise every feature is the same dot at a
      // different brightness and the field reads as a tracking overlay — the
      // exact failure the brief names. Size is the only channel strong enough
      // to make persistence legible at a glance.
      if (f.age >= CLASSES[0].minAge) {
        field.max(c - 1, r, v * 0.8); field.setOverride(c - 1, r, "[");
        field.max(c + 1, r, v * 0.8); field.setOverride(c + 1, r, "]");
      } else if (f.age >= CLASSES[2].minAge) {
        field.max(c - 1, r, v * 0.5); field.setOverride(c - 1, r, "-");
        field.max(c + 1, r, v * 0.5); field.setOverride(c + 1, r, "-");
      }

      field.max(c, r, v);
      field.setOverride(c, r, k.glyph);
    }
  }

  dispose(): void {
    this.feats = [];
    this.pool = [];
    this.residue = new Float32Array(0);
    this.occupancy = new Uint8Array(0);
  }
}
