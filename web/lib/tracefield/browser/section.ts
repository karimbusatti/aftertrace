import type { Field } from "../field";
import { CUT_THRESHOLD } from "./echo2";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "../lab/reader";

/**
 * STRATA, as a section rather than as a ramp.
 *
 * The lab study filed change by age and then drew every band through the same
 * glyph ramp, so age arrived as a change of character within one uniform
 * texture. Read quickly, that is a brightness gradient — which is exactly the
 * generic frame-difference look the family had to escape.
 *
 * A real section does not shade its layers. It shows different MATERIALS with
 * visible boundaries between them, and you read depth because the substance
 * changes, not because it gets fainter. So each band here is a separate field
 * with its own grain, its own structure and its own grey:
 *
 *   NOW       fine grain, contiguous fill. Solid, continuous, bright.
 *   RECENT    medium grain, hatch — marks on alternate columns only. Open
 *             enough to see through, regular enough to read as a stratum.
 *   OLD       coarse grain, scattered contact on a stable hash. Not a fainter
 *             version of the hatch: a different deposit.
 *
 * The three bands are cut from the same measurement — decoded frames since this
 * cell last changed — so the boundaries between them are real and move as the
 * footage moves.
 *
 * THE GATE IS A PERCENTILE, NOT A CONSTANT
 * On a hand-held clip the camera changes every textured cell at once and an
 * absolute threshold answers "what changed?" with "everything". Selecting the
 * strongest share of the frame keeps density stable across a tripod shot, a
 * shoulder-held shot and a hard cut.
 */

export type Band = "now" | "recent" | "old";

export interface SectionOptions {
  band?: Band;
  /** Upper age of this band, in decoded frames. */
  maxAge?: number;
  /** Lower age of this band, in decoded frames. */
  minAge?: number;
  /** Share of the frame that may be admitted as changed. */
  keep?: number;
  /** Absolute floor under the percentile gate. */
  gate?: number;
  /** `recent`: draw every Nth column. */
  pitch?: number;
  /** `old`: share of eligible cells kept. */
  survival?: number;
  gain?: number;
  floor?: number;
}

export class SectionSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private o: Required<SectionOptions>;
  private age = new Int16Array(0);
  private peak = new Float32Array(0);
  private n = 0;
  private lastTick = -1;

  constructor(id: string, reader: FrameReader, opts: SectionOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.o = {
      band: opts.band ?? "now",
      minAge: opts.minAge ?? 0,
      maxAge: opts.maxAge ?? 2,
      keep: opts.keep ?? 0.16,
      gate: opts.gate ?? 0.09,
      pitch: opts.pitch ?? 2,
      survival: opts.survival ?? 0.3,
      gain: opts.gain ?? 1.25,
      floor: opts.floor ?? 0.07,
    };
  }

  configure(opts: SectionOptions): void {
    Object.assign(this.o, opts);
  }

  private ensure(n: number): void {
    if (this.n === n) return;
    this.age = new Int16Array(n).fill(9999);
    this.peak = new Float32Array(n);
    this.n = n;
  }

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

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    this.ensure(field.size);

    const { band, minAge, maxAge, keep, gate: floorGate, pitch, survival, gain, floor } = this.o;
    // Change with the camera taken out (see `FrameReader.still`): on a
    // hand-held shot the raw difference files every textured cell as moved,
    // and the section was a wall.
    const gate = Math.max(floorGate, rd.stillPercentile(1 - keep));
    const { age, peak } = this;
    const { still: delta, inside, cols } = rd;

    if (rd.tick !== this.lastTick) {
      this.lastTick = rd.tick;
      // A cut is not movement. Across a cut every cell changes at once, and
      // filing that as change ages the whole frame together — on footage that
      // cuts every second and a half the OLD band became a solid wall of
      // glyphs. After a cut the machine has no history of what it is looking
      // at, so it keeps none: the same measured detector ECHO uses.
      if (this.isCut()) {
        age.fill(9999);
        peak.fill(0);
      } else
      for (let i = 0; i < age.length; i++) {
        if (delta[i] >= gate) {
          age[i] = 0;
          if (delta[i] > peak[i]) peak[i] = delta[i];
        } else if (age[i] < 9999) {
          age[i]++;
          if (age[i] > 400) { age[i] = 9999; peak[i] = 0; }
        }
      }
    }

    for (let i = 0; i < age.length; i++) {
      if (!inside[i]) continue;
      const a = age[i];
      if (a < minAge || a > maxAge) continue;
      const p = peak[i];
      if (p < gate) continue;

      const c = i % cols;
      const r = (i / cols) | 0;

      if (band === "recent") {
        // A hatch is a structure, not a texture: it has a pitch, and you can
        // see the ground through it.
        if (c % pitch !== 0) continue;
      } else if (band === "old") {
        // Stable hash so an old deposit sits still. Age within the band thins
        // it further, so the bottom of the section is sparser than the top.
        const h = (((c * 374761393) ^ (r * 668265263)) >>> 0) / 4294967296;
        const through = (a - minAge) / Math.max(1, maxAge - minAge);
        if (h > survival * (1 - through * 0.65)) continue;
      }

      const v = Math.min(1, p * gain);
      if (v < floor) continue;
      field.max(c, r, v);
    }
  }

  dispose(): void {
    this.age = new Int16Array(0);
    this.peak = new Float32Array(0);
    this.n = 0;
  }
}
