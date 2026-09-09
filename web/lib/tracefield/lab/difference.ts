import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "./reader";

/**
 * DIFFERENCE — the machine keeps only what changed.
 *
 * Static architecture is not dimmed, it is never written. A building has no
 * representation here at all, because nothing about it ever changed and there
 * is therefore nothing to keep. What survives is feet, fabric, hair, traffic,
 * the edge of a face turning.
 *
 * The brief's instruction was: no crude binary threshold, design the decay.
 * Three studies do that three structurally different ways.
 *
 *   decay   one continuous energy field. Change raises it, time lowers it on an
 *           authored curve. Reads as a wake.
 *   strata  change is filed by AGE. Each age band gets its own glyph class, so
 *           the picture can be read as a section through time rather than as a
 *           single blurred quantity. This is the archaeology.
 *   front   only the LEADING EDGE of change survives — the second derivative,
 *           where movement is arriving rather than where it already is. A body
 *           becomes the boundary it is pushing through the frame.
 *
 * All three run on the reader's `delta`, which is the raw inter-frame
 * difference for one DECODED frame. Nothing is smoothed before it gets here on
 * purpose: smoothing difference is how frame-difference effects turn into
 * motion blur, and motion blur is not a record of change, it is a photograph
 * taken badly.
 */

export type DifferenceVariant = "decay" | "strata" | "front";

export interface DifferenceOptions {
  variant?: DifferenceVariant;
  /** Change below this is noise and is discarded, not dimmed. */
  gate?: number;
  /**
   * Share of the frame's cells that may be admitted as "changed".
   *
   * DIFFERENCE cannot use a constant threshold. On a tripod, 0.1 keeps a
   * walking body and nothing else; on the hand-held street clip the camera
   * changes every textured cell in the frame and the same 0.1 answers "what
   * changed?" with "everything", which is true and says nothing. Selecting a
   * PERCENTILE instead fixes the density by construction: the machine keeps
   * the strongest N% of the change it can see, whatever the footage is doing,
   * and the gate rises and falls with the camera on its own.
   */
  keep?: number;
  /** Per decoded frame. 0.90 ~= 0.7s of visible wake at 24fps. */
  decay?: number;
  /** Tone curve on the written value. <1 lifts faint change. */
  gamma?: number;
  gain?: number;
  /** Cells whose written value falls below this are left empty. */
  floor?: number;
}

/**
 * Age bands for `strata`, in decoded frames, with the glyph each band writes.
 *
 * The glyphs descend the evidence vocabulary rather than merely getting
 * lighter: a change happening NOW is bounded and held (`0`, `[`), a change a
 * moment ago still has direction (`+`, `|`), and an old change has only
 * contact left (`:`, `·`). Age is therefore legible as a change in KIND, which
 * a brightness ramp alone cannot express.
 */
const STRATA: { maxAge: number; glyph: string; weight: number }[] = [
  { maxAge: 1, glyph: "0", weight: 1.0 },
  { maxAge: 3, glyph: "[", weight: 0.9 },
  { maxAge: 7, glyph: "+", weight: 0.7 },
  { maxAge: 13, glyph: "|", weight: 0.55 },
  { maxAge: 24, glyph: ":", weight: 0.4 },
  { maxAge: 44, glyph: "·", weight: 0.28 },
];

export class DifferenceSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private o: Required<DifferenceOptions>;

  private energy = new Float32Array(0);
  private prevDelta = new Float32Array(0);
  private age = new Int16Array(0);
  private peak = new Float32Array(0);
  private n = 0;

  constructor(id: string, reader: FrameReader, opts: DifferenceOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.o = {
      variant: opts.variant ?? "decay",
      gate: opts.gate ?? 0.1,
      keep: opts.keep ?? 0.1,
      decay: opts.decay ?? 0.9,
      gamma: opts.gamma ?? 0.75,
      gain: opts.gain ?? 1.15,
      floor: opts.floor ?? 0.06,
    };
  }

  configure(opts: DifferenceOptions): void {
    Object.assign(this.o, opts);
  }

  private ensure(n: number): void {
    if (this.n === n) return;
    this.energy = new Float32Array(n);
    this.prevDelta = new Float32Array(n);
    this.age = new Int16Array(n).fill(9999);
    this.peak = new Float32Array(n);
    this.n = n;
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    this.ensure(field.size);

    const { delta, inside, cols } = rd;
    const { variant, decay, gamma, gain, floor } = this.o;
    const gate = Math.max(this.o.gate, rd.percentile(1 - this.o.keep));
    const { energy, prevDelta, age, peak } = this;

    // Temporal state advances on DECODED frames only. Running it per rAF would
    // decay two to three times faster than the footage and make the half-life
    // depend on the viewer's refresh rate.
    if (rd.advanced) {
      for (let i = 0; i < energy.length; i++) {
        const d = delta[i] >= gate ? delta[i] : 0;

        if (variant === "front") {
          // Arriving change only: how much MORE is happening here than was
          // happening here a frame ago. A body moving at constant speed writes
          // its leading boundary and stops writing its interior, because the
          // interior's difference is steady and its derivative is zero.
          const rise = d - prevDelta[i];
          const f = rise > 0 ? rise : 0;
          const faded = energy[i] * decay;
          energy[i] = f > faded ? f : faded;
        } else {
          const faded = energy[i] * decay;
          energy[i] = d > faded ? d : faded;
        }
        prevDelta[i] = d;

        if (variant === "strata") {
          if (d > 0) {
            age[i] = 0;
            if (d > peak[i]) peak[i] = d;
          } else if (age[i] < 9999) {
            age[i]++;
            if (age[i] > 44) { age[i] = 9999; peak[i] = 0; }
          }
        }
      }
    }

    if (variant === "strata") {
      const last = STRATA[STRATA.length - 1].maxAge;
      for (let i = 0; i < age.length; i++) {
        if (!inside[i]) continue;
        const a = age[i];
        if (a > last) continue;
        const p = peak[i];
        // A stratum needs a change that was worth recording, but only just:
        // the percentile gate has already selected the strongest change in the
        // frame, and stacking a second multiplier on top of it emptied the
        // field entirely whenever the camera moved.
        if (p < gate * 1.05) continue;
        let band = STRATA[STRATA.length - 1];
        for (const b of STRATA) { if (a <= b.maxAge) { band = b; break; } }
        const v = Math.min(1, p * band.weight * gain);
        if (v < floor) continue;
        const c = i % cols;
        const r = (i / cols) | 0;
        field.max(c, r, v);
        field.setOverride(c, r, band.glyph);
      }
      return;
    }

    for (let i = 0; i < energy.length; i++) {
      if (!inside[i]) continue;
      const e = energy[i];
      if (e <= 0) continue;
      const v = Math.min(1, Math.pow(e, gamma) * gain);
      if (v < floor) continue;
      field.max(i % cols, (i / cols) | 0, v);
    }
  }

  dispose(): void {
    this.energy = this.prevDelta = this.peak = new Float32Array(0);
    this.age = new Int16Array(0);
    this.n = 0;
  }
}
