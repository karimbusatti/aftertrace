import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "./reader";

/**
 * PRINT — reproduction quality as a function of attention.
 *
 * The brief's test for this family was explicit: give it genuine
 * machine-vision meaning or archive the whole thing. A halftone with no
 * argument behind it is a filter, and there are already four of them in the
 * legacy set.
 *
 * The one justification with real content is this: a machine does not
 * reproduce a scene evenly. It spends resolution where it is attending and
 * coarsens everything else. So here the SCREEN FREQUENCY is driven by measured
 * attention — held motion energy — rather than by a fixed ruling:
 *
 *   attending    1 cell per dot. full glyph resolution, every tonal step.
 *   half         2x2 block, one glyph for four cells.
 *   ignoring     4x4 block, one glyph for sixteen.
 *
 * A person walking through a static street is therefore printed at plate
 * quality while the street around them drops to a coarse screen — not dimmed,
 * not removed, just reproduced badly, the way a compressor allocates bits.
 *
 * Two studies:
 *   screen   attention drives resolution, tone drives ink.
 *   plate    the same, but resolution is EARNED over time — a region has to
 *            hold attention before it is granted detail, and loses it slowly.
 *            Reproduction quality becomes a record rather than a reflex.
 *
 * Whether this clears the bar is a question for the lab, not for this file.
 */

export type PrintVariant = "screen" | "plate";

export interface PrintOptions {
  variant?: PrintVariant;
  /** Attention above this prints at full cell resolution. */
  fine?: number;
  /** Attention above this prints at 2x2. Below it, 4x4. */
  mid?: number;
  gamma?: number;
  gain?: number;
  floor?: number;
  /** `plate`: rise and fall of earned attention, per decoded frame. */
  rise?: number;
  fall?: number;
}

export class PrintSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private o: Required<PrintOptions>;
  private earned = new Float32Array(0);

  constructor(id: string, reader: FrameReader, opts: PrintOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.o = {
      variant: opts.variant ?? "screen",
      fine: opts.fine ?? 0.3,
      mid: opts.mid ?? 0.09,
      gamma: opts.gamma ?? 1.1,
      gain: opts.gain ?? 1.15,
      floor: opts.floor ?? 0.07,
      rise: opts.rise ?? 0.16,
      fall: opts.fall ?? 0.02,
    };
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    if (this.earned.length !== field.size) this.earned = new Float32Array(field.size);

    const { variant, fine, mid, gamma, gain, floor, rise, fall } = this.o;
    const { lum, motion, inside, cols } = rd;
    const attention = variant === "plate" ? this.earned : motion;

    if (variant === "plate" && rd.advanced) {
      for (let i = 0; i < this.earned.length; i++) {
        const m = motion[i];
        this.earned[i] += m > this.earned[i] ? (m - this.earned[i]) * rise : -this.earned[i] * fall;
      }
    }

    // Blocks are laid out on a fixed lattice so the screen does not crawl as
    // attention shifts; only the block SIZE changes, which is what a change of
    // ruling actually looks like.
    const done = new Uint8Array(field.size);
    for (let r = rd.y0; r < rd.y1; r++) {
      for (let c = rd.x0; c < rd.x1; c++) {
        const i = r * cols + c;
        if (done[i] || !inside[i]) continue;
        const a = attention[i];
        const k = a >= fine ? 1 : a >= mid ? 2 : 4;
        const bc = c - ((c - rd.x0) % k);
        const br = r - ((r - rd.y0) % k);

        let sum = 0, n = 0;
        for (let rr = br; rr < br + k && rr < rd.y1; rr++) {
          for (let cc = bc; cc < bc + k && cc < rd.x1; cc++) {
            const j = rr * cols + cc;
            if (!inside[j]) continue;
            sum += lum[j];
            n++;
            done[j] = 1;
          }
        }
        if (n === 0) continue;
        const v = Math.min(1, Math.pow(sum / n, gamma) * gain);
        if (v < floor) continue;
        // One glyph stands for the whole block: at k=4 that is a sixteenth of
        // the information the medium could carry, which is the point.
        for (let rr = br; rr < br + k && rr < rd.y1; rr++) {
          for (let cc = bc; cc < bc + k && cc < rd.x1; cc++) {
            if (rr === br && cc === bc) field.max(cc, rr, v);
            else if (k > 1) field.max(cc, rr, v * 0.16);
          }
        }
      }
    }
  }

  dispose(): void {
    this.earned = new Float32Array(0);
  }
}
