import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "../lab/reader";
import { BlobTracker, type BlobTrack } from "../lab/blob";

/**
 * IDENTITY, with the failure made visible.
 *
 * The body is written from its own track id, repeating across each row of the
 * mass. There is no label, no box, no card, no percentage, and no claim of
 * recognition of any kind: the number is a counter the tracker assigned on
 * first sight, and the moment it loses the thread the counter changes.
 *
 * That moment is the best thing this effect does, and the lab version let it
 * pass unmarked — the digits simply became different digits, which at a glance
 * is indistinguishable from the body moving. So reassignment is recorded:
 * where a cell that belonged to one live track is taken over by another, a
 * scar is written and held for about a second, at full weight and as a hard
 * mark rather than a digit.
 *
 * The scar is not a warning symbol or an alert. It is the absence of a number
 * where a number should be — the machine, briefly, with nothing to say.
 */

export interface NumeralOptions {
  gain?: number;
  floor?: number;
  /** Per decoded frame persistence of a reassignment scar. */
  scarDecay?: number;
  /** Glyph written where continuity broke. */
  scarGlyph?: string;
  /** A track must have earned at least this much hold for its loss to scar. */
  scarHold?: number;
  /**
   * If more than this share of the frame would scar in one step, nothing does.
   *
   * At a hard cut every track in the frame dies at once. That is the camera
   * changing, not the machine losing a person, and marking it as reassignment
   * covered half the screen in scars — a slab that said nothing. Reassignment
   * is interesting because it is local and rare; when it stops being either,
   * it is a different event and should not borrow this one's language.
   */
  scarBudget?: number;
}

export class NumeralSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private tracker: BlobTracker;
  private o: Required<NumeralOptions>;
  private lastId = new Int32Array(0);
  private lastHold = new Float32Array(0);
  private scar = new Float32Array(0);
  private pending = new Int32Array(0);
  private n = 0;
  private lastTick = -1;

  constructor(id: string, reader: FrameReader, tracker: BlobTracker, opts: NumeralOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.tracker = tracker;
    this.o = {
      gain: opts.gain ?? 1.45,
      floor: opts.floor ?? 0.1,
      scarDecay: opts.scarDecay ?? 0.955,
      scarGlyph: opts.scarGlyph ?? "/",
      scarHold: opts.scarHold ?? 0.5,
      scarBudget: opts.scarBudget ?? 0.06,
    };
  }

  configure(opts: NumeralOptions): void {
    Object.assign(this.o, opts);
  }

  private ensure(n: number): void {
    if (this.n === n) return;
    this.lastId = new Int32Array(n).fill(-1);
    this.lastHold = new Float32Array(n);
    this.scar = new Float32Array(n);
    this.pending = new Int32Array(n);
    this.n = n;
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    this.ensure(field.size);

    if (rd.advanced) this.tracker.update(field.size);
    const fresh = rd.tick !== this.lastTick;
    if (fresh) {
      this.lastTick = rd.tick;
      for (let i = 0; i < this.scar.length; i++) this.scar[i] *= this.o.scarDecay;
    }

    const { fg, owner, tracks } = this.tracker;
    const { gain, floor, scarGlyph } = this.o;
    const cols = field.cols;

    const byId = new Map<number, BlobTrack>();
    for (const t of tracks) byId.set(t.id, t);

    // A scar means "the machine lost a person it had been holding, and gave
    // their cells to someone else". Two conditions, both necessary: the track
    // that owned the cell must be GONE — not merely have a wobbling boundary —
    // and it must have earned real confidence before it went. Without the
    // first, every frame scars along every edge; without the second, the
    // flicker of a half-second detection reads the same as losing a body.
    let marks = 0;
    if (fresh) {
      const budget = Math.round(fg.length * this.o.scarBudget);
      this.pending.fill(0);
      for (let i = 0; i < fg.length; i++) {
        const oid = owner[i];
        const was = this.lastId[i];
        if (was >= 0 && oid !== was && !byId.has(was) && this.lastHold[i] >= this.o.scarHold) {
          this.pending[i] = 1;
          marks++;
        }
      }
      // Everything dying at once is a camera cut, not a reassignment.
      if (marks > 0 && marks <= budget) {
        for (let i = 0; i < fg.length; i++) if (this.pending[i]) this.scar[i] = 1;
      }
    }

    for (let i = 0; i < fg.length; i++) {
      const oid = owner[i];
      const c = i % cols;
      const r = (i / cols) | 0;

      if (oid < 0) {
        if (fresh) { this.lastId[i] = -1; this.lastHold[i] = 0; }
        const s = this.scar[i];
        if (s > floor) { field.max(c, r, s); field.setOverride(c, r, scarGlyph); }
        continue;
      }

      const tr = byId.get(oid);
      if (!tr) continue;

      if (fresh) {
        this.lastId[i] = oid;
        this.lastHold[i] = tr.hold;
      }

      const s = this.scar[i];
      if (s > 0.25) {
        field.max(c, r, s);
        field.setOverride(c, r, scarGlyph);
        continue;
      }

      const label = String(tr.id);
      // Phase the repeat by the track's own left edge so the digits stay
      // locked to the body while it moves rather than sliding through it.
      const ch = label.charCodeAt(Math.abs(c - Math.round(tr.box[0])) % label.length);
      const v = Math.min(1, fg[i] * gain * (0.35 + tr.hold * 0.65));
      if (v < floor) continue;
      field.max(c, r, v);
      field.setOverride(c, r, String.fromCharCode(ch));
    }
  }

  dispose(): void {
    this.lastId = this.pending = new Int32Array(0);
    this.lastHold = this.scar = new Float32Array(0);
    this.n = 0;
  }
}
