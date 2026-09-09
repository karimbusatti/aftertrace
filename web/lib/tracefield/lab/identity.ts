import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "./reader";
import type { BlobTracker, BlobTrack } from "./blob";

/**
 * IDENTITY — the machine replaces appearance with its own language.
 *
 * The ids are real. They come from the same BlobTracker that BLOB draws, they
 * are assigned on first sight and they are never reused. There is no
 * recognition here of any kind: the machine cannot tell you who anyone is, and
 * it does not claim to. What it has is a counter and a continuity assumption —
 * "this region is probably the region I saw last frame" — and that is exactly
 * what gets written on the body.
 *
 * WHAT THIS DELIBERATELY IS NOT
 * -----------------------------
 * No profile cards. No names. No fabricated attributes. No confidence
 * percentages. No cross-camera claims, because there is only one camera and a
 * cross-camera claim would be a lie. The identifier is not displayed NEXT to
 * the person in a label, which is the Watch Dogs move; it is written THROUGH
 * them, because from the machine's side the number is not an annotation on a
 * body, it is what the body has been replaced by.
 *
 * The most honest thing in this effect is what happens when it fails. Walk
 * behind a column and come back and you are a different number. The machine
 * has no idea you are the same person. That is the piece.
 *
 * THREE STUDIES
 *   numeral   the body is woven from its own identifier, repeating across each
 *             row of the mass.
 *   outlive   the number stays after the body has gone. Identifiers accumulate
 *             in the room; the people do not.
 *   renumber  every id a cell has ever carried is kept, superseded ones fading
 *             underneath. Where tracking is stable a cell shows one number.
 *             Where it is not, it shows the machine changing its mind.
 */

export type IdentityVariant = "numeral" | "outlive" | "renumber";

export interface IdentityOptions {
  variant?: IdentityVariant;
  gain?: number;
  floor?: number;
  /** `outlive` / `renumber`: per decoded frame persistence of a written id. */
  decay?: number;
  /** Ceiling on remembered weight, so memory never outshines the live body. */
  memoryMax?: number;
}

export class IdentitySource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private tracker: BlobTracker;
  private o: Required<IdentityOptions>;

  /** Remembered identifier per cell, and how strongly it is still held. */
  private memChar = new Int16Array(0);
  private memWeight = new Float32Array(0);
  /** The id that last owned this cell, for detecting a renumber. */
  private lastId = new Int32Array(0);
  private changes = new Uint8Array(0);

  constructor(id: string, reader: FrameReader, tracker: BlobTracker, opts: IdentityOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.tracker = tracker;
    this.o = {
      variant: opts.variant ?? "numeral",
      gain: opts.gain ?? 1.4,
      floor: opts.floor ?? 0.1,
      decay: opts.decay ?? 0.972,
      memoryMax: opts.memoryMax ?? 0.32,
    };
  }

  private ensure(n: number): void {
    if (this.memChar.length === n) return;
    this.memChar = new Int16Array(n).fill(-1);
    this.memWeight = new Float32Array(n);
    this.lastId = new Int32Array(n).fill(-1);
    this.changes = new Uint8Array(n);
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    this.ensure(field.size);
    if (rd.advanced) this.tracker.update(field.size);

    const { fg, owner, tracks } = this.tracker;
    const { variant, gain, floor, decay, memoryMax } = this.o;
    const cols = field.cols;

    const byId = new Map<number, BlobTrack>();
    for (const t of tracks) byId.set(t.id, t);

    if (rd.advanced && variant !== "numeral") {
      for (let i = 0; i < this.memWeight.length; i++) this.memWeight[i] *= decay;
    }

    // --- remembered identifiers, underneath --------------------------------
    if (variant !== "numeral") {
      for (let i = 0; i < this.memWeight.length; i++) {
        const w = this.memWeight[i];
        if (w < floor * 0.75) continue;
        const ch = this.memChar[i];
        if (ch < 0) continue;
        const c = i % cols, r = (i / cols) | 0;
        // A cell the machine has changed its mind about is marked as unstable
        // rather than as a digit: what is remembered there is the fact of the
        // disagreement, not either of the numbers.
        const unstable = variant === "renumber" && this.changes[i] > 1;
        field.max(c, r, unstable ? Math.min(w, memoryMax) * 0.8 : Math.min(w, memoryMax));
        field.setOverride(c, r, unstable ? "?" : String.fromCharCode(ch));
      }
    }

    // --- live bodies, written as their own number --------------------------
    for (let i = 0; i < fg.length; i++) {
      const oid = owner[i];
      if (oid < 0) continue;
      const tr = byId.get(oid);
      if (!tr) continue;

      const c = i % cols, r = (i / cols) | 0;
      const label = String(tr.id);
      // Repeat the identifier across the row, phased by the track's own left
      // edge so the digits stay locked to the body while it moves rather than
      // sliding through it.
      const ch = label.charCodeAt(Math.abs(c - Math.round(tr.box[0])) % label.length);

      const v = Math.min(1, fg[i] * gain * (0.35 + tr.hold * 0.65));
      if (v < floor) continue;
      field.max(c, r, v);
      field.setOverride(c, r, String.fromCharCode(ch));

      if (variant !== "numeral") {
        if (this.lastId[i] >= 0 && this.lastId[i] !== oid && this.changes[i] < 255) {
          this.changes[i]++;
        }
        this.lastId[i] = oid;
        // Only a committed track writes into the record. Every momentary
        // component the camera's own movement produces used to leave a digit
        // too, and after a few seconds the room was solid numbers — which
        // reads as decoration, not as identifiers outliving their bodies.
        if (tr.hold > 0.6) {
          const w = Math.min(memoryMax, fg[i] * tr.hold);
          if (w > this.memWeight[i]) {
            this.memWeight[i] = w;
            this.memChar[i] = ch;
          }
        }
      }
    }
  }

  dispose(): void {
    this.memChar = new Int16Array(0);
    this.memWeight = new Float32Array(0);
    this.lastId = new Int32Array(0);
    this.changes = new Uint8Array(0);
  }
}
