import type { Field } from "../field";
import type { Source, SourceContext } from "./types";

/**
 * Ambient machine activity.
 *
 * Not television static. This is a very small number of isolated contacts
 * appearing and disappearing across an otherwise empty field — a sensor that
 * is switched on and registering almost nothing. The value is deliberately low
 * enough to land at the bottom of the ramp, so it reads as `·` and `.`, never
 * as structure.
 *
 * Cells are chosen by a cycling hash rather than Math.random so the pattern
 * neither repeats visibly nor allocates.
 */

export interface NoiseSourceOptions {
  /** Share of cells lit at any moment. Default 0.004 — four in a thousand. */
  density?: number;
  /** Contacts per second. Low values read as a slow instrument. */
  rate?: number;
  intensity?: number;
}

export class NoiseSource implements Source {
  readonly id: string;
  enabled = true;

  private opts: Required<NoiseSourceOptions>;
  private seed = 0x2f6e2b1;
  private acc = 0;
  private live: Int32Array = new Int32Array(0);
  private liveCount = 0;

  constructor(id: string, opts: NoiseSourceOptions = {}) {
    this.id = id;
    this.opts = {
      density: opts.density ?? 0.004,
      rate: opts.rate ?? 6,
      intensity: opts.intensity ?? 0.3,
    };
  }

  private next(): number {
    // xorshift32 — deterministic, allocation-free.
    this.seed ^= this.seed << 13;
    this.seed ^= this.seed >>> 17;
    this.seed ^= this.seed << 5;
    return (this.seed >>> 0) / 4294967296;
  }

  write(field: Field, ctx: SourceContext): void {
    if (!this.enabled) return;

    const target = Math.max(1, Math.round(field.size * this.opts.density));
    if (this.live.length !== target) {
      this.live = new Int32Array(target).fill(-1);
      this.liveCount = 0;
    }

    // Replace a few contacts per second rather than reshuffling every frame,
    // which would flicker.
    this.acc += ctx.dt * this.opts.rate;
    while (this.acc >= 1) {
      this.acc -= 1;
      const slot = Math.floor(this.next() * target);
      this.live[slot] = Math.floor(this.next() * field.size);
      if (this.liveCount < target) this.liveCount++;
    }

    for (let i = 0; i < target; i++) {
      const idx = this.live[i];
      if (idx < 0) continue;
      const c = idx % field.cols;
      const r = (idx / field.cols) | 0;
      field.max(c, r, this.opts.intensity);
    }
  }
}
