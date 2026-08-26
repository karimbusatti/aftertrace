import type { Field } from "../field";
import type { Source, SourceContext } from "./types";

/**
 * The pointer, observed.
 *
 * The cursor is not decorated and no tooltip follows it. Instead the field
 * registers contact at the cell under the pointer, and that contact enters
 * history like any other evidence — so moving the mouse leaves a decaying
 * record, drawn by the same decay that governs a body leaving frame.
 *
 * The machine is a step behind on purpose. The mark eases toward the true
 * position rather than snapping, which is what makes it feel observed rather
 * than attached.
 */

export interface PointerSourceOptions {
  /** Fraction of remaining distance closed per frame at 60fps. */
  follow?: number;
  /** Cells of influence around the contact point. */
  radius?: number;
  strength?: number;
  /** Draw a small bracket pair at the contact cell. */
  mark?: boolean;
}

export class PointerSource implements Source {
  readonly id: string;
  enabled = true;

  private targetX = -1;
  private targetY = -1;
  private easedX = -1;
  private easedY = -1;
  private seen = false;
  private opts: Required<PointerSourceOptions>;
  private detach: (() => void) | null = null;

  constructor(id: string, opts: PointerSourceOptions = {}) {
    this.id = id;
    this.opts = {
      follow: opts.follow ?? 0.14,
      radius: opts.radius ?? 2.4,
      strength: opts.strength ?? 0.85,
      mark: opts.mark ?? true,
    };
  }

  /** Listen on an element. Returns a detach function. */
  attach(el: HTMLElement): () => void {
    const onMove = (e: PointerEvent) => {
      const r = el.getBoundingClientRect();
      this.targetX = e.clientX - r.left;
      this.targetY = e.clientY - r.top;
      if (!this.seen) {
        this.seen = true;
        this.easedX = this.targetX;
        this.easedY = this.targetY;
      }
    };
    const onLeave = () => {
      this.seen = false;
      this.targetX = this.targetY = -1;
    };

    el.addEventListener("pointermove", onMove, { passive: true });
    el.addEventListener("pointerleave", onLeave);
    this.detach = () => {
      el.removeEventListener("pointermove", onMove);
      el.removeEventListener("pointerleave", onLeave);
    };
    return this.detach;
  }

  /** For touch: register a single contact without a persistent pointer. */
  poke(x: number, y: number): void {
    this.targetX = x;
    this.targetY = y;
    this.easedX = x;
    this.easedY = y;
    this.seen = true;
  }

  write(field: Field, ctx: SourceContext): void {
    if (!this.enabled || !this.seen) return;

    // Normalise easing to 60fps so the lag feels identical at any frame rate.
    const k = 1 - Math.pow(1 - this.opts.follow, ctx.dt * 60);
    this.easedX += (this.targetX - this.easedX) * k;
    this.easedY += (this.targetY - this.easedY) * k;

    const col = this.easedX / ctx.grid.cellW;
    const row = this.easedY / ctx.grid.cellH;
    const { radius, strength } = this.opts;
    const r = Math.ceil(radius);

    const c0 = Math.round(col);
    const r0 = Math.round(row);

    for (let dr = -r; dr <= r; dr++) {
      for (let dc = -r; dc <= r; dc++) {
        const dist = Math.hypot(dc, dr * 0.55); // cells are tall; correct for it
        if (dist > radius) continue;
        const falloff = 1 - dist / radius;
        field.max(c0 + dc, r0 + dr, falloff * falloff * strength);
      }
    }

    if (this.opts.mark) {
      field.setOverride(c0 - 1, r0, "[");
      field.setOverride(c0 + 1, r0, "]");
    }
  }

  dispose(): void {
    this.detach?.();
    this.detach = null;
  }
}
