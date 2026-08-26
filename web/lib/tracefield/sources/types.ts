import type { Field } from "../field";
import type { GridMetrics } from "../grid";

export interface SourceContext {
  grid: GridMetrics;
  /** Seconds since the compositor started. */
  time: number;
  /** Seconds since the previous frame. */
  dt: number;
}

/**
 * Anything that can write into the field.
 *
 * Sources never own the buffer and never allocate one. They receive the field
 * and write into it, so the compositor can run any number of them at a fixed
 * memory cost.
 */
export interface Source {
  readonly id: string;
  /** False to skip without removing — cheaper than rebuilding the list. */
  enabled?: boolean;
  write(field: Field, ctx: SourceContext): void;
  dispose?(): void;
}
