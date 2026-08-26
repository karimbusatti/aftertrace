import type { Field } from "../field";
import type { Source, SourceContext } from "./types";

/**
 * Machine labels, written into the field itself.
 *
 * `TRACK 03`, `LOST`, `FRAME 184 / 312` occupy real cells and are made of the
 * same material as the imagery. Nothing floats above the field in its own DOM
 * layer — the moment a label becomes a badge, the field stops being a single
 * surface and becomes a background with UI on top.
 *
 * Anchors are fractions of the grid, so a label stays where it belongs when
 * the viewport changes the number of cells.
 */

export interface Label {
  text: string;
  /** 0..1 across the grid. */
  x: number;
  /** 0..1 down the grid. */
  y: number;
  align?: "left" | "center" | "right";
  /** 0..1. Below ~0.35 the label reads as faint machine chatter. */
  weight?: number;
  /** Clears the cells behind the text so it stays readable over dense areas. */
  clearBehind?: boolean;
  visible?: boolean;
}

export class TextSource implements Source {
  readonly id: string;
  enabled = true;
  labels: Label[];

  constructor(id: string, labels: Label[] = []) {
    this.id = id;
    this.labels = labels;
  }

  set(labels: Label[]): void {
    this.labels = labels;
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;

    for (const label of this.labels) {
      if (label.visible === false || !label.text) continue;

      const row = Math.round(label.y * (field.rows - 1));
      const len = label.text.length;
      const anchor = Math.round(label.x * (field.cols - 1));
      const align = label.align ?? "left";
      const start =
        align === "center" ? anchor - (len >> 1)
        : align === "right" ? anchor - len + 1
        : anchor;

      const weight = label.weight ?? 1;

      if (label.clearBehind) {
        for (let i = -1; i <= len; i++) {
          const c = start + i;
          if (c < 0 || c >= field.cols) continue;
          const idx = field.index(c, row);
          field.current[idx] = 0;
          field.history[idx] = 0;
        }
      }

      for (let i = 0; i < len; i++) {
        const c = start + i;
        if (c < 0 || c >= field.cols) continue;
        const ch = label.text[i];
        if (ch === " ") continue;
        field.setOverride(c, row, ch);
        // Overridden cells still carry intensity so per-row styling and any
        // downstream effects treat them as present rather than as blanks.
        field.max(c, row, weight);
      }
    }
  }
}
