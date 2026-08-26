"use client";

import { useCallback, useRef } from "react";
import { TraceField } from "@/components/TraceField/TraceField";
import {
  NoiseSource, PointerSource, TRACE_RAMP,
  type Source, type Field, type SourceContext,
} from "@/lib/tracefield";
import type { Compositor } from "@/lib/tracefield/compositor";
import { LabFrame, Stats } from "../lab-ui";

/**
 * 10 — AFTERTRACE AS A WORD TARGET.
 *
 * The wordmark drawn as evidence rather than as type: the letters are a target
 * the field resolves toward, and pointer contact erodes them back into the
 * ramp. Moving across the word disturbs it; the disturbance decays and the
 * word reassembles.
 *
 * The letterforms are rasterised once to an offscreen canvas and sampled as a
 * mask — the same path the media source uses, so there is no second technique.
 */

class WordSource implements Source {
  readonly id = "word";
  enabled = true;
  private mask: Float32Array = new Float32Array(0);
  private w = 0;
  private h = 0;

  constructor(private text: string) {}

  private build(cols: number, rows: number, cellAspect: number): void {
    if (this.w === cols && this.h === rows) return;
    if (typeof document === "undefined") return;

    const canvas = document.createElement("canvas");
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;

    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, cols, rows);
    ctx.fillStyle = "#fff";

    // Cells are ~1:1.9, so type drawn on this surface must be stretched
    // vertically to come out proportional once rendered as glyphs.
    let size = 10;
    ctx.font = `700 ${size}px Archivo, system-ui, sans-serif`;
    const target = cols * 0.86;
    const measured = ctx.measureText(this.text).width;
    size = Math.max(4, (size * target) / Math.max(1, measured));
    ctx.font = `700 ${size}px Archivo, system-ui, sans-serif`;

    ctx.save();
    ctx.translate(cols / 2, rows / 2);
    ctx.scale(1, 1 / cellAspect / 1.9);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(this.text, 0, 0);
    ctx.restore();

    const data = ctx.getImageData(0, 0, cols, rows).data;
    this.mask = new Float32Array(cols * rows);
    for (let i = 0, p = 0; i < this.mask.length; i++, p += 4) {
      this.mask[i] = data[p] / 255;
    }
    this.w = cols;
    this.h = rows;
  }

  write(field: Field, ctx: SourceContext): void {
    if (!this.enabled) return;
    this.build(field.cols, field.rows, ctx.grid.cellW / ctx.grid.cellH);
    if (this.mask.length !== field.size) return;

    for (let i = 0; i < field.size; i++) {
      const m = this.mask[i];
      if (m <= 0.15) continue;
      const c = i % field.cols;
      const r = (i / field.cols) | 0;
      field.max(c, r, 0.55 + m * 0.45);
    }
  }
}

export default function Wordmark() {
  const ref = useRef<Compositor | null>(null);
  const get = useCallback(() => ref.current, []);

  return (
    <LabFrame
      state="10 Aftertrace word target"
      note="The wordmark as evidence. Move across it — contact writes into the same field and the letters give way, then reassemble as the disturbance decays."
    >
      <Stats get={get} />
      <TraceField
        ramp={TRACE_RAMP}
        historyMs={600}
        style={{ height: "70vh", cursor: "crosshair" }}
        label="The word Aftertrace rendered as a character field"
        setup={(c) => {
          ref.current = c;
          c.add(new WordSource("AFTERTRACE"));
          c.add(new NoiseSource("ambient", { density: 0.003, rate: 4, intensity: 0.22 }));
          const pointer = new PointerSource("pointer", {
            radius: 3.2, strength: 1, mark: false,
          });
          pointer.attach(c.getHost());
          c.add(pointer);
          return () => pointer.dispose();
        }}
      />
    </LabFrame>
  );
}
