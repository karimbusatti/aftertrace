import type { Field } from "../field";
import type { Source, SourceContext } from "./types";

/**
 * Turn a moving image into evidence.
 *
 * A frame is drawn to a small offscreen canvas at exactly the grid resolution,
 * so the browser's own scaler does the box-filtering for us — far faster and
 * better than averaging pixels in JavaScript. One `drawImage` plus one
 * `getImageData` per frame, into buffers allocated once.
 *
 * The result is deliberately not a photographic reproduction. Three controls
 * shape what survives:
 *
 *   gamma      redistributes tone, so a body is not a flat mid-grey slab
 *   floor      below this, evidence is discarded rather than dimmed — this is
 *              what empties the background instead of filling it with faint
 *              marks, and it is the difference between a composition and an
 *              ASCII converter
 *   edgeBoost  mixes in local gradient, so silhouette and internal structure
 *              read as structure rather than as tone
 *
 * The canvas is 2D and tiny (at most ~180x70). It exists only to resample; the
 * visible output is always text.
 */

export interface MediaSourceOptions {
  /** 0 = ignore tone entirely, 1 = tone only. Default 0.35 favours edges. */
  edgeBoost?: number;
  /** Tone curve. >1 darkens midtones, emptying the field. Default 1.35. */
  gamma?: number;
  /** Evidence below this is dropped to zero. Default 0.16. */
  floor?: number;
  /** Multiplier applied after shaping. Default 1. */
  gain?: number;
  /** Invert luminance, for dark subjects on light grounds. */
  invert?: boolean;
  /** Fit the frame into the grid rather than filling it. Default cover. */
  fit?: "cover" | "contain";
}

type FrameSource = HTMLVideoElement | HTMLImageElement | ImageBitmap | HTMLCanvasElement;

/**
 * Sources may be supplied lazily.
 *
 * React runs child effects before parent effects, so a field created by a
 * child component would otherwise be constructed before the parent had made
 * its video element — and would capture null forever. Passing a getter defers
 * resolution to the first frame, by which point every effect has run.
 */
type FrameProvider = FrameSource | (() => FrameSource | null | undefined);

function isReady(src: FrameSource): boolean {
  if (typeof HTMLVideoElement !== "undefined" && src instanceof HTMLVideoElement) {
    return src.readyState >= 2 && src.videoWidth > 0;
  }
  if (typeof HTMLImageElement !== "undefined" && src instanceof HTMLImageElement) {
    return src.complete && src.naturalWidth > 0;
  }
  return true;
}

function sourceSize(src: FrameSource): { w: number; h: number } {
  if (typeof HTMLVideoElement !== "undefined" && src instanceof HTMLVideoElement) {
    return { w: src.videoWidth, h: src.videoHeight };
  }
  if (typeof HTMLImageElement !== "undefined" && src instanceof HTMLImageElement) {
    return { w: src.naturalWidth, h: src.naturalHeight };
  }
  return { w: (src as ImageBitmap).width, h: (src as ImageBitmap).height };
}

export class MediaSource implements Source {
  readonly id: string;
  enabled = true;

  private provider: FrameProvider;
  private opts: Required<MediaSourceOptions>;

  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private lum: Float32Array = new Float32Array(0);
  private w = 0;
  private h = 0;

  constructor(id: string, src: FrameProvider, opts: MediaSourceOptions = {}) {
    this.id = id;
    this.provider = src;
    this.opts = {
      edgeBoost: opts.edgeBoost ?? 0.35,
      gamma: opts.gamma ?? 1.35,
      floor: opts.floor ?? 0.16,
      gain: opts.gain ?? 1,
      invert: opts.invert ?? false,
      fit: opts.fit ?? "cover",
    };
  }

  setSource(src: FrameProvider): void {
    this.provider = src;
  }

  private resolve(): FrameSource | null {
    const s = typeof this.provider === "function" ? this.provider() : this.provider;
    return s ?? null;
  }

  configure(opts: MediaSourceOptions): void {
    Object.assign(this.opts, opts);
  }

  private ensure(cols: number, rows: number): boolean {
    if (this.canvas && this.w === cols && this.h === rows) return true;
    if (typeof document === "undefined") return false;

    this.canvas = this.canvas ?? document.createElement("canvas");
    this.canvas.width = cols;
    this.canvas.height = rows;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    if (!this.ctx) return false;
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = "high";
    this.lum = new Float32Array(cols * rows);
    this.w = cols;
    this.h = rows;
    return true;
  }

  write(field: Field, ctx: SourceContext): void {
    if (!this.enabled) return;
    const src = this.resolve();
    if (!src || !isReady(src)) return;

    const { cols, rows } = field;
    if (!this.ensure(cols, rows) || !this.ctx) return;

    const { w: sw, h: sh } = sourceSize(src);
    if (!sw || !sh) return;

    // Aspect-correct placement. The grid cell is ~1:1.9, so the drawing
    // surface is anisotropic — we correct for that here, otherwise every
    // figure comes out squat.
    const cellAspect = ctx.grid.cellW / ctx.grid.cellH;
    const targetW = cols;
    const targetH = rows;
    const srcAspect = sw / sh;
    const dstAspect = (targetW * cellAspect) / targetH;

    let dw = targetW;
    let dh = targetH;
    const wider = srcAspect > dstAspect;
    const fill = this.opts.fit === "cover";
    if (wider === fill) {
      dh = targetH;
      dw = (targetH * srcAspect) / cellAspect;
    } else {
      dw = targetW;
      dh = (targetW * cellAspect) / srcAspect;
    }
    const dx = (targetW - dw) / 2;
    const dy = (targetH - dh) / 2;

    this.ctx.clearRect(0, 0, cols, rows);
    try {
      this.ctx.drawImage(src as CanvasImageSource, dx, dy, dw, dh);
    } catch {
      return; // frame not decodable this tick
    }

    const data = this.ctx.getImageData(0, 0, cols, rows).data;
    const lum = this.lum;
    const inv = this.opts.invert;

    // Rec.709 luma, integer-weighted to stay off the float path.
    for (let i = 0, p = 0; i < lum.length; i++, p += 4) {
      const v = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
      lum[i] = inv ? 1 - v / 255 : v / 255;
    }

    const { edgeBoost, gamma, floor, gain } = this.opts;
    const toneWeight = 1 - edgeBoost;

    for (let r = 0; r < rows; r++) {
      const rowOff = r * cols;
      for (let c = 0; c < cols; c++) {
        const i = rowOff + c;
        const tone = lum[i];

        let value = tone * toneWeight;

        if (edgeBoost > 0) {
          // Cheap 4-neighbour gradient. Clamped at the borders so the frame
          // edge does not register as a permanent structural line.
          const l = c > 0 ? lum[i - 1] : tone;
          const rr = c < cols - 1 ? lum[i + 1] : tone;
          const u = r > 0 ? lum[i - cols] : tone;
          const d = r < rows - 1 ? lum[i + cols] : tone;
          const gx = rr - l;
          const gy = d - u;
          const mag = Math.min(1, Math.sqrt(gx * gx + gy * gy) * 2.2);
          value += mag * edgeBoost;
        }

        value = Math.pow(Math.min(1, value), gamma) * gain;
        if (value < floor) continue; // discard, do not dim
        field.max(c, r, Math.min(1, value));
      }
    }
  }

  dispose(): void {
    this.canvas = null;
    this.ctx = null;
    this.lum = new Float32Array(0);
    this.w = this.h = 0;
  }
}
