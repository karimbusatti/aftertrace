import type { Field } from "../field";
import type { Source, SourceContext } from "./types";
import { placeFrame } from "../grid";

/**
 * A person, preserved.
 *
 * This exists because the evidence-oriented MediaSource could not produce a
 * face. Its single scalar had to carry both appearance and tracking weight, so
 * isolating the subject meant raising a floor, and raising the floor deleted
 * exactly the mid-tones that describe skin, hair and cloth. The result was a
 * contour drawing of a mannequin.
 *
 * Here appearance and subject-membership are computed separately:
 *
 *   appearance  photographic tone, with local contrast so a face does not flatten
 *   mask        whether the cell is subject or ground, from a background model
 *
 * Isolation is therefore a MASK operation, never a threshold on brightness.
 * The background can be removed completely while the person keeps every tonal
 * step they had.
 *
 * POLARITY
 * --------
 * Glyphs are white on black, so ink is LIGHT. A face lit from the front must
 * therefore map bright skin to dense glyphs — `tone = L`. The first version of
 * this file used `tone = 1 - L` on the reasoning that "the person is the dark
 * thing against a light wall", which is true of the mask and false of the
 * appearance: it rendered a photographic negative, hollowing out the forehead
 * and cheeks and lighting up the hair. Measured on the development frame, the
 * backdrop sits at L=0.52 and the head at L=0.40, so the two overlap; only the
 * mask can separate them, and once it has, tone should be read straight.
 *
 * Both polarities are kept because the sweep compares them rather than
 * assuming, but `positive` is the default and the reason is above.
 *
 * BACKGROUND MODEL
 * ----------------
 * Assumes a controlled plain backdrop, which is what the development clip has.
 * The ground is estimated per row from the left and right margins OF THE DRAWN
 * IMAGE, so a vertical lighting gradient is handled without a learned model.
 *
 * The margins must be clipped to the drawn rectangle. Under `fit: "contain"`
 * the image occupies only part of the grid and `clearRect` leaves the rest
 * transparent; sampling the grid's own margins modelled the letterbox instead
 * of the backdrop, and every mask was then measured against the wrong
 * reference. Cells outside the drawn rectangle now contribute nothing at all.
 */

export type Polarity = "positive" | "negative";

export interface PortraitSourceOptions {
  /** `positive` = bright subject becomes dense glyphs. See POLARITY above. */
  polarity?: Polarity;
  /** Tone curve on appearance, applied after any auto-levels. */
  gamma?: number;
  /** 0..1 blend of local contrast into tone. Rescues flat, evenly-lit faces. */
  localContrast?: number;
  /** Radius in cells for the local mean. */
  contrastRadius?: number;
  /** Secondary only — never allowed to dominate the human. */
  edgeBoost?: number;
  /** Remove the ground using the background model. */
  isolate?: boolean;
  /**
   * Stretch the SUBJECT's own tonal range to fill the ramp.
   *
   * Only possible because the mask exists: the percentiles are taken over
   * subject cells alone, so the backdrop cannot drag the black point.
   */
  autoLevels?: boolean;
  /** Luminance distance from the modelled ground that counts as subject. */
  maskThreshold?: number;
  /** Softness of the mask edge, in luminance units. */
  maskSoftness?: number;
  /**
   * Close per-row holes in the mask.
   *
   * Skin that happens to match the backdrop's luminance punches holes through
   * a face. A person is convex across most rows, so filling between the first
   * and last confident cell in a row recovers them.
   */
  fillHoles?: boolean;
  /** Minimum tone for subject cells, so a black shirt never vanishes entirely. */
  subjectFloor?: number;
  gain?: number;
  fit?: "cover" | "contain";
  /** Scale the drawn frame about the focus point. 1 = no crop. */
  zoom?: number;
  /** Normalised focus, 0..1 across the overflow. 0.5 centres. */
  fx?: number;
  fy?: number;

  /**
   * MOTION WEIGHTING — 0..1, 0 disables.
   *
   * A street is mostly architecture, and architecture is the least interesting
   * thing a surveillance camera holds. Rendered on tone alone the buildings,
   * road markings and parked cars carry as much ink as the people, and the
   * field reads as texture rather than as a city with someone in it.
   *
   * The one signal that separates a pedestrian from a facade needs no model:
   * pedestrians CHANGE between frames and facades do not. Motion energy is the
   * absolute inter-frame luminance difference, held with a short decay so that
   * someone who pauses does not blink out.
   *
   *   tone *= (1 - motionWeight) + motionWeight * motion
   *
   * At 0.6 a static cell keeps 40% of its tone — the city stays legible — and
   * a moving cell keeps all of it. This is deliberately a weighting, not a
   * mask: nothing is cut out, and the person still has to be found.
   */
  motionWeight?: number;
  /** Scales the raw inter-frame difference into 0..1. */
  motionGain?: number;
  /** Per-analysed-frame decay of motion memory. */
  motionDecay?: number;
}

type FrameSource = HTMLVideoElement | HTMLImageElement | HTMLCanvasElement | ImageBitmap;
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

function sizeOf(src: FrameSource): { w: number; h: number } {
  if (typeof HTMLVideoElement !== "undefined" && src instanceof HTMLVideoElement) {
    return { w: src.videoWidth, h: src.videoHeight };
  }
  if (typeof HTMLImageElement !== "undefined" && src instanceof HTMLImageElement) {
    return { w: src.naturalWidth, h: src.naturalHeight };
  }
  return { w: (src as ImageBitmap).width, h: (src as ImageBitmap).height };
}

const HIST_BINS = 64;

export class PortraitSource implements Source {
  readonly id: string;
  enabled = true;

  private provider: FrameProvider;
  private o: Required<PortraitSourceOptions>;

  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private lum = new Float32Array(0);
  private sat = new Float32Array(0);
  private inside = new Uint8Array(0);
  private blur = new Float32Array(0);
  private blurTmp = new Float32Array(0);
  private tone = new Float32Array(0);
  private maskBuf = new Float32Array(0);
  private bgRow = new Float32Array(0);
  private prevLum = new Float32Array(0);
  private motion = new Float32Array(0);
  private motionPrimed = false;
  private hist = new Int32Array(HIST_BINS);
  private w = 0;
  private h = 0;

  /**
   * Skip the analysis when the video has not produced a new frame.
   *
   * The field runs at display rate; the footage is 24fps. Better than half of
   * every second was spent pulling a frame off the decoder and re-deriving
   * luminance, saturation, blur, mask and histogram for an image identical to
   * the one already analysed — measured at up to 283ms in a single step.
   *
   * `requestVideoFrameCallback` says exactly when a new frame exists. When it
   * has not, the cached tone and mask are written straight out, so the field
   * still refreshes every frame (memory and labels keep moving) while the
   * expensive part happens only 24 times a second.
   */
  private frameSeq = 0;
  private lastSeq = -1;
  private trackedEl: HTMLVideoElement | null = null;
  /** No requestVideoFrameCallback here: never skip, correctness over speed. */
  private noFrameCallback = false;
  private dirty = true;
  private lo = 0;
  private hi = 1;
  private bx0 = 0;
  private bx1 = 0;
  private by0 = 0;
  private by1 = 0;

  constructor(id: string, src: FrameProvider, opts: PortraitSourceOptions = {}) {
    this.id = id;
    this.provider = src;
    this.o = {
      polarity: opts.polarity ?? "positive",
      gamma: opts.gamma ?? 0.9,
      localContrast: opts.localContrast ?? 0.35,
      contrastRadius: opts.contrastRadius ?? 3,
      edgeBoost: opts.edgeBoost ?? 0,
      isolate: opts.isolate ?? true,
      autoLevels: opts.autoLevels ?? true,
      maskThreshold: opts.maskThreshold ?? 0.05,
      maskSoftness: opts.maskSoftness ?? 0.08,
      fillHoles: opts.fillHoles ?? true,
      subjectFloor: opts.subjectFloor ?? 0.1,
      gain: opts.gain ?? 1,
      fit: opts.fit ?? "contain",
      zoom: opts.zoom ?? 1,
      fx: opts.fx ?? 0.5,
      fy: opts.fy ?? 0.5,
      motionWeight: opts.motionWeight ?? 0,
      motionGain: opts.motionGain ?? 6,
      motionDecay: opts.motionDecay ?? 0.92,
    };
  }

  configure(opts: PortraitSourceOptions): void {
    Object.assign(this.o, opts);
    this.dirty = true;   // shaping changed: the cached analysis is stale
  }

  /** Follow the decoder so we know when a genuinely new frame has arrived. */
  private track(src: FrameSource): void {
    if (typeof HTMLVideoElement === "undefined" || !(src instanceof HTMLVideoElement)) {
      this.noFrameCallback = true;
      return;
    }
    if (this.trackedEl === src) return;
    this.trackedEl = src;
    const v = src as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
    };
    if (typeof v.requestVideoFrameCallback !== "function") {
      this.noFrameCallback = true;
      return;
    }
    this.noFrameCallback = false;
    const step = () => {
      this.frameSeq++;
      v.requestVideoFrameCallback!(step);
    };
    v.requestVideoFrameCallback(step);
  }

  private resolve(): FrameSource | null {
    const s = typeof this.provider === "function" ? this.provider() : this.provider;
    return s ?? null;
  }

  private ensure(cols: number, rows: number): boolean {
    if (this.canvas && this.w === cols && this.h === rows) return true;
    this.dirty = true;
    if (typeof document === "undefined") return false;
    this.canvas = this.canvas ?? document.createElement("canvas");
    this.canvas.width = cols;
    this.canvas.height = rows;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    if (!this.ctx) return false;
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = "high";
    const n = cols * rows;
    this.lum = new Float32Array(n);
    this.sat = new Float32Array(n);
    this.inside = new Uint8Array(n);
    this.blur = new Float32Array(n);
    this.blurTmp = new Float32Array(n);
    this.tone = new Float32Array(n);
    this.maskBuf = new Float32Array(n);
    this.bgRow = new Float32Array(rows);
    this.prevLum = new Float32Array(n);
    this.motion = new Float32Array(n);
    this.motionPrimed = false;
    this.w = cols;
    this.h = rows;
    return true;
  }

  /** Separable box blur into `blur`, using `blurTmp` as the horizontal pass. */
  private boxBlur(cols: number, rows: number, R: number): void {
    const { lum, blur, blurTmp } = this;
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const c0 = c - R < 0 ? 0 : c - R;
        const c1 = c + R > cols - 1 ? cols - 1 : c + R;
        let s = 0;
        for (let cc = c0; cc <= c1; cc++) s += lum[off + cc];
        blurTmp[off + c] = s / (c1 - c0 + 1);
      }
    }
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) {
        const r0 = r - R < 0 ? 0 : r - R;
        const r1 = r + R > rows - 1 ? rows - 1 : r + R;
        let s = 0;
        for (let rr = r0; rr <= r1; rr++) s += blurTmp[rr * cols + c];
        blur[r * cols + c] = s / (r1 - r0 + 1);
      }
    }
  }

  write(field: Field, ctx: SourceContext): void {
    if (!this.enabled) return;
    const src = this.resolve();
    if (!src || !isReady(src)) return;

    const { cols, rows } = field;
    if (!this.ensure(cols, rows) || !this.ctx) return;

    this.track(src);
    // Re-derive only when the decoder has actually advanced — unless the
    // caller drives the frames, in which case it already knows.
    const recompute = ctx.fresh === true
      || this.dirty || this.noFrameCallback || this.frameSeq !== this.lastSeq;

    if (recompute) {
    const { w: sw, h: sh } = sizeOf(src);
    if (!sw || !sh) return;

    // Cells are ~1:2, so the drawing surface is anisotropic. Correcting here
    // is what stops every face coming out squashed.
    const cellAspect = ctx.grid.cellW / ctx.grid.cellH;
    const { dx, dy, dw, dh } = placeFrame(
      cols, rows, sw, sh, cellAspect,
      this.o.fit, this.o.zoom, this.o.fx, this.o.fy
    );

    this.ctx.clearRect(0, 0, cols, rows);
    try {
      this.ctx.drawImage(src as CanvasImageSource, dx, dy, dw, dh);
    } catch {
      return;
    }

    // The drawn rectangle in whole cells. Everything outside is transparent
    // canvas and must never be sampled, shaded, or used as background.
    const x0 = Math.max(0, Math.ceil(dx));
    const x1 = Math.min(cols, Math.floor(dx + dw));
    const y0 = Math.max(0, Math.ceil(dy));
    const y1 = Math.min(rows, Math.floor(dy + dh));
    if (x1 - x0 < 2 || y1 - y0 < 2) return;
    this.bx0 = x0; this.bx1 = x1; this.by0 = y0; this.by1 = y1;

    const data = this.ctx.getImageData(0, 0, cols, rows).data;
    const { lum, sat, inside, blur, tone, maskBuf, bgRow, hist } = this;

    // Perceptual luminance, plus saturation — a grey backdrop is desaturated
    // while skin is not, which separates a lit face from a lit wall far more
    // reliably than brightness alone.
    lum.fill(0);
    inside.fill(0);
    for (let r = y0; r < y1; r++) {
      const off = r * cols;
      for (let c = x0; c < x1; c++) {
        const i = off + c;
        const p = i * 4;
        if (data[p + 3] < 8) continue;          // transparent: not image
        const R = data[p] / 255, G = data[p + 1] / 255, B = data[p + 2] / 255;
        lum[i] = 0.2126 * R + 0.7152 * G + 0.0722 * B;
        const mx = R > G ? (R > B ? R : B) : G > B ? G : B;
        const mn = R < G ? (R < B ? R : B) : G < B ? G : B;
        sat[i] = mx > 0 ? (mx - mn) / mx : 0;
        inside[i] = 1;
      }
    }

    // --- motion energy ------------------------------------------------------
    if (this.o.motionWeight > 0) {
      const { prevLum, motion } = this;
      const g = this.o.motionGain;
      const dec = this.o.motionDecay;
      if (!this.motionPrimed) {
        // Start fully "moving" so the first frame looks normal; the static
        // parts then settle out over the next half-second on their own.
        motion.fill(1);
        prevLum.set(lum);
        this.motionPrimed = true;
      } else {
        for (let i = 0; i < lum.length; i++) {
          const d = Math.abs(lum[i] - prevLum[i]) * g;
          const faded = motion[i] * dec;
          motion[i] = d > faded ? (d > 1 ? 1 : d) : faded;
          prevLum[i] = lum[i];
        }
      }
    }

    // Per-row ground estimate from the outer margins OF THE IMAGE. The subject
    // is central, so the margins are background; a median of a few cells each
    // side tracks a vertical gradient without touching the person.
    const span = x1 - x0;
    const margin = Math.max(2, Math.floor(span * 0.06));
    const tmp: number[] = [];
    let lastGround = 0.5;
    for (let r = 0; r < rows; r++) {
      if (r < y0 || r >= y1) { bgRow[r] = lastGround; continue; }
      tmp.length = 0;
      const off = r * cols;
      for (let c = x0; c < x0 + margin && c < x1; c++) if (inside[off + c]) tmp.push(lum[off + c]);
      for (let c = Math.max(x0, x1 - margin); c < x1; c++) if (inside[off + c]) tmp.push(lum[off + c]);
      if (tmp.length === 0) { bgRow[r] = lastGround; continue; }
      tmp.sort((a, b) => a - b);
      lastGround = tmp[tmp.length >> 1];
      bgRow[r] = lastGround;
    }

    // Reject rows whose margins are not actually background.
    //
    // Shoulders reach the sides of the frame, so near the bottom the margin
    // samples the shirt and the row's "ground" becomes the subject itself.
    // Every real background cell in that row then reads as far from ground and
    // is admitted as subject, which put stray dense glyphs along the lower
    // edge and a plinth under the figure.
    //
    // The backdrop is one wall, so its luminance is consistent down the frame:
    // rows that disagree with the frame's own median by a wide margin are the
    // contaminated ones, and the median is a better estimate for them than
    // their own margins are.
    tmp.length = 0;
    for (let r = y0; r < y1; r++) tmp.push(bgRow[r]);
    tmp.sort((a, b) => a - b);
    const globalGround = tmp[tmp.length >> 1] ?? 0.5;
    for (let r = y0; r < y1; r++) {
      if (Math.abs(bgRow[r] - globalGround) > 0.16) bgRow[r] = globalGround;
    }
    for (let r = y0; r < y1; r++) if (r < y0 + 1 || r >= y1 - 1) bgRow[r] = globalGround;

    const {
      polarity, gamma, localContrast, contrastRadius, edgeBoost, isolate,
      autoLevels, maskThreshold, maskSoftness, fillHoles, subjectFloor, gain,
    } = this.o;

    if (localContrast > 0) this.boxBlur(cols, rows, Math.max(1, contrastRadius | 0));

    const positive = polarity === "positive";

    // --- pass 1: mask and shaped tone --------------------------------------
    maskBuf.fill(0);
    tone.fill(0);
    for (let r = y0; r < y1; r++) {
      const off = r * cols;
      const ground = bgRow[r];
      for (let c = x0; c < x1; c++) {
        const i = off + c;
        if (!inside[i]) continue;
        const L = lum[i];

        // subject membership: distance from the modelled ground, in luminance
        // and in saturation. Absolute, so a bright forehead and dark hair are
        // both subject even though they sit on opposite sides of the ground.
        const d = Math.max(Math.abs(L - ground), sat[i] * 0.8);
        let m = (d - maskThreshold) / Math.max(1e-4, maskSoftness);
        maskBuf[i] = m < 0 ? 0 : m > 1 ? 1 : m;

        let t = positive ? L : 1 - L;

        // Local contrast: push each cell away from its neighbourhood mean.
        // This is what keeps an evenly-lit face from flattening into one ramp
        // step, and it is why the eyes and mouth survive.
        if (localContrast > 0) {
          const detail = L - blur[i];
          t += (positive ? detail : -detail) * localContrast * 2.2;
        }

        if (edgeBoost > 0) {
          const l = c > x0 ? lum[i - 1] : L;
          const rr = c < x1 - 1 ? lum[i + 1] : L;
          const u = r > y0 ? lum[i - cols] : L;
          const dn = r < y1 - 1 ? lum[i + cols] : L;
          const gx = rr - l, gy = dn - u;
          t += Math.min(1, Math.sqrt(gx * gx + gy * gy) * 1.8) * edgeBoost;
        }

        tone[i] = t < 0 ? 0 : t > 1 ? 1 : t;
      }
    }

    // --- mask hole closing --------------------------------------------------
    if (isolate && fillHoles) {
      for (let r = y0; r < y1; r++) {
        const off = r * cols;
        let first = -1, last = -1;
        for (let c = x0; c < x1; c++) {
          if (maskBuf[off + c] > 0.55) { if (first < 0) first = c; last = c; }
        }
        if (first < 0 || last - first < 2) continue;
        for (let c = first; c <= last; c++) {
          if (maskBuf[off + c] < 0.9) maskBuf[off + c] = 0.9;
        }
      }
    }

    // --- auto-levels over subject cells only --------------------------------
    let lo = 0, hi = 1;
    if (autoLevels) {
      hist.fill(0);
      let n = 0;
      for (let r = y0; r < y1; r++) {
        const off = r * cols;
        for (let c = x0; c < x1; c++) {
          const i = off + c;
          if (!inside[i]) continue;
          if (isolate && maskBuf[i] <= 0.5) continue;
          hist[Math.min(HIST_BINS - 1, (tone[i] * HIST_BINS) | 0)]++;
          n++;
        }
      }
      if (n > 32) {
        const loCount = n * 0.02, hiCount = n * 0.98;
        let acc = 0, loBin = 0, hiBin = HIST_BINS - 1;
        for (let b = 0; b < HIST_BINS; b++) {
          acc += hist[b];
          if (acc >= loCount) { loBin = b; break; }
        }
        acc = 0;
        for (let b = 0; b < HIST_BINS; b++) {
          acc += hist[b];
          if (acc >= hiCount) { hiBin = b; break; }
        }
        lo = loBin / HIST_BINS;
        hi = (hiBin + 1) / HIST_BINS;
        if (hi - lo < 0.08) { lo = 0; hi = 1; }   // degenerate: leave alone
      }
    }
    this.lo = lo;
    this.hi = hi;
    this.lastSeq = this.frameSeq;
    this.dirty = false;
    }   // end recompute

    // --- pass 2: write ------------------------------------------------------
    //
    // Always runs, even on a repeated video frame: `beginFrame` clears the
    // per-frame buffers, so the field would otherwise blink out between decoded
    // frames. Only the analysis above is skipped.
    const { inside, maskBuf, tone } = this;
    const { isolate, gamma, gain, subjectFloor, motionWeight } = this.o;
    const x0 = this.bx0, x1 = this.bx1, y0 = this.by0, y1 = this.by1;
    if (x1 - x0 < 2 || y1 - y0 < 2) return;
    const invRange = 1 / Math.max(1e-4, this.hi - this.lo);
    const lo = this.lo;

    for (let r = y0; r < y1; r++) {
      const off = r * cols;
      for (let c = x0; c < x1; c++) {
        const i = off + c;
        if (!inside[i]) continue;
        const m = maskBuf[i];
        if (isolate && m <= 0) continue;

        let t = (tone[i] - lo) * invRange;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        t = Math.pow(t, gamma) * gain;

        if (motionWeight > 0) {
          const mv = this.motion[i];
          t *= 1 - motionWeight + motionWeight * (mv > 1 ? 1 : mv);
        }

        if (isolate) {
          // Lift so a black shirt still reads as a body rather than a hole,
          // then fade by membership so the mask edge is soft, not cut out.
          t = subjectFloor + t * (1 - subjectFloor);
          t *= m;
        }

        if (t <= 0.002) continue;
        const v = t > 1 ? 1 : t;
        field.appearance[i] = v;
        field.mask[i] = m;
        if (v > field.current[i]) field.current[i] = v;
      }
    }
  }

  dispose(): void {
    this.canvas = null;
    this.ctx = null;
    this.lum = this.sat = this.blur = this.blurTmp = new Float32Array(0);
    this.tone = this.maskBuf = this.bgRow = new Float32Array(0);
    this.prevLum = this.motion = new Float32Array(0);
    this.inside = new Uint8Array(0);
    this.w = this.h = 0;
  }
}
