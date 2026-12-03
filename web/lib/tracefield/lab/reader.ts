import type { Field } from "../field";
import { frameOf } from "../sources/shared-frame";
import type { Source, SourceContext } from "../sources/types";
import { placeFrame } from "../grid";

/**
 * One readback per frame, shared by every source in the field.
 *
 * The existing MediaSource and PortraitSource each own a private canvas and
 * each do their own drawImage + getImageData. That is correct when one source
 * owns a field, and wrong here: the new families all want the same luminance
 * at the same cell resolution, and paying a full canvas readback per source
 * would multiply the only genuinely expensive operation in the loop by the
 * number of studies on screen.
 *
 * So the reader is registered as the FIRST source in the field and every other
 * lab source holds a reference to it. It writes nothing into the field itself.
 * It is a sensor, not a treatment.
 *
 * WHAT IT DERIVES
 * ---------------
 *   lum      Rec.709 luminance per cell, 0..1
 *   prev     the previous DECODED frame's luminance (not the previous rAF)
 *   delta    |lum - prev| for this decode step, raw, undecayed
 *   motion   delta held with a decay, so a subject who pauses does not vanish
 *
 * `delta` and `motion` are different quantities and both are needed. DIFFERENCE
 * wants the raw event so it can author its own decay; FLOW and BLOB want the
 * held version so a body stays coherent between footfalls.
 *
 * FRAME PACING
 * ------------
 * Footage is 24-25fps, the field runs at display rate. Re-deriving luminance
 * for an image already analysed is pure waste, and worse, it corrupts the
 * temporal signal: `delta` between two identical decoded frames is zero, so
 * every other rAF would report "nothing moved" and motion would strobe.
 * requestVideoFrameCallback tells us when a genuinely new frame exists;
 * everything temporal advances only then.
 */

/**
 * Minimum clock advance that may indicate a new decoded frame.
 *
 * Deliberately shorter than a real frame interval: it is a cheap first filter
 * only, and the duplicate rejection below is what actually decides. Erring
 * short costs one extra readback; erring long drops real frames.
 */
const MIN_FRAME_STEP = 1 / 40;

type FrameSource = HTMLVideoElement | HTMLImageElement | HTMLCanvasElement | ImageBitmap;
type FrameProvider = FrameSource | (() => FrameSource | null | undefined);

export interface FrameReaderOptions {
  fit?: "cover" | "contain";
  zoom?: number;
  fx?: number;
  fy?: number;
  /** Scales raw inter-frame difference into 0..1 before clamping. */
  motionGain?: number;
  /** Per-decoded-frame decay of held motion. 0.86 ~= 0.4s at 24fps. */
  motionDecay?: number;
}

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

export class FrameReader implements Source {
  readonly id: string;
  enabled = true;

  /**
   * Cell-resolution luminance, 0..1. Zero outside the drawn rectangle.
   *
   * `lum` and `prev` are SWAPPED, never copied. The first version wrote the
   * new frame into `lum` and then assigned `prev[i] = lum[i]` in the same
   * pass, so by the time any consumer ran, `prev` was identical to `lum` and
   * every gradient taken against it was exactly zero. Optical flow returned a
   * null vector field and the entire FLOW family rendered black — a bug that
   * looks precisely like an effect that does not work.
   *
   * Consumers must therefore read `rd.lum` / `rd.prev` fresh each frame and
   * never cache the arrays across frames.
   */
  lum = new Float32Array(0);
  /** Luminance at the previous decoded frame. */
  prev = new Float32Array(0);
  /** Raw |lum - prev| for the latest decode, gained and clamped. */
  delta = new Float32Array(0);
  /** Decayed motion memory. */
  motion = new Float32Array(0);
  /**
   * Change with the camera taken out: the frame's overall shift is found and
   * removed, then a cell counts only by how far its value is from the nearest
   * matching value around it a frame ago. A hand-held shot moves every
   * textured cell by a cell or two; a person walking replaces what was there.
   * `delta` cannot tell those apart. This can, roughly.
   */
  still = new Float32Array(0);
  readonly stillHist = new Int32Array(64);
  stillCount = 0;
  /** 1 where the drawn image covers this cell. */
  inside = new Uint8Array(0);

  cols = 0;
  rows = 0;
  /** Drawn rectangle in whole cells. Nothing outside is valid. */
  x0 = 0; x1 = 0; y0 = 0; y1 = 0;
  /** Increments once per DECODED frame. Sources key their temporal work on it. */
  tick = 0;
  /** True on the rAF where `tick` just advanced. */
  advanced = false;
  /** False until the first successful readback. */
  primed = false;

  /**
   * AMBIENT CHANGE — the 60th percentile of `delta` over the drawn image.
   *
   * A hand-held camera moves the whole scene, so on this footage every cell
   * has a large inter-frame difference and any absolute threshold admits the
   * entire frame. The first version of BLOB did exactly that: one component
   * covering the whole crossing, which the machine then confidently reported
   * as a single body.
   *
   * The fix is not to smooth or stabilise, it is to ask a better question.
   * Not "did this cell change" but "did this cell change MORE than the scene
   * changed". Consumers raise their own gate by `ambient`, so on a locked-off
   * camera the term is near zero and nothing is lost, and on a moving camera
   * the bar rises to meet the motion. The machine's sensitivity becomes a
   * function of how much it can trust its own frame of reference.
   */
  ambient = 0;
  /** The same quantity, held with the motion decay. */
  ambientMotion = 0;
  /**
   * Histogram of `delta` over the drawn image, 64 bins across 0..1, with the
   * count. Exposed so a consumer can ask for any percentile it likes rather
   * than being stuck with the one this class happened to pick.
   */
  readonly deltaHist = new Int32Array(64);
  deltaCount = 0;

  private provider: FrameProvider;
  private o: Required<FrameReaderOptions>;
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private frameSeq = 0;
  private lastSeq = -1;
  private tracked: HTMLVideoElement | null = null;
  private noFrameCallback = false;
  private lastTime = -1;

  constructor(id: string, src: FrameProvider, opts: FrameReaderOptions = {}) {
    this.id = id;
    this.provider = src;
    this.o = {
      fit: opts.fit ?? "cover",
      zoom: opts.zoom ?? 1,
      fx: opts.fx ?? 0.5,
      fy: opts.fy ?? 0.5,
      motionGain: opts.motionGain ?? 7,
      motionDecay: opts.motionDecay ?? 0.86,
    };
  }

  private resolve(): FrameSource | null {
    const s = typeof this.provider === "function" ? this.provider() : this.provider;
    return s ?? null;
  }

  private track(src: FrameSource): void {
    if (typeof HTMLVideoElement === "undefined" || !(src instanceof HTMLVideoElement)) {
      this.noFrameCallback = true;
      return;
    }
    if (this.tracked === src) return;
    this.tracked = src;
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

  private ensure(cols: number, rows: number): boolean {
    if (this.canvas && this.cols === cols && this.rows === rows) return true;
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
    this.prev = new Float32Array(n);
    this.delta = new Float32Array(n);
    this.motion = new Float32Array(n);
    this.still = new Float32Array(n);
    this.inside = new Uint8Array(n);
    this.cols = cols;
    this.rows = rows;
    this.primed = false;
    return true;
  }

  write(_field: Field, ctx: SourceContext): void {
    this.advanced = false;
    if (!this.enabled) return;
    const src = this.resolve();
    if (!src || !isReady(src)) return;

    const cols = ctx.grid.cols;
    const rows = ctx.grid.rows;
    if (!this.ensure(cols, rows) || !this.ctx) return;

    this.track(src);

    // Freshness has TWO detectors and needs both.
    //
    // requestVideoFrameCallback is exact, and it is the right primary signal.
    // It is also specified to fire only while the video is actually being
    // composited: in a hidden document — a background tab, or an automated
    // browser pane — it never fires at all, and a reader that trusts it alone
    // silently analyses frame one forever. Everything temporal then reads zero
    // and every motion-derived treatment renders black, which looks exactly
    // like a broken effect rather than a starved callback.
    //
    // So a decoded frame is also inferred from the clock advancing by more
    // than half a frame interval. That threshold matters: at display rate
    // currentTime creeps forward every rAF while the DECODED frame is
    // unchanged, and treating those as new frames would report zero motion on
    // two out of three ticks and make the decay rate depend on the refresh.
    const t = this.currentTimeOf(src);
    const clockAdvanced = t >= 0 && (this.lastTime < 0 || t - this.lastTime >= MIN_FRAME_STEP || t < this.lastTime);
    // When the caller drives the frames it knows; otherwise infer.
    const fresh = ctx.fresh === true
      || !this.primed || this.noFrameCallback || this.frameSeq !== this.lastSeq || clockAdvanced;
    if (!fresh) return;

    // Draw from the shared copy of the frame, not the video itself.
    const img = typeof HTMLVideoElement !== "undefined" && src instanceof HTMLVideoElement ? frameOf(src) : src;
    const { w: sw, h: sh } = sizeOf(img);
    if (!sw || !sh) return;

    const cellAspect = ctx.grid.cellW / ctx.grid.cellH;
    const { dx, dy, dw, dh } = placeFrame(
      cols, rows, sw, sh, cellAspect, this.o.fit, this.o.zoom, this.o.fx, this.o.fy
    );

    this.ctx.clearRect(0, 0, cols, rows);
    try {
      this.ctx.drawImage(img as CanvasImageSource, dx, dy, dw, dh);
    } catch {
      return;
    }

    this.x0 = Math.max(0, Math.ceil(dx));
    this.x1 = Math.min(cols, Math.floor(dx + dw));
    this.y0 = Math.max(0, Math.ceil(dy));
    this.y1 = Math.min(rows, Math.floor(dy + dh));
    if (this.x1 - this.x0 < 2 || this.y1 - this.y0 < 2) return;

    const data = this.ctx.getImageData(0, 0, cols, rows).data;
    const { delta, motion, inside } = this;
    const gain = this.o.motionGain;
    const dec = this.o.motionDecay;
    const first = !this.primed;

    // Decode into the buffer holding the OLDEST frame, then swap. `next` is
    // the incoming frame and `this.lum` is still the previous one until the
    // swap at the end of this block.
    const next = this.prev;
    next.fill(0);
    inside.fill(0);
    for (let r = this.y0; r < this.y1; r++) {
      const off = r * cols;
      for (let c = this.x0; c < this.x1; c++) {
        const i = off + c;
        const p = i * 4;
        if (data[p + 3] < 8) continue;
        next[i] = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) / 65280;
        inside[i] = 1;
      }
    }
    const lum = next;
    const prev = this.lum;

    if (first) {
      // Nothing has moved yet and pretending otherwise would flash the whole
      // frame on the first tick. Start from rest and let motion accumulate.
      prev.set(next);
      delta.fill(0);
      motion.fill(0);
      this.still.fill(0);
      this.ambient = 0;
      this.ambientMotion = 0;
      this.primed = true;
    } else {
      // DUPLICATE REJECTION.
      //
      // The clock-based detector above fires a little faster than the footage
      // decodes, so some ticks carry an image identical to the last one. Those
      // are not frames. Accepting them writes a zero difference into every
      // temporal signal, and any treatment that reads the difference DIRECTLY
      // — optical flow reads `lum - prev` — collapses to nothing on those
      // ticks and strobes. Measure the change first, and if there is none,
      // leave every buffer exactly as it was and do not call this a frame.
      let total = 0;
      for (let i = 0; i < lum.length; i++) {
        if (inside[i]) total += Math.abs(lum[i] - prev[i]);
      }
      if (total / Math.max(1, this.insideCount(inside)) < 1e-4) return;

      const hist = this.deltaHist;
      hist.fill(0);
      let n = 0;
      for (let i = 0; i < lum.length; i++) {
        let d = Math.abs(lum[i] - prev[i]) * gain;
        if (d > 1) d = 1;
        delta[i] = d;
        const faded = motion[i] * dec;
        motion[i] = d > faded ? d : faded;
        if (inside[i]) { hist[(d * 63) | 0]++; n++; }
      }
      this.deltaCount = n;
      this.compensate(lum, prev, inside, gain);
      this.ambient = n > 32 ? this.percentile(0.6) : 0;
      const fadedA = this.ambientMotion * dec;
      this.ambientMotion = this.ambient > fadedA ? this.ambient : fadedA;
    }

    // Publish the new frame and demote the old one. Nothing is copied.
    this.lum = next;
    this.prev = prev;

    this.lastSeq = this.frameSeq;
    this.lastTime = this.currentTimeOf(src);
    this.tick++;
    this.advanced = true;
  }

  /**
   * Value of `delta` at a given percentile of the drawn image, 0..1.
   *
   * The interesting threshold is rarely a constant. "Keep the strongest tenth
   * of the change in this frame" holds its meaning across a tripod shot, a
   * hand-held shot and a hard cut; "keep everything above 0.2" does not, and
   * picking a constant is how a treatment ends up empty on one clip and solid
   * white on the next.
   */
  percentile(p: number): number {
    const n = this.deltaCount;
    if (n <= 0) return 0;
    const target = n * p;
    let acc = 0;
    for (let bin = 0; bin < 64; bin++) {
      acc += this.deltaHist[bin];
      if (acc >= target) return bin / 63;
    }
    return 1;
  }

  /** As `percentile`, over `still`. */
  stillPercentile(p: number): number {
    const n = this.stillCount;
    if (n === 0) return 0;
    const target = n * p;
    let acc = 0;
    for (let bin = 0; bin < 64; bin++) {
      acc += this.stillHist[bin];
      if (acc >= target) return bin / 63;
    }
    return 1;
  }

  private compensate(lum: Float32Array, prev: Float32Array, inside: Uint8Array, gain: number) {
    const { cols, rows, still } = this;
    // The camera's shift: the whole-cell offset that best lines the frames up.
    const R = 3;
    let bx = 0, by = 0, best = Infinity;
    for (let sy = -R; sy <= R; sy++) {
      for (let sx = -R; sx <= R; sx++) {
        let sum = 0, n = 0;
        for (let r = R; r < rows - R; r += 2) {
          for (let c = R; c < cols - R; c += 2) {
            const i = r * cols + c;
            const j = i - sy * cols - sx;
            if (!inside[i] || !inside[j]) continue;
            sum += Math.abs(lum[i] - prev[j]);
            n++;
          }
        }
        const m = n ? sum / n : Infinity;
        if (m < best) { best = m; bx = sx; by = sy; }
      }
    }
    const hist = this.stillHist;
    hist.fill(0);
    let n = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        if (!inside[i]) { still[i] = 0; continue; }
        const v = lum[i];
        let d = 1;
        // The nearest match around where this cell was, after the shift.
        for (let dy = -1; dy <= 1; dy++) {
          const rr = r - by + dy;
          if (rr < 0 || rr >= rows) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const cc = c - bx + dx;
            if (cc < 0 || cc >= cols) continue;
            const j = rr * cols + cc;
            if (!inside[j]) continue;                 // off the image: no data
            const e = Math.abs(v - prev[j]);
            if (e < d) d = e;
          }
        }
        // Nothing to compare with (shifted off the image): no claim of change.
        if (d === 1) d = 0;
        d *= gain;
        if (d > 1) d = 1;
        still[i] = d;
        hist[(d * 63) | 0]++;
        n++;
      }
    }
    this.stillCount = n;
  }

  private insideCount(inside: Uint8Array): number {
    let n = 0;
    for (let i = 0; i < inside.length; i++) n += inside[i];
    return n;
  }

  private currentTimeOf(src: FrameSource): number {
    if (typeof HTMLVideoElement !== "undefined" && src instanceof HTMLVideoElement) {
      return src.currentTime;
    }
    return -1;
  }

  index(col: number, row: number): number {
    return row * this.cols + col;
  }

  dispose(): void {
    this.canvas = null;
    this.ctx = null;
    this.lum = this.prev = this.delta = this.motion = new Float32Array(0);
    this.inside = new Uint8Array(0);
    this.cols = this.rows = 0;
    this.primed = false;
    this.lastTime = -1;
  }
}
