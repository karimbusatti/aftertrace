/**
 * ONE READBACK PER FRAME, FOR EVERY LAYER.
 *
 * Every source that reads pixels draws the video into its own small canvas and
 * reads it back. Drawing a VIDEO is the expensive part: the decoded frame lives
 * on the GPU, and a canvas that is read from has to pull it across to the CPU
 * first. An effect with five layers paid that five times a frame, and on a
 * phone each one can stall the main thread — that was the source of frames
 * taking 50-250ms in BLOB and ECHO while the median was 2ms.
 *
 * So the video is drawn ONCE, when its time changes, into a modest CPU-side
 * copy, and every layer draws from that copy instead. Copying canvas to canvas
 * on the CPU costs almost nothing. 480px on the long side is several times the
 * resolution of the finest grid any layer reads at.
 */

const MAX_EDGE = 480;

interface Entry {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  time: number;
  w: number;
  h: number;
}

const cache = new WeakMap<HTMLVideoElement, Entry>();

/** The latest frame of `v`, as a canvas every reader can draw from cheaply. */
export function frameOf(v: HTMLVideoElement): HTMLCanvasElement | HTMLVideoElement {
  const vw = v.videoWidth, vh = v.videoHeight;
  if (!vw || !vh) return v;
  const s = Math.min(1, MAX_EDGE / Math.max(vw, vh));
  const w = Math.max(1, Math.round(vw * s)), h = Math.max(1, Math.round(vh * s));
  let e = cache.get(v);
  if (!e || e.w !== w || e.h !== h) {
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return v;
    e = { canvas, ctx, time: -1, w, h };
    cache.set(v, e);
  }
  // A live camera's currentTime advances continuously too, so this also
  // refreshes once per new moment of a stream.
  if (e.time !== v.currentTime) {
    try {
      e.ctx.drawImage(v, 0, 0, w, h);
      e.time = v.currentTime;
    } catch {
      return v;
    }
  }
  return e.canvas;
}
