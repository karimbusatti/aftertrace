/**
 * WHETHER THERE IS A FACE.
 *
 * MediaPipe's short-range face finder, run here step by step, so that nothing
 * else has to be loaded for it and no picture goes anywhere. It answers where
 * something looks like a face. It does not know whose.
 */
export interface Face { x: number; y: number; w: number; h: number; sure: number }
type Step = [kind: string, from: number, to: number, size: number[], a?: number, b?: number, c?: number, d?: number];
export const LOOKS_AT = 128;

const half = (h: number): number => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023; return e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024); };

export class Faces {
  private steps: Step[]; private n: Float32Array; private ends: { input: number; boxes: number; scores: number }; private made = new Map<number, Float32Array>(); private sizes = new Map<number, number[]>();
  /** Where each of the 896 answers is about, 0 to 1. */
  private about: [number, number][] = [];
  constructor(file: ArrayBuffer) {
    const len = new DataView(file).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(file, 4, len))) as { input: number; boxes: number; scores: number; steps: Step[] };
    this.steps = head.steps; this.ends = head; this.n = Float32Array.from(new Uint16Array(file, 4 + len), half);
    this.sizes.set(head.input, [LOOKS_AT, LOOKS_AT, 3]);
    for (const [side, each] of [[16, 2], [8, 6]]) for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) for (let k = 0; k < each; k++) this.about.push([(x + 0.5) / side, (y + 0.5) / side]);
  }

  /** A picture of 128 by 128, as numbers from -1 to 1. */
  find(input: Float32Array, least = 0.5): Face[] {
    const { made, sizes, n, ends } = this; made.set(ends.input, input);
    for (const [kind, from, to, size, a = 0, b = 0, c = 0, d = 0] of this.steps) {
      const x = made.get(from)!, [H, W, C] = sizes.get(from)!, total = size.reduce((p, v) => p * v, 1); sizes.set(to, size);
      if (kind === "same") { made.set(to, x); continue; }
      let o = made.get(to); if (!o || o === x) { o = new Float32Array(total); made.set(to, o); }
      const [h, w, m] = size;
      if (kind === "relu") for (let i = 0; i < total; i++) o[i] = x[i] > 0 ? x[i] : 0;
      else if (kind === "add") { const y = made.get(a)!; for (let i = 0; i < total; i++) o[i] = x[i] + y[i]; }
      else if (kind === "join") { o.set(x); o.set(made.get(a)!, x.length); }
      else if (kind === "pad") { o.fill(0); for (let i = 0, j = 0; i < x.length; i += C, j += m) for (let k = 0; k < C; k++) o[j + k] = x[i + k]; }
      else if (kind === "pool") { for (let y = 0; y < h; y++) for (let q = 0; q < w; q++) for (let k = 0; k < m; k++) { const i = (y * 2 * W + q * 2) * C + k; o[(y * w + q) * m + k] = Math.max(x[i], x[i + C], x[i + W * C], x[i + W * C + C]); } }
      else if (kind === "deep") {
        const top = Math.max(0, (h - 1) * b + a - H) >> 1, left = Math.max(0, (w - 1) * b + a - W) >> 1;
        for (let y = 0; y < h; y++) for (let q = 0; q < w; q++) {
          const at = (y * w + q) * m; for (let k = 0; k < m; k++) o[at + k] = n[d + k];
          for (let j = 0; j < a; j++) { const v = y * b + j - top; if (v < 0 || v >= H) continue; for (let i = 0; i < a; i++) { const u = q * b + i - left; if (u < 0 || u >= W) continue; const p = (v * W + u) * C, r = c + (j * a + i) * C; for (let k = 0; k < C; k++) o[at + k] += x[p + k] * n[r + k]; } }
        }
      } else if (a === 1) {
        const four = C - (C % 4);
        for (let p = 0, at = 0; p < x.length; p += C) for (let k = 0; k < m; k++, at++) {
          const r = c + k * C; let s = n[d + k], i = 0;
          for (; i < four; i += 4) s += x[p + i] * n[r + i] + x[p + i + 1] * n[r + i + 1] + x[p + i + 2] * n[r + i + 2] + x[p + i + 3] * n[r + i + 3];
          for (; i < C; i++) s += x[p + i] * n[r + i]; o[at] = s;
        }
      } else {
        const top = Math.max(0, (h - 1) * b + a - H) >> 1, left = Math.max(0, (w - 1) * b + a - W) >> 1;
        for (let y = 0; y < h; y++) for (let q = 0; q < w; q++) for (let k = 0; k < m; k++) {
          let s = n[d + k]; const r = c + k * a * a * C;
          for (let j = 0; j < a; j++) { const v = y * b + j - top; if (v < 0 || v >= H) continue; for (let i = 0; i < a; i++) { const u = q * b + i - left; if (u < 0 || u >= W) continue; const p = (v * W + u) * C, t = r + (j * a + i) * C; for (let e = 0; e < C; e++) s += x[p + e] * n[t + e]; } }
          o[(y * w + q) * m + k] = s;
        }
      }
    }
    const raw = made.get(ends.scores)!, box = made.get(ends.boxes)!, all: Face[] = [];
    this.about.forEach(([ax, ay], i) => {
      const sure = 1 / (1 + Math.exp(-Math.max(-100, Math.min(100, raw[i])))); if (sure < least) return;
      const w = box[i * 16 + 2] / LOOKS_AT, h = box[i * 16 + 3] / LOOKS_AT; all.push({ x: ax + box[i * 16] / LOOKS_AT - w / 2, y: ay + box[i * 16 + 1] / LOOKS_AT - h / 2, w, h, sure });
    });
    // The surest answer for each face, and none of the others about the same one.
    const kept: Face[] = [];
    for (const f of all.sort((p, q) => q.sure - p.sure)) {
      if (kept.length < 4 && kept.every((k) => { const i = Math.max(0, Math.min(f.x + f.w, k.x + k.w) - Math.max(f.x, k.x)) * Math.max(0, Math.min(f.y + f.h, k.y + k.h) - Math.max(f.y, k.y)); return i / (f.w * f.h + k.w * k.h - i) < 0.3; })) kept.push(f);
    }
    return kept;
  }
}
