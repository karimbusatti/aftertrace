/**
 * WHO IS WHERE.
 *
 * On the street the people were found and linked beforehand, frame by frame.
 * On a visitor's own picture it is done here, from the outline alone: every
 * separate shape is somebody, and keeps its number for as long as it can be
 * matched to the shape before. A number says nothing about who.
 */
import { LOOKS_AT, type Face } from "./faces";

export interface Seen { id: number; x: number; y: number; w: number; h: number; left: number }

export interface Track { at: number; box: number[] }
export class Street {
  constructor(readonly fps: number, readonly frames: number, readonly tracks: Track[], readonly codec: string, readonly sizes: number[], readonly keys: number[]) {}
  static async load(url: string): Promise<Street> {
    const r = await fetch(url); if (!r.ok) throw new Error("the street's tracks did not load");
    const j = (await r.json()) as Street;
    return new Street(j.fps, j.frames, j.tracks, j.codec, j.sizes, j.keys);
  }
  at(time: number): Seen[] {
    const f = time * this.fps, out: Seen[] = [];
    this.tracks.forEach((t, id) => {
      const k = (f - t.at) / 2, n = t.box.length / 4 - 1; if (k < 0 || k > n) return;
      const i = Math.min(n, Math.floor(k)), j = Math.min(n, i + 1), u = k - i, v = (c: number) => (t.box[i * 4 + c] * (1 - u) + t.box[j * 4 + c] * u) / 1000;
      out.push({ id: id + 1, x: v(0), y: v(1), w: v(2), h: v(3), left: ((n - k) * 2) / this.fps });
    });
    return out;
  }
}

/** Whether there is a face, asked a few times a second. The answer is where, never whose. */
export class FaceWatch {
  state: "loading" | "ready" | "failed" = "loading";
  private worker: Worker; private c: CanvasRenderingContext2D; private busy = false; private last = -1; private seen = -9; private best: Face | null = null;
  constructor() {
    const cv = document.createElement("canvas"); cv.width = cv.height = LOOKS_AT; this.c = cv.getContext("2d", { willReadFrequently: true })!;
    this.worker = new Worker(new URL("./face.worker.ts", import.meta.url)); this.worker.onerror = () => { this.state = "failed"; };
    this.worker.onmessage = (e: MessageEvent<"ready" | "failed" | Face[]>) => {
      if (typeof e.data === "string") { this.state = e.data; return; }
      this.busy = false; const [f] = e.data; if (!f) return;
      // From the square it looked at back to the picture, and a little steadier than it says.
      const [w, h, x, y] = this.fit, n: Face = { x: (f.x - x) / w, y: (f.y - y) / h, w: f.w / w, h: f.h / h, sure: f.sure }, o = this.last - this.seen < 0.6 ? this.best : null, k = o ? 0.6 : 1;
      this.best = o ? { x: o.x + (n.x - o.x) * k, y: o.y + (n.y - o.y) * k, w: o.w + (n.w - o.w) * k, h: o.h + (n.h - o.h) * k, sure: n.sure } : n; this.seen = this.last;
    };
  }
  private fit = [1, 1, 0, 0];
  push(v: HTMLVideoElement, time: number): void {
    if (this.busy || this.state !== "ready" || v.readyState < 2 || time - this.last < 0.2) return;
    this.busy = true; this.last = time; const most = Math.max(v.videoWidth, v.videoHeight), w = v.videoWidth / most, h = v.videoHeight / most; this.fit = [w, h, (1 - w) / 2, (1 - h) / 2];
    this.c.fillStyle = "#000"; this.c.fillRect(0, 0, LOOKS_AT, LOOKS_AT); this.c.drawImage(v, this.fit[2] * LOOKS_AT, this.fit[3] * LOOKS_AT, w * LOOKS_AT, h * LOOKS_AT);
    const { data } = this.c.getImageData(0, 0, LOOKS_AT, LOOKS_AT); this.worker.postMessage(data, [data.buffer]);
  }
  /** The face there is now, if there is one. */
  at(time: number): Face | null { return time - this.seen < 0.7 ? this.best : null; }
  close(): void { this.worker.terminate(); }
}

const S = 48;
/** What differs from how the picture usually looks. For when nobody is found. */
export class Movement {
  readonly canvas = document.createElement("canvas"); private c: CanvasRenderingContext2D; private usual: Float32Array | null = null; private last = -1;
  constructor() { this.canvas.width = this.canvas.height = S; this.c = this.canvas.getContext("2d", { willReadFrequently: true })!; }
  push(v: HTMLVideoElement, time: number): void {
    if (v.readyState < 2 || time - this.last < 0.1) return;
    this.last = time; this.c.drawImage(v, 0, 0, S, S);
    const im = this.c.getImageData(0, 0, S, S), d = im.data, first = !this.usual, u = (this.usual ??= new Float32Array(S * S));
    for (let i = 0; i < u.length; i++) {
      const y = d[i * 4] * 0.299 + d[i * 4 + 1] * 0.587 + d[i * 4 + 2] * 0.114, moved = first ? 0 : Math.abs(y - u[i]);
      u[i] = first ? y : u[i] + (y - u[i]) * 0.06; d[i * 4] = moved > 16 ? 255 : 0; d[i * 4 + 1] = d[i * 4 + 2] = 0;
    }
    this.c.putImageData(im, 0, 0);
  }
}

export class Shapes {
  private cv = document.createElement("canvas"); private c: CanvasRenderingContext2D;
  private list: Seen[] = []; private missed = new Map<number, number>(); private next = 1; private last = -1;
  constructor() { this.cv.width = this.cv.height = S; this.c = this.cv.getContext("2d", { willReadFrequently: true })!; }
  /** Time in seconds. Cheap, and done ten times a second at most. */
  at(mask: HTMLCanvasElement, time: number): Seen[] {
    if (time - this.last < 0.1 && time >= this.last) return this.list;
    this.last = time;
    this.c.drawImage(mask, 0, 0, S, S);
    const d = this.c.getImageData(0, 0, S, S).data, done = new Uint8Array(S * S), found: Omit<Seen, "id" | "left">[] = [];
    for (let s = 0; s < S * S; s++) {
      if (done[s] || d[s * 4] < 128) continue;
      let x0 = S, x1 = 0, y0 = S, y1 = 0, n = 0; const q = [s]; done[s] = 1;
      while (q.length) {
        const i = q.pop()!, x = i % S, y = (i / S) | 0; n++; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
        for (const [a, b] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) { const j = b * S + a; if (a >= 0 && b >= 0 && a < S && b < S && !done[j] && d[j * 4] >= 128) { done[j] = 1; q.push(j); } }
      }
      if (n > S * S * 0.012) found.push({ x: x0 / S, y: y0 / S, w: (x1 - x0 + 1) / S, h: (y1 - y0 + 1) / S });
    }
    const free = found.slice(0, 6), keep: Seen[] = [];
    for (const p of this.list) {
      const cx = p.x + p.w / 2, cy = p.y + p.h / 2; let best = -1, near = 0.28;
      free.forEach((f, i) => { const r = Math.hypot(f.x + f.w / 2 - cx, f.y + f.h / 2 - cy); if (r < near) { near = r; best = i; } });
      if (best >= 0) { const f = free.splice(best, 1)[0], k = 0.45; this.missed.delete(p.id); keep.push({ ...p, x: p.x + (f.x - p.x) * k, y: p.y + (f.y - p.y) * k, w: p.w + (f.w - p.w) * k, h: p.h + (f.h - p.h) * k }); }
      else { const m = (this.missed.get(p.id) ?? 0) + 1; if (m < 5) { this.missed.set(p.id, m); keep.push(p); } else this.missed.delete(p.id); }
    }
    for (const f of free) keep.push({ ...f, id: this.next++, left: 99 });
    return (this.list = keep);
  }
}
