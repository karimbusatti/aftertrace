/**
 * THE FORM.
 *
 * Everybody who crossed the street, as the paths they took. Time runs down
 * the page, so one strand is one person: where across, how far away, and as
 * thick as they were wide. Where the camera cut, everything is let go of and
 * the strands meet. The whole is wound round its own axis, and turns.
 */
import type { Track } from "./follow";
import { character } from "./stage";

interface Strand { from: number; to: number; cut: [number, number]; x: Float32Array; z: Float32Array; r: Float32Array; seed: number }
const RATE = 12;                          // samples a second in the tracks
const smooth = (a: number, b: number, v: number) => { const t = Math.min(1, Math.max(0, (v - a) / (b - a))); return t * t * (3 - 2 * t); };

export class Form {
  private strands: Strand[] = []; private depth = new Float32Array(1);
  readonly length: number;
  constructor(tracks: Track[], frames: number, fps: number, cuts: number[]) {
    this.length = frames / fps;
    const edges = [0, ...cuts, this.length];
    tracks.forEach((t, id) => {
      const n = t.box.length / 4, from = t.at / fps, to = from + (n - 1) / RATE, mid = (from + to) / 2;
      if (to - from < 1.1) return;
      const c = edges.findIndex((e) => e > mid);
      const pick = (f: (k: number) => number) => {
        const raw = Float32Array.from({ length: n }, (_, k) => f(k)), out = new Float32Array(n);
        for (let k = 0; k < n; k++) { let s = 0, m = 0; for (let d = -5; d <= 5; d++) { const w = 6 - Math.abs(d), v = raw[Math.min(n - 1, Math.max(0, k + d))]; s += v * w; m += w; } out[k] = s / m; }
        return out;
      };
      const b = t.box;
      this.strands.push({
        from, to, cut: [edges[c - 1], edges[c]], seed: (id * 0.618) % 1,
        x: pick((k) => (b[k * 4] + b[k * 4 + 2] / 2) / 500 - 1),
        z: pick((k) => 1 - (b[k * 4 + 1] + b[k * 4 + 3]) / 500),
        r: pick((k) => Math.min(0.34, b[k * 4 + 2] / 1000)),
      });
    });
  }

  /**
   * Into a grid of cells, four bytes each: character, ink.
   * `turn` radians, `wind` radians down the page, `wide` cells from the axis,
   * `grow` 0 a dotted path, 1 all there.
   */
  draw(grid: Uint8Array, cols: number, rows: number, o: { at: number; span: number; turn: number; wind: number; wide: number; thick: number; grow: number; time: number }): void {
    grid.fill(0);
    if (this.depth.length !== cols) this.depth = new Float32Array(cols);
    const { depth } = this, mid = cols / 2, thick = o.thick * smooth(0.12, 1, o.grow), tick = Math.floor(o.time * 1.6);
    for (let j = 0; j < rows; j++) {
      const v = j / rows; if (v > o.grow * 3.2) break;
      const t = (((o.at + v * o.span) % this.length) + this.length) % this.length, a = o.turn + (v - 0.5) * o.wind, c = Math.cos(a), s = Math.sin(a);
      depth.fill(-1e9);
      for (const p of this.strands) {
        if (t < p.from || t > p.to) continue;
        const k = (t - p.from) * RATE, i = Math.floor(k), u = k - i, n = Math.min(p.x.length - 1, i + 1), at = (q: Float32Array) => q[i] * (1 - u) + q[n] * u;
        // Let go of at a cut, and thin where somebody came and went.
        const held = Math.sqrt(smooth(p.cut[0], p.cut[0] + 1.3, t) * (1 - smooth(p.cut[1] - 1.3, p.cut[1], t))), end = smooth(p.from, p.from + 0.7, t) * (1 - smooth(p.to - 0.7, p.to, t));
        const X = at(p.x) * held, Z = at(p.z) * held, r = Math.max(0.5, at(p.r) * thick * (0.25 + 0.75 * held) * (0.12 + 0.88 * end) * o.wide), x = (X * c + Z * s) * o.wide, z = (Z * c - X * s) * o.wide, near = 1 / (1 - z / o.wide * 0.22);
        const cx = mid + x * near, R = r * near;
        for (let q = Math.max(0, Math.ceil(cx - R)); q <= Math.min(cols - 1, Math.floor(cx + R)); q++) {
          const d = (q - cx) / R, h = Math.sqrt(1 - d * d), dep = z + h * r; if (dep < depth[q]) continue;
          depth[q] = dep;
          const e = (j * cols + q) * 4, seed = Math.abs(Math.sin(q * 12.9898 + j * 78.233 + (tick + Math.floor(q * 7.3 + j * 3.1) % 5) * 0.37) * 43758.5453) % 1;
          if (R < 0.9 || o.grow < 0.2) { grid[e] = character(0.06, seed); grid[e + 1] = 190; continue; }
          // The light stands still and the strand turns under it, so bands of ink travel round.
          const n0 = Math.asin(d), band = 0.5 + 0.5 * Math.cos(n0 * 2.0 - a * 1.0 + p.seed * 6.28 + v * 4.0), tone = (0.06 + 0.94 * band * (0.35 + 0.65 * h)) * (0.62 + 0.38 * Math.min(1, Math.max(0, z / o.wide + 0.6))) * smooth(0.1, 0.9, o.grow);
          grid[e] = character(Math.max(0.03, tone), seed); grid[e + 1] = 120 + 135 * Math.min(1, tone * 1.8);
        }
      }
    }
  }
}
