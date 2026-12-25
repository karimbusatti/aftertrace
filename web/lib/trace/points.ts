/**
 * POINTS.
 *
 * What a camera does before it knows what anything is. It picks spots that look
 * different from everything round them, and in every next picture it looks for
 * where each of them went. A spot it finds again is a second older; one that
 * changed too much, or went round the side of somebody, is gone.
 *
 * Which spots: Shi and Tomasi, 1994. Where they went: Lucas and Kanade, 1981.
 */
export interface Point { id: number; x: number; y: number; vx: number; vy: number; /** Seconds it has been held. */ age: number }
/** Between two of them: how clear it is by now. */
export interface Link { a: Point; b: Point; on: number }

interface Layer { n: number; raw: Float32Array; v: Float32Array; gx: Float32Array; gy: Float32Array }
const LAYERS = 3, REACH = 4, MOST = 96, APART = 9, SIDE = REACH * 2 + 1;
/** What is round one spot, while it is being looked for. */
const a = new Float32Array(SIDE * SIDE), ax = new Float32Array(SIDE * SIDE), ay = new Float32Array(SIDE * SIDE);

export class Points {
  list: Point[] = [];
  /** Those it could not keep, and when that was. */
  gone: { x: number; y: number; at: number }[] = [];
  private was: Layer[] | null = null; private next = 1; private links = new Map<string, Link>(); private looked = 0; private seen = 0;
  /** When the picture they were last found in was taken. */
  private at = 0;

  /** Room for two pictures, used in turn: new room for every one of thirty a second would have to be swept up. */
  private room: Layer[][]; private turn = 0;

  constructor(private n: number) {
    const room = (m: number) => new Float32Array(m * m);
    this.room = [0, 1].map(() => Array.from({ length: LAYERS }, (_, l) => { const m = n >> l; return { n: m, raw: room(m), v: room(m), gx: room(m), gy: room(m) }; }));
  }
  forget(): void { this.list = []; this.gone = []; this.links.clear(); this.was = null; }
  /** How many have been held for a second or longer. */
  get firm(): number { let k = 0; for (const p of this.list) if (p.age >= 1) k++; return k; }

  /** A picture: four bytes for every dot, of which the first is how light it is and the second whether that is somebody. */
  push(px: Uint8Array, time: number): void {
    const dt = time - this.at, now = this.layers(px), was = this.was; this.at = time; this.was = now;
    this.gone = this.gone.filter((p) => time - p.at < 0.5); if (!was || dt <= 0 || dt > 0.4) { this.list = []; this.links.clear(); return; }
    const n = this.n, body = (x: number, y: number) => x > 3 && y > 3 && x < n - 4 && y < n - 4 && px[(Math.round(y) * n + Math.round(x)) * 4 + 1] > 127;
    this.list = this.list.filter((p) => {
      const q = this.follow(was, now, p.x * n, p.y * n, p.vx * dt * n, p.vy * dt * n); if (!q || !body(q[0], q[1])) { if (p.age > 0.25) this.gone.push({ x: p.x, y: p.y, at: time }); return false; }
      const [x, y] = [q[0] / n, q[1] / n], k = Math.min(1, dt * 9); p.vx += ((x - p.x) / dt - p.vx) * k; p.vy += ((y - p.y) / dt - p.vy) * k; p.x = x; p.y = y; p.age += dt; return true;
    });
    // Two that ended up on the same spot are one.
    for (let i = this.list.length - 1; i > 0; i--) for (let j = 0; j < i; j++) { const a = this.list[i], b = this.list[j]; if (Math.hypot(a.x - b.x, a.y - b.y) * n < APART * 0.5) { this.list.splice(a.age > b.age ? j : i, 1); break; } }
    if ((this.looked += dt) > 0.12) { this.looked = 0; this.find(now[0], body); }
  }

  private layers(px: Uint8Array): Layer[] {
    const out = this.room[(this.turn ^= 1)], first = out[0].raw; for (let i = 0; i < first.length; i++) first[i] = px[i * 4];
    out.forEach(({ n, raw: v, v: s, gx, gy }, l) => {
      for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) { const i = y * n + x; s[i] = (4 * v[i] + 2 * (v[i - 1] + v[i + 1] + v[i - n] + v[i + n]) + v[i - n - 1] + v[i - n + 1] + v[i + n - 1] + v[i + n + 1]) / 16; }
      for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) { const i = y * n + x; gx[i] = (s[i + 1] - s[i - 1]) / 2; gy[i] = (s[i + n] - s[i - n]) / 2; }
      const next = out[l + 1]; if (!next) return; const m = next.n; for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) { const i = y * 2 * n + x * 2; next.raw[y * m + x] = (s[i] + s[i + 1] + s[i + n] + s[i + n + 1]) / 4; }
    });
    return out;
  }

  /** Where what was here is now, from the roughest picture to the finest. Nothing if it is not to be found. */
  private follow(was: Layer[], now: Layer[], x: number, y: number, dx: number, dy: number): [number, number] | null {
    const size = SIDE; let left = 0;
    dx /= 2 ** (LAYERS - 1); dy /= 2 ** (LAYERS - 1);
    for (let l = LAYERS - 1; l >= 0; l--) {
      const A = was[l], B = now[l], k = 2 ** l, cx = x / k, cy = y / k; if (cx < REACH + 2 || cy < REACH + 2 || cx > A.n - REACH - 3 || cy > A.n - REACH - 3) { dx *= 2; dy *= 2; continue; }
      let xx = 0, yy = 0, xy = 0, mean = 0, i = 0;
      for (let v = -REACH; v <= REACH; v++) for (let u = -REACH; u <= REACH; u++, i++) { a[i] = at(A.v, A.n, cx + u, cy + v); ax[i] = at(A.gx, A.n, cx + u, cy + v); ay[i] = at(A.gy, A.n, cx + u, cy + v); mean += a[i]; xx += ax[i] * ax[i]; yy += ay[i] * ay[i]; xy += ax[i] * ay[i]; }
      mean /= size * size; const det = xx * yy - xy * xy; if (det < 1) { dx *= 2; dy *= 2; continue; }
      for (let turn = 0; turn < 5; turn++) {
        const px = cx + dx, py = cy + dy; if (px < REACH + 1 || py < REACH + 1 || px > B.n - REACH - 2 || py > B.n - REACH - 2) return null;
        let other = 0, bx = 0, by = 0; left = 0; i = 0;
        for (let v = -REACH; v <= REACH; v++) for (let u = -REACH; u <= REACH; u++) other += at(B.v, B.n, px + u, py + v); other /= size * size;
        // How light all of it is does not count, only how it differs within.
        for (let v = -REACH; v <= REACH; v++) for (let u = -REACH; u <= REACH; u++, i++) { const d = a[i] - mean - (at(B.v, B.n, px + u, py + v) - other); bx += d * ax[i]; by += d * ay[i]; left += Math.abs(d); }
        const sx = (yy * bx - xy * by) / det, sy = (xx * by - xy * bx) / det; dx += sx; dy += sy; if (Math.abs(sx) + Math.abs(sy) < 0.03) break;
      }
      if (l) { dx *= 2; dy *= 2; }
    }
    return left / (size * size) > 14 || Math.hypot(dx, dy) > 26 ? null : [x + dx, y + dy];
  }

  /** New ones, where there are none yet: the spots that change most in both directions. */
  private find(L: Layer, body: (x: number, y: number) => boolean): void {
    const { n, gx, gy } = L, best: [number, number, number][] = [], step = 3;
    for (let y = 8; y < n - 8; y += step) for (let x = 8; x < n - 8; x += step) {
      if (!body(x, y) || !body(x - 4, y) || !body(x + 4, y)) continue;
      let xx = 0, yy = 0, xy = 0; for (let v = -3; v <= 3; v++) for (let u = -3; u <= 3; u++) { const i = (y + v) * n + x + u; xx += gx[i] * gx[i]; yy += gy[i] * gy[i]; xy += gx[i] * gy[i]; }
      const least = (xx + yy - Math.sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)) / 98; if (least > 9) best.push([least, x, y]);
    }
    best.sort((a, b) => b[0] - a[0]);
    for (const [, x, y] of best) { if (this.list.length >= MOST) break; if (this.list.every((p) => Math.hypot(p.x * n - x, p.y * n - y) > APART)) this.list.push({ id: this.next++, x: x / n, y: y / n, vx: 0, vy: 0, age: 0 }); }
  }

  /** Where one is by now, a little after the last picture. */
  now(p: Point, time: number): [number, number] { const t = Math.min(0.12, Math.max(0, time - this.at)); return [p.x + p.vx * t, p.y + p.vy * t]; }

  /** What joins those that hold, nearest to nearest without a line crossing another. A line comes and goes, it does not blink. */
  mesh(time: number, longest = 0.13, from = 1): Link[] {
    const dt = Math.min(0.1, time - this.seen); this.seen = time;
    const hold = this.list.filter((p) => p.age >= from), want = new Set<string>(), alive = new Set(this.list);
    for (const [a, b] of edges(hold)) if (Math.hypot(a.x - b.x, a.y - b.y) < longest) { const k = a.id < b.id ? `${a.id} ${b.id}` : `${b.id} ${a.id}`; want.add(k); if (!this.links.has(k)) this.links.set(k, { a, b, on: 0 }); }
    this.links.forEach((l, k) => { l.on += (want.has(k) ? dt : -dt) / 0.22; if (l.on > 1) l.on = 1; if (l.on <= 0 || !alive.has(l.a) || !alive.has(l.b)) this.links.delete(k); });
    return Array.from(this.links.values());
  }
}

function at(v: Float32Array, n: number, x: number, y: number): number {
  const i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j, k = j * n + i;
  return (v[k] * (1 - fx) + v[k + 1] * fx) * (1 - fy) + (v[k + n] * (1 - fx) + v[k + n + 1] * fx) * fy;
}

/** Every pair that belongs together, by Delaunay: no point lies inside the circle round any three that are joined. */
function edges(p: Point[]): [Point, Point][] {
  if (p.length < 3) return []; type T = [number, number, number];
  const X = p.map((q) => q.x), Y = p.map((q) => q.y), n = p.length; X.push(-9, 9, 0); Y.push(-9, -9, 9);
  let all: T[] = [[n, n + 1, n + 2]];
  const inside = ([a, b, c]: T, i: number) => {
    const ax = X[a] - X[i], ay = Y[a] - Y[i], bx = X[b] - X[i], by = Y[b] - Y[i], cx = X[c] - X[i], cy = Y[c] - Y[i];
    const d = (ax * ax + ay * ay) * (bx * cy - cx * by) - (bx * bx + by * by) * (ax * cy - cx * ay) + (cx * cx + cy * cy) * (ax * by - bx * ay), way = (X[b] - X[a]) * (Y[c] - Y[a]) - (Y[b] - Y[a]) * (X[c] - X[a]);
    return way > 0 ? d > 0 : d < 0;
  };
  for (let i = 0; i < n; i++) {
    const open = new Map<number, [number, number]>(), keep: T[] = [];
    for (const t of all) { if (!inside(t, i)) { keep.push(t); continue; } for (const [a, b] of [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]) { const k = Math.min(a, b) * 4096 + Math.max(a, b); if (open.has(k)) open.delete(k); else open.set(k, [a, b]); } }
    open.forEach(([a, b]) => keep.push([a, b, i])); all = keep;
  }
  const out = new Map<number, [Point, Point]>();
  for (const t of all) for (const [a, b] of [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]) if (a < n && b < n) out.set(Math.min(a, b) * 4096 + Math.max(a, b), [p[a], p[b]]);
  return Array.from(out.values());
}
