/**
 * THE SUBJECT.
 *
 * A head and shoulders, held the way a depth sensor holds a person: as a
 * cloud of measured points, stacked in horizontal rings, the way a turntable
 * scanner takes them. It is built once from a signed distance field and then
 * only ever rotated and projected — tens of thousands of points a frame,
 * which a phone does in a few milliseconds.
 *
 * It is a made figure, not anyone's scan. Nothing here pretends otherwise.
 */

export interface Cloud {
  /** Position, xyz per point. y is up, +z is where the face points. */
  p: Float32Array;
  /** Unit normal, xyz per point. */
  n: Float32Array;
  /** Which scan ring the point came from (top = 0), for the acquisition. */
  ring: Float32Array;
  count: number;
  /** A few points the machine marks when the face is toward it. */
  marks: Float32Array;
  top: number;
  bottom: number;
}

// ── the figure, as a distance field ────────────────────────────────────────

function smin(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}
function smax(a: number, b: number, k: number): number {
  return -smin(-a, -b, k);
}
/** A cheap ellipsoid bound: exact enough for marching at this scale. */
function ell(x: number, y: number, z: number, rx: number, ry: number, rz: number): number {
  const k0 = Math.hypot(x / rx, y / ry, z / rz);
  const k1 = Math.hypot(x / (rx * rx), y / (ry * ry), z / (rz * rz));
  return k1 > 0 ? (k0 * (k0 - 1)) / k1 : -Math.min(rx, ry, rz);
}
function capsule(x: number, y: number, z: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number, r: number): number {
  const px = x - ax, py = y - ay, pz = z - az;
  const vx = bx - ax, vy = by - ay, vz = bz - az;
  const h = Math.max(0, Math.min(1, (px * vx + py * vy + pz * vz) / (vx * vx + vy * vy + vz * vz)));
  return Math.hypot(px - vx * h, py - vy * h, pz - vz * h) - r;
}

export const BASE_Y = -0.86;

export function bustSDF(x: number, y: number, z: number): number {
  const ax = Math.abs(x);
  // Skull and face.
  let d = ell(x, y - 0.56, z + 0.02, 0.33, 0.44, 0.4);
  d = smin(d, ell(x, y - 0.7, z + 0.1, 0.35, 0.35, 0.37), 0.1);           // cranium
  d = smin(d, ell(x, y - 0.26, z - 0.1, 0.23, 0.2, 0.26), 0.14);           // jaw
  d = smin(d, ell(x, y - 0.17, z - 0.24, 0.1, 0.07, 0.1), 0.08);           // chin
  d = smin(d, ell(x, y - 0.665, z - 0.29, 0.27, 0.055, 0.11), 0.06);       // brow
  d = smin(d, ell(ax - 0.2, y - 0.42, z - 0.22, 0.1, 0.09, 0.12), 0.08);   // cheekbones
  d = smin(d, capsule(x, y, z, 0, 0.6, 0.37, 0, 0.43, 0.47, 0.035), 0.05); // nose ridge
  d = smin(d, ell(x, y - 0.41, z - 0.44, 0.065, 0.04, 0.05), 0.04);       // nose tip
  d = smin(d, ell(x, y - 0.31, z - 0.37, 0.1, 0.035, 0.05), 0.03);        // lips
  // Eye sockets, then the eyes in them.
  d = smax(d, -ell(ax - 0.13, y - 0.575, z - 0.43, 0.085, 0.05, 0.09), 0.05);
  d = smin(d, ell(ax - 0.13, y - 0.57, z - 0.33, 0.05, 0.035, 0.05), 0.02);
  d = smin(d, ell(ax - 0.34, y - 0.5, z + 0.02, 0.045, 0.11, 0.08), 0.04); // ears
  // Neck, then shoulders and chest.
  d = smin(d, capsule(x, y, z, 0, -0.3, -0.04, 0, 0.3, -0.02, 0.16), 0.1);
  let t = ell(x, y + 0.5, z + 0.05, 0.84, 0.34, 0.3);
  t = smin(t, ell(x, y + 0.82, z + 0.02, 0.7, 0.3, 0.34), 0.2);
  t = smin(t, ell(ax - 0.48, y + 0.4, z + 0.05, 0.3, 0.15, 0.22), 0.16);   // trapezius → deltoid
  d = smin(d, t, 0.2);
  // Cut flat at the base, like a bust.
  return smax(d, BASE_Y - y, 0.02);
}

function normal(x: number, y: number, z: number, out: Float32Array, o: number) {
  const e = 0.004;
  const nx = bustSDF(x + e, y, z) - bustSDF(x - e, y, z);
  const ny = bustSDF(x, y + e, z) - bustSDF(x, y - e, z);
  const nz = bustSDF(x, y, z + e) - bustSDF(x, y, z - e);
  const l = Math.hypot(nx, ny, nz) || 1;
  out[o] = nx / l; out[o + 1] = ny / l; out[o + 2] = nz / l;
}

/**
 * Take the scan. `rings` horizontal slices, `around` rays per slice, each
 * marching in from outside toward the axis; then a grid of rays from above
 * for the surfaces a horizontal ray only grazes (the crown, the shoulders).
 */
export function scan(rings = 170, around = 210): Cloud {
  const top = 1.06, bottom = BASE_Y;
  const max = rings * around + 90 * 60;
  const p = new Float32Array(max * 3), n = new Float32Array(max * 3), ring = new Float32Array(max);
  let k = 0;
  const R = 1.05;
  for (let j = 0; j < rings; j++) {
    const y = top - ((j + 0.5) / rings) * (top - bottom);
    for (let a = 0; a < around; a++) {
      // Stagger alternate rings so the cloud has no vertical seams.
      const th = ((a + (j & 1) * 0.5) / around) * Math.PI * 2;
      const dx = Math.sin(th), dz = Math.cos(th);
      let r = R;
      for (let s = 0; s < 40; s++) {
        const d = bustSDF(dx * r, y, dz * r);
        if (d < 0.0015) {
          p[k * 3] = dx * r; p[k * 3 + 1] = y; p[k * 3 + 2] = dz * r;
          normal(dx * r, y, dz * r, n, k * 3);
          ring[k] = j / rings;
          k++;
          break;
        }
        r -= Math.max(d, 0.002);
        if (r < 0) break;
      }
    }
  }
  // From above: only keep hits that face up, so the rings are not doubled.
  for (let gz = 0; gz < 60; gz++) {
    for (let gx = 0; gx < 90; gx++) {
      const x = -0.95 + (gx / 89) * 1.9, z = -0.45 + (gz / 59) * 0.9;
      let y = top + 0.05;
      for (let s = 0; s < 50; s++) {
        const d = bustSDF(x, y, z);
        if (d < 0.0015) {
          normal(x, y, z, n, k * 3);
          if (n[k * 3 + 1] > 0.55) {
            p[k * 3] = x; p[k * 3 + 1] = y; p[k * 3 + 2] = z;
            ring[k] = (top - y) / (top - bottom);
            k++;
          }
          break;
        }
        y -= Math.max(d, 0.002);
        if (y < bottom) break;
      }
    }
  }
  // Points the machine would find on a face: eyes, nose, mouth corners, chin.
  const marks = new Float32Array([
    -0.13, 0.57, 0.39, 0.13, 0.57, 0.39,
    0, 0.41, 0.5,
    -0.09, 0.31, 0.4, 0.09, 0.31, 0.4,
    0, 0.15, 0.33,
  ]);
  return { p, n, ring, count: k, marks, top, bottom };
}
