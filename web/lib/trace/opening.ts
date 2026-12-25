/**
 * THE OPENING, as one shot.
 *
 * In through a letter, down a hall of people who turn to look, once round the
 * one in the scanner in a single second, and then back, until it turns out they
 * were only one of many pictures of the same person.
 */
import { WIDE, type Eye } from "./world";

/** When things happen, in seconds after the camera leaves the name. */
export const SHOT = { dive: 1.15, whip: 3.35, held: 4.95, scans: [5.0, 5.85, 6.7], pass: 0.72, back: 7.5, wall: 8.55, end: 10.1 };

/** Time, round, up, how far, how high it looks, how far it leans over, how wide it sees. */
const PATH = [
  [0.00, 0.00, -0.013, 24.0, 1.20, 0.00, 0.44],
  [1.10, 0.00, -0.018, 17.6, 1.20, 0.00, 0.47],
  [2.35, 0.03, -0.036, 8.30, 1.16, -0.03, 0.45],
  [3.20, 0.10, -0.030, 4.90, 1.02, 0.00, 0.36],
  [3.50, 0.32, -0.020, 4.10, 1.02, 0.05, 0.35],
  [4.02, 2.90, -0.120, 1.95, 1.20, 0.13, 0.43],
  [4.45, 5.35, -0.100, 1.80, 1.18, 0.07, 0.39],
  [4.95, 6.62, 0.030, 2.95, 0.93, 0.00, WIDE],
  [7.40, 6.90, 0.040, 2.80, 0.93, 0.00, WIDE],
  [8.60, 6.34, 0.000, 12.0, 0.90, 0.00, WIDE],
  [10.2, 6.20, 0.000, 13.4, 0.90, 0.00, WIDE],
];
/** Through every one of those without ever stopping dead or going past it. */
const slopes = PATH[0].map((_, c) => PATH.map((_, i) => {
  if (!i || i === PATH.length - 1) return 0;
  const [a, b, d] = [PATH[i - 1], PATH[i], PATH[i + 1]], l = (b[c] - a[c]) / (b[0] - a[0]), r = (d[c] - b[c]) / (d[0] - b[0]);
  return l * r <= 0 ? 0 : (2 * l * r) / (l + r);
}));
const at = (t: number, c: number): number => {
  let i = 0; while (i < PATH.length - 2 && t > PATH[i + 1][0]) i++;
  const [a, b] = [PATH[i], PATH[i + 1]], h = b[0] - a[0], u = Math.min(1, Math.max(0, (t - a[0]) / h)), v = u * u, w = v * u;
  return (2 * w - 3 * v + 1) * a[c] + (w - 2 * v + u) * h * slopes[c][i] + (3 * v - 2 * w) * b[c] + (w - v) * h * slopes[c][i + 1];
};
/** Where the camera is. A page that is taller than it is wide sees more of the hall, and stands further back. */
export function shot(t: number, tall: boolean): Eye {
  const hall = Math.min(1, Math.max(0, (SHOT.whip - t) / 0.9)), near = tall ? 1.12 : 1;
  return { yaw: at(t, 1), pitch: at(t, 2), far: at(t, 3) * (t > SHOT.whip - 0.4 && t < SHOT.wall ? near : 1), x: 0, y: at(t, 4), z: 0, sx: 0, sy: 0, roll: at(t, 5), wide: at(t, 6) * (tall ? 1 + 0.35 * hall : 1) };
}
