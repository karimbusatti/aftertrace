/**
 * THE WORLD.
 *
 * People standing as still as statues, and a camera that can go anywhere round
 * them. Each is a real person who was scanned, stood up straight, and then
 * photographed here from every side. The photographs do not hold light, only
 * which way every bit of them faces and how light it is by itself; so the lamps
 * are in this room, they stay where they are, and whoever turns, turns in them.
 *
 *   body   everybody: one, a hall full, or a wall of the same one from all sides
 *   mesh   the block they stand on, and the lamps in the ceiling
 *   dots   the floor, and what is in the air
 *
 * There can be more than one camera, each with its own part of the page.
 *
 * Out: how light a body is, whether it is a body, how light a thing is, dust.
 * What is only a line (the glass, the lamp) is drawn over it, see booth().
 */
type GL = WebGL2RenderingContext;
type M4 = Float32Array;
export interface Person { who: number; x: number; z: number; turn: number; on: number }
/** Where the camera is: round, up, how far, what it looks at, where on the page that is (-1 to 1), how far it leans over, how wide it sees. */
export interface Eye { yaw: number; pitch: number; far: number; x: number; y: number; z: number; sx: number; sy: number; roll: number; wide: number }
/** One more camera, and what part of the page is its own: from the left, 0 to 1. */
export interface Pane { eye: Eye; from: number; to: number }

/** Somebody in headphones, and somebody in a suit. */
export const PEOPLE = ["a", "b"];
/** The pictures: a full turn is 72, and half of it was taken, since both halves are the same. How many metres one shows. */
const SIDES = 72, ACROSS = 8, DOWN = 5, SPAN = 1, TALL = 2, LOW = 0.06, TAU = 6.2831853;
/** How wide the camera sees when nothing else is said: half the height of the page, a metre away. */
export const WIDE = 0.32;
/** One stride is this many moments. They were taken a little smaller, so that a long step fits. */
const MOMENTS = 24, SMALL = 0.92;
/** The same from a camera that hangs above them: how steep it looks down, how high it aims, how many metres a picture shows. Level, and with the chin down. */
const STEEP = (40 * Math.PI) / 180, AIM = 1.42, HEAD_ = 0.86, TILE_ = 224, SHEET = [3584, 3256], BANK = 60;
const AIR = 90, TILE = 0.62, TILES = 46;
/** How high the block is. The floor is that much lower than the feet of whoever is on it. */
const BLOCK = 0.2;

/** x, y, z, which way they face, how tall, how far out, a number of their own, how much of them there is. */
type One = number[];
const any = (n: number) => { const v = Math.sin(n * 127.1 + 3.7) * 43758.5453; return v - Math.floor(v); };
/** Rows of them, with a way through the middle and room round whoever stands at the end of it. That is who they all look at. */
const HALL: One[][] = (() => {
  const out: One[][] = [[], []];
  for (let c = 0; c < 7; c++) for (const s of [-1, 1]) for (let r = -9; r < 14; r++) {
    const x = s * (0.92 + c * 1.36), z = (r + (c % 2) * 0.5) * 1.86 + 0.6, n = c * 97 + (r + 9) * 7 + (s > 0 ? 3 : 0); if (Math.hypot(x, z) < 3.7) continue;
    out[(c + r + (s > 0 ? 1 : 0) + 100) % 2].push([x, -BLOCK, z, Math.atan2(-x, -z), 0.97 + 0.06 * any(n), Math.abs(z), any(n + 0.4), 1]);
  }
  return out;
})();
/** The same one, over and over, each seen from a little further round. */
const WALL: One[] = (() => {
  const out: One[] = [];
  for (let j = -4; j <= 4; j++) for (let i = -11; i <= 11; i++) if (i || j) out.push([i * 1.06, j * 2.02, 0, (i + j * 5) * (TAU / 24), 1, Math.hypot(i * 1.06, j * 2.02), any(i * 13 + j), 1]);
  return out;
})();
/** What was kept: every moment of them, one behind the other, each turned a little further. */
export const KEEP = 46;
const ROW: One[] = Array.from({ length: KEEP }, (_, k) => [-0.62 * k - 0.55, -BLOCK, -0.56 * k - 0.5, k * 0.21, 1, KEEP - k, any(k * 3.3), 1]);
/** x, y, z, facing x, y, z, how much light it gives by itself. */
const MESH: { data: Float32Array; block: number } = (() => {
  const v: number[] = [], add = (p: number[], n: number[], own: number) => v.push(...p, ...n, own);
  const drum = (r: number, y0: number, y1: number, hole: number) => { for (let i = 0; i < 56; i++) {
    const [a, b] = [i, i + 1].map((k) => (k / 56) * TAU), A = [Math.sin(a), Math.cos(a)], B = [Math.sin(b), Math.cos(b)], at = (d: number[], k: number, y: number) => [d[0] * k, y, d[1] * k], n = (d: number[]) => [d[0], 0, d[1]], up = [0, 1, 0];
    for (const [d, y] of [[A, y0], [B, y0], [B, y1], [A, y0], [B, y1], [A, y1]] as [number[], number][]) add(at(d, r, y), n(d), 0);
    for (const [d, k] of [[A, hole], [A, r], [B, r], [A, hole], [B, r], [B, hole]] as [number[], number][]) add(at(d, k, y1), up, 0);
  } };
  drum(0.56, -0.1, 0, 0); drum(0.86, -BLOCK, -0.1, 0.5); const block = v.length / 7;
  for (let i = 0; i < 9; i++) { const z = i * 3.2 - 2; for (const [x, k] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) add([x * 0.34, 3.05, z + k * 0.95], [0, -1, 0], 1); }
  return { data: new Float32Array(v), block };
})();

const HEAD = "#version 300 es\nprecision highp float; precision highp int; precision highp sampler2D;\n";
const SNAP = "vec4 snap(vec4 q) { if (q.w > 0.0) q.xy = ((floor((q.xy / q.w * 0.5 + 0.5) * uCells) + 0.5) / uCells * 2.0 - 1.0) * q.w; return q; }";
const BODY_VS = `${HEAD}
layout(location = 0) in vec4 aAt; layout(location = 1) in vec4 aMore;
uniform mat4 uSee; uniform vec3 uEyeAt, uKey, uRim; uniform vec2 uMark, uReach, uWave; uniform vec2 uSqueeze; uniform float uHeed, uSpin, uPools, uWalk, uAbove;
out vec2 vAt; out float vFar, vUp; flat out vec3 vKey, vRim; flat out float vSide, vOn, vGlow;
float wrap(float a) { return a - ${TAU} * floor(a / ${TAU} + 0.5); }
void main() {
  vec2 k = vec2(gl_VertexID == 1 || gl_VertexID == 2 || gl_VertexID == 4 ? 1.0 : 0.0, gl_VertexID == 2 || gl_VertexID == 4 || gl_VertexID == 5 ? 1.0 : 0.0);
  vec3 at = aAt.xyz * vec3(uSqueeze.x, 1.0, uSqueeze.y); vec2 to = uEyeAt.xz - at.xz; float away = length(to), cam = atan(to.x, to.y), turn = aAt.w + uSpin;
  // They stand as they stand, until something comes near enough to be looked at.
  if (uHeed > 0.0) turn += wrap(atan(uMark.x - at.x, uMark.y - at.z) - turn) * smoothstep(uHeed, uHeed * 0.5, away + aMore.z * uHeed * 0.3);
  vec2 r = vec2(cos(cam), -sin(cam)), f = vec2(sin(cam), cos(cam)); float x = (k.x - 0.5) * ${SPAN.toFixed(1)} * aMore.x, up = (k.y * ${TALL.toFixed(1)} - ${LOW}) * aMore.x;
  vAt = vec2(k.x, 1.0 - k.y); vUp = at.y + up; gl_Position = uSee * vec4(at + vec3(r.x * x, up, r.y * x), 1.0); vFar = gl_Position.w;
  vSide = uWalk > 0.5 ? aAt.w : fract((cam - turn) / ${TAU}) * ${SIDES}.0;
  vKey = vec3(dot(uKey.xz, r), uKey.y, dot(uKey.xz, f)); vRim = vec3(dot(uRim.xz, r), uRim.y, dot(uRim.xz, f));
  if (uAbove > 0.5) {
    mat3 m = mat3(vec3(r.x, 0.0, r.y), vec3(-f.x * ${Math.sin(STEEP).toFixed(5)}, ${Math.cos(STEEP).toFixed(5)}, -f.y * ${Math.sin(STEEP).toFixed(5)}), vec3(f.x * ${Math.cos(STEEP).toFixed(5)}, ${Math.sin(STEEP).toFixed(5)}, f.y * ${Math.cos(STEEP).toFixed(5)}));
    vec3 q = at + vec3(0.0, ${AIM}, 0.0) + (m[0] * (k.x - 0.5) + m[1] * (k.y - 0.5)) * ${HEAD_}; gl_Position = uSee * vec4(q, 1.0); vFar = gl_Position.w; vUp = q.y; vKey = uKey * m; vRim = uRim * m;
  }
  float wave = (aMore.y - uWave.x) * 0.8, pool = 0.5 + 0.5 * cos((at.z + 2.0) * ${(TAU / 3.2).toFixed(4)});
  vGlow = mix(1.0, 0.34 + 0.86 * pool * pool, uPools) + uWave.y * exp(-wave * wave);
  vOn = aMore.w * smoothstep(aMore.y - 0.1, aMore.y + 0.9, uReach.x) * smoothstep(uReach.y, uReach.y + 0.35, away);
}`;
/** How two neighbouring pictures become the one between them: every bit goes as far across as it is in front of the middle. */
const BODY_FS = `${HEAD}
uniform sampler2D uSides; uniform float uKind, uFog, uNear, uGlow, uCloth, uLoud, uOther, uDown, uWalk, uCoat, uAbove, uPlain; uniform vec2 uRing;
in vec2 vAt; in float vFar, vUp; flat in vec3 vKey, vRim; flat in float vSide, vOn, vGlow; out vec4 o;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float POSE = 0.0;
float plane(vec2 at, float i, float n) {
  if (uAbove > 0.5) { float m = (POSE * 3.0 + n) * ${SIDES / 2 + 1}.0 + i; return texture(uSides, (vec2(mod(m, 16.0), floor(m / 16.0)) + clamp(at, 0.012, 0.988)) * ${TILE_}.0 / vec2(${SHEET.join(".0, ")}.0)).r; }
  vec2 k = vec2(mod(i, ${ACROSS}.0) + n * ${ACROSS}.0, floor(i / ${ACROSS}.0)); at.x = clamp(at.x, 0.01, 0.99);
  return texture(uSides, (k + vec2(at.x, clamp(at.y, 0.004, 0.996))) / vec2(${ACROSS * 3}.0, uWalk > 0.5 ? ${(MOMENTS * 2 / ACROSS).toFixed(1)} : ${DOWN}.0), n < 1.5 && at.y > 0.24 ? uPlain * 2.0 : 0.0).r;
}
float front(vec2 at, float i) {
  if (uAbove > 0.5) return textureLod(uSides, (vec2(i * ${BANK}.0, ${TILE_ * 14}.0 + POSE * ${BANK}.0) + clamp(at, 0.02, 0.98) * ${BANK}.0) / vec2(${SHEET.join(".0, ")}.0), 0.0).r - 0.5;
  return textureLod(uSides, (vec2(800.0 + mod(i, 12.0) * 40.0, 1280.0 + floor(i / 12.0) * 80.0) + clamp(at, 0.02, 0.98) * vec2(40.0, 80.0)) / vec2(3840.0, 1600.0), 0.0).r - 0.5;
}
void main() {
  vec2 cell = floor(gl_FragCoord.xy * 0.5); if (hash(cell) >= vOn) discard;
  float s = vSide, flip = s > ${SIDES / 2}.0 ? -1.0 : 1.0; vec2 at = vAt; if (flip < 0.0) { s = ${SIDES}.0 - s; at.x = 1.0 - at.x; }
  POSE = hash(floor(gl_FragCoord.xy * 0.25) + 7.0) < uDown ? 1.0 : 0.0;
  float i = min(floor(s), ${SIDES / 2 - 1}.0), k = s - i, z = 0.0;
  // Somebody walking has one picture for every moment of a step, from one side, and as many again in a long coat.
  if (uWalk > 0.5) { at = vAt; flip = 1.0; k = 0.0; i = mod(floor(vSide + 0.5), ${MOMENTS}.0) + (hash(cell + 3.0) < uCoat ? ${MOMENTS}.0 : 0.0); }
  else { z = front(at, floor(s + 0.5)); z = front(at + vec2(z * (k < 0.5 ? k : k - 1.0) * ${(TAU / SIDES).toFixed(5)}, 0.0), floor(s + 0.5)); }
  vec2 go = vec2(z, 0.0) * ${(TAU / SIDES / SPAN).toFixed(5)};
  // From above, whoever turns also goes up and down a little.
  if (uAbove > 0.5) go = vec2(z * ${Math.cos(STEEP).toFixed(5)} - (0.5 - at.y) * ${(HEAD_ * Math.sin(STEEP)).toFixed(5)}, (0.5 - at.x) * ${(HEAD_ * Math.sin(STEEP)).toFixed(5)}) * ${(TAU / SIDES / HEAD_).toFixed(5)};
  vec2 a = at + go * k, b = at - go * (1.0 - k);
  float sa = plane(a, i, 2.0), sb = plane(b, i + 1.0, 2.0), ia = smoothstep(0.05, 0.16, sa) * (1.0 - k), ib = smoothstep(0.05, 0.16, sb) * k, is = ia + ib; if (is < 0.5) discard;
  vec2 q = ((vec2(plane(a, i, 0.0), plane(a, i, 1.0)) * ia + vec2(plane(b, i + 1.0, 0.0), plane(b, i + 1.0, 1.0)) * ib) / is * 2.0 - 1.0) * vec2(flip, 1.0);
  vec3 n = normalize(vec3(q, sqrt(max(0.03, 1.0 - dot(q, q)))));
  float own = clamp(((sa * ia + sb * ib) / is - 0.2) / 0.8, 0.0, 1.0);
  // Something loud to wear, that goes round the body and turns with it.
  if (uLoud > 0.0) {
    float d = s * ${(TAU / SIDES).toFixed(5)}, x = (at.x - 0.5) * ${SPAN.toFixed(1)}; vec2 w = vec2(x * cos(d) + z * sin(d), z * cos(d) - x * sin(d));
    float up = vAt.y, check = mod(floor(w.x * 8.5 + 0.5) + floor(w.y * 8.5) + floor(up * 17.0), 2.0);
    own = mix(own, mix(0.10, 1.0, check) * (0.45 + 0.55 * own), uLoud * smoothstep(0.24, 0.27, up));
  }
  // The same person in another coat: what was light is dark, and what was dark is light.
  own = mix(own, vAt.y > 0.25 ? 0.95 - 0.88 * own : own, uOther);
  own = mix(0.86, own, uCloth);
  // Plain, dark and smooth: there is little on it that differs from what is beside it.
  own = mix(own, 0.03, uPlain * smoothstep(0.23, 0.26, at.y));
  // The picture from above stops at the chest. It thins out before it does.
  if (uAbove > 0.5 && hash(cell + 11.0) < smoothstep(0.80, 0.99, vAt.y)) discard;
  float key = max(0.0, dot(n, vKey)), rim = max(0.0, dot(n, vRim)), r = vUp - uRing.x, light = 0.055 + 0.03 * n.y + 1.02 * key + 0.34 * rim * rim;
  light = light * uGlow * vGlow + uRing.y * exp(-r * r * 130.0) * (0.25 + 0.75 * sqrt(max(0.0, 1.0 - n.y * n.y))) * (0.35 + 0.65 * n.z);
  float t = (1.0 - exp(-light * (0.22 + 1.28 * own) * 1.35)) * 1.12 * exp(-max(0.0, vFar - uNear) * uFog);
  // Of one of many the side away from the light is black, and still in front of whoever is behind it.
  o = uKind > 0.5 ? vec4(clamp(t, 0.03, 1.0), 1.0, 0.0, 0.0) : vec4(0.0, 0.0, t < 0.045 ? 0.0 : min(t, 1.0), 0.0);
}`;
const MESH_VS = `${HEAD}
layout(location = 0) in vec3 aAt; layout(location = 1) in vec4 aFace; uniform mat4 uSee; uniform vec3 uKey; uniform vec2 uRing; uniform float uOn, uFog; out float vLight;
void main() {
  vec3 n = aFace.xyz; gl_Position = uSee * vec4(aAt, 1.0); float r = aAt.y - uRing.x;
  vLight = (aFace.w > 0.5 ? 1.0 : 0.02 + 0.24 * max(0.0, dot(n, uKey)) + 0.02 * n.y + uRing.y * exp(-r * r * 60.0) * 0.8) * uOn * exp(-max(0.0, gl_Position.w - 4.0) * uFog);
}`;
const MESH_FS = `${HEAD}in float vLight; out vec4 o; void main() { o = vec4(0.0, 0.0, min(vLight, 1.0), 0.0); }`;
const DOTS_VS = `${HEAD}
uniform mat4 uSee; uniform vec3 uEyeAt; uniform float uTime, uOn, uFloor; uniform vec2 uCells, uDrift; out float vLight; ${SNAP}
float hash(float n) { return fract(sin(n * 91.345) * 47453.545); }
void main() {
  float n = float(gl_VertexID), light; vec3 at;
  if (gl_VertexID < ${AIR}) { vec3 h = vec3(hash(n), hash(n + 1.0), hash(n + 2.0)); at = vec3(uEyeAt.x, 0.0, uEyeAt.z) + (fract(h - vec3(uEyeAt.x, 0.0, uEyeAt.z) / vec3(7.0, 1.0, 7.0) + vec3(0.0, uTime * 0.012, uTime * 0.01)) - vec3(0.5, 0.0, 0.5)) * vec3(7.0, 2.8, 7.0); light = 0.06 + 0.5 * hash(n + 3.0); }
  // The floor goes on for as long as anybody looks. Every so often something goes out across it.
  else { n -= ${AIR}.0; vec2 g = (floor(uEyeAt.xz / ${TILE} + 0.5) + vec2(mod(n, ${TILES}.0), floor(n / ${TILES}.0)) - ${TILES / 2}.0) * ${TILE}; at = vec3(g.x, ${-BLOCK}, g.y); at.xz -= fract(uDrift / ${TILE}) * ${TILE}; float w = mod(uTime * 2.2, 14.0) - length(g); light = uFloor * (0.34 + 0.6 * exp(-w * w * 5.0)); if (length(g) < 0.95) light = 0.0; }
  vec4 q = uSee * vec4(at, 1.0); vLight = min(1.0, light) * uOn * exp(-max(0.0, q.w - 2.0) * 0.13); gl_Position = snap(q); gl_PointSize = 4.0;
}`;
const DOTS_FS = `${HEAD}in float vLight; out vec4 o; void main() { if (vLight < 0.04) discard; o = vec4(0.0, 0.0, 0.0, min(vLight, 0.85)); }`;

const mul = (a: M4, b: M4): M4 => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; };
const toward = (yaw: number, up: number): [number, number, number] => [Math.sin(yaw) * Math.cos(up), Math.sin(up), Math.cos(yaw) * Math.cos(up)];
type Rect = [number, number, number, number];
type Prog = "body" | "mesh" | "dots";

export class World {
  eye: Eye = { yaw: 0, pitch: 0, far: 5, x: 0, y: 0.95, z: 0, sx: 0, sy: 0, roll: 0, wide: WIDE };
  people: Person[] = [];
  /** The hall: how far out there is anybody, from how far they notice, and what they look at (null: the camera). */
  hall = 0; heed = 0; mark: [number, number] | null = null;
  /** Everybody in the hall counts as a body, so that every effect sees them too. */
  among = false;
  /** One person walking, at several moments: where, which moment of the stride, how light. And how much of the long coat they have on. */
  walkers: { x: number; z: number; moment: number; light: number; on: number }[] = []; coat = 0;
  /** How far the floor has gone by. */
  drift: [number, number] = [0, 0];
  /** Nobody in the hall comes closer to the camera than this. */
  clear = 0.75;
  /** Whether there are lamps in the ceiling of the hall. */
  lamps = 1;
  /** The wall: how far out there is anybody, and how much further round they are by now. */
  wall = 0; spin = 0;
  /** How much there is of the block, of the floor, and of what is in the air. */
  block = 0; floor = 1; air = 1;
  /** The lamp that goes up and down somebody: how high, how bright. */
  ring = { y: 0, on: 0 };
  /** Where the light comes from: a direction in the room, and how high. Light on the many, how thick the dark is, a wave of light going outwards: where, how bright. */
  key = -0.95; high = 0.5; glow = 1; fog = 0.12; wave = { at: 0, on: 0 };
  /** What the first of them wears: as it was (1) or nothing but light (0), something loud, another coat, something plain, and whether they look down. */
  cloth = 0.8; loud = 0; other = 0; plain = 0; down = 0;
  /** The first of them seen from the camera above: only the head and the shoulders. */
  above = false;
  /** How much there is of what was kept, from the oldest moment to the newest. */
  kept = 0;
  /** More than one camera at once. */
  panes: Pane[] = [];
  /** How close together they stand in the hall: across, and one row behind the other. */
  squeeze: [number, number] = [1, 1];
  readonly out: WebGLTexture;
  private fbo: WebGLFramebuffer; private depth: WebGLRenderbuffer; private w = 1; private h = 1;
  private sides: (WebGLTexture | undefined)[] = []; private head: WebGLTexture | undefined; private steps: WebGLTexture | undefined; private boxes: number[][] = [];
  private see: M4 = new Float32Array(16); private at: [number, number, number] = [0, 0, 1]; private page = [1, 1];
  private p: Record<Prog, WebGLProgram>; private places = new Map<string, WebGLUniformLocation | null>();
  private none: WebGLVertexArrayObject; private mesh: WebGLVertexArrayObject; private few: { vao: WebGLVertexArrayObject; buffer: WebGLBuffer; data: Float32Array };
  private rows: { vao: WebGLVertexArrayObject; n: number }[]; private all: { vao: WebGLVertexArrayObject; n: number }; private row: { vao: WebGLVertexArrayObject; n: number }; private now: Eye = this.eye;

  constructor(private gl: GL) {
    const make = (vs: string, fs: string) => {
      const p = gl.createProgram()!;
      for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) { const s = gl.createShader(t)!; gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(`world: ${gl.getShaderInfoLog(s)}`); gl.attachShader(p, s); gl.deleteShader(s); }
      gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`world: ${gl.getProgramInfoLog(p)}`);
      return p;
    };
    this.p = { body: make(BODY_VS, BODY_FS), mesh: make(MESH_VS, MESH_FS), dots: make(DOTS_VS, DOTS_FS) };
    this.out = gl.createTexture()!; this.fbo = gl.createFramebuffer()!; this.depth = gl.createRenderbuffer()!; this.none = gl.createVertexArray()!;
    const lay = (data: Float32Array, use: number) => {
      const vao = gl.createVertexArray()!, buffer = gl.createBuffer()!; gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, data, use);
      for (const i of [0, 1]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 32, i * 16); gl.vertexAttribDivisor(i, 1); } return { vao, buffer };
    };
    const data = new Float32Array(8); this.few = { ...lay(data, gl.DYNAMIC_DRAW), data };
    this.rows = HALL.map((l) => ({ ...lay(new Float32Array(l.flat()), gl.STATIC_DRAW), n: l.length })); this.all = { ...lay(new Float32Array(WALL.flat()), gl.STATIC_DRAW), n: WALL.length }; this.row = { ...lay(new Float32Array(ROW.flat()), gl.STATIC_DRAW), n: KEEP };
    this.mesh = gl.createVertexArray()!; gl.bindVertexArray(this.mesh); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, MESH.data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }
  private u(p: Prog, n: string): WebGLUniformLocation | null { const k = `${p} ${n}`; if (!this.places.has(k)) this.places.set(k, this.gl.getUniformLocation(this.p[p], n)); return this.places.get(k)!; }
  /** Numbers for a program, by name. */
  private give(p: Prog, all: Record<string, number | readonly number[]>): void {
    const gl = this.gl; for (const [n, v] of Object.entries(all)) { const at = this.u(p, n); if (typeof v === "number") gl.uniform1f(at, v); else if (v.length === 2) gl.uniform2f(at, v[0], v[1]); else gl.uniform3f(at, v[0], v[1], v[2]); }
  }
  /** Where the camera stands. */
  get stands(): [number, number, number] { return this.at; }

  /** What was fetched, handed to the graphics card. */
  private take(sides: ImageBitmap): WebGLTexture {
    const gl = this.gl, t = gl.createTexture()!; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, sides); sides.close();
    // Any smaller than a quarter, and one side would run into the next.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, 2); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }
  add(who: number, scan: Scan): void { this.sides[who] = this.take(scan.sides); this.boxes[who] = scan.boxes; }
  /** The first of them once more, from above. */
  hang(sides: ImageBitmap): void { this.head = this.take(sides); }
  walk(sides: ImageBitmap): void { this.steps = this.take(sides); }

  resize(w: number, h: number, page: [number, number]): void {
    this.page = page; if (w === this.w && h === this.h) return;
    const gl = this.gl; this.w = w; this.h = h;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.out); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_NEAREST], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.depth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
  }

  private look(e: Eye = this.eye): void {
    this.now = e; const cy = Math.cos(e.yaw), sy = Math.sin(e.yaw), cp = Math.cos(e.pitch), sp = Math.sin(e.pitch), cr = Math.cos(e.roll), sr = Math.sin(e.roll);
    const f = [sy * cp, sp, cy * cp], at: [number, number, number] = [e.x + f[0] * e.far, e.y + f[1] * e.far, e.z + f[2] * e.far];
    const r0 = [cy, 0, -sy], u0 = [-sy * sp, cp, -cy * sp], r = r0.map((v, i) => v * cr + u0[i] * sr), u = u0.map((v, i) => v * cr - r0[i] * sr), dot = (a: number[]) => -(a[0] * at[0] + a[1] * at[1] + a[2] * at[2]);
    const V = new Float32Array([r[0], u[0], f[0], 0, r[1], u[1], f[1], 0, r[2], u[2], f[2], 0, dot(r), dot(u), dot(f), 1]);
    const n = 0.08, z = 60, a = this.page[0] / this.page[1];
    // Upside down on purpose: the first row of what comes out is the top of the page.
    const P = new Float32Array([1 / (e.wide * a), 0, 0, 0, 0, -1 / e.wide, 0, 0, -e.sx, e.sy, (z + n) / (n - z), -1, 0, 0, (2 * z * n) / (n - z), 0]);
    this.see = mul(P, V); this.at = at;
  }
  /** Which side of somebody the camera is on. */
  private side(p: Person): number { const a = Math.atan2(this.at[0] - p.x, this.at[2] - p.z) - p.turn; return ((a / TAU % 1) + 1) % 1 * SIDES; }

  draw(time: number): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.out, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, null, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.depth); gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.viewport(0, 0, this.w, this.h); gl.depthMask(true); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
    if (this.panes.length) {
      gl.enable(gl.SCISSOR_TEST);
      for (const p of this.panes) { const x = Math.round(p.from * this.w); gl.scissor(x, 0, Math.max(0, Math.round(p.to * this.w) - x), this.h); this.look(p.eye); this.shoot(time); }
      gl.disable(gl.SCISSOR_TEST); this.look();
    } else { this.look(); this.shoot(time); }
    gl.disable(gl.DEPTH_TEST);
    // Averaged down, so that a character of any size sees all of what is under it.
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.out); gl.generateMipmap(gl.TEXTURE_2D);
  }
  /** Ask something of another camera. */
  through<T>(eye: Eye, ask: () => T): T { this.look(eye); const r = ask(); this.look(); return r; }

  /** Everything there is, through the camera that looks now. */
  private shoot(time: number): void {
    const gl = this.gl, cells = [this.w / 4, this.h / 4], ring = [this.ring.y, this.ring.on];
    const key = toward(this.key, this.high), rim = toward(this.key + 2.5, 0.12), use = (p: Prog) => { gl.useProgram(this.p[p]); gl.uniformMatrix4fv(this.u(p, "uSee"), false, this.see); };

    use("body"); gl.uniform1i(this.u("body", "uSides"), 0); gl.activeTexture(gl.TEXTURE0);
    this.give("body", { uEyeAt: this.at, uKey: key, uRim: rim, uMark: this.mark ?? [this.at[0], this.at[2]], uWave: [0, 0], uHeed: 0, uSpin: 0, uSqueeze: [1, 1], uPools: 0, uReach: [1e3, 0.1], uKind: 1, uFog: 0.1, uNear: this.now.far + 0.6, uGlow: 1, uCloth: this.cloth, uLoud: this.loud, uOther: this.other, uDown: this.down, uPlain: this.plain, uWalk: 0, uAbove: 0, uCoat: this.coat, uRing: ring });
    gl.bindVertexArray(this.few.vao); gl.bindBuffer(gl.ARRAY_BUFFER, this.few.buffer);
    for (const p of this.people) {
      const high = this.above && p === this.people[0], t = (high ? this.head : undefined) ?? this.sides[p.who] ?? this.sides.find(Boolean); if (!t || p.on <= 0) continue;
      this.give("body", { uAbove: high && this.head ? 1 : 0 });
      this.few.data.set([p.x, p === this.people[0] ? 0 : -BLOCK * this.block, p.z, p.turn, 1, 0, 0, p.on]); gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.few.data); gl.bindTexture(gl.TEXTURE_2D, t); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, 1);
      if (p === this.people[0]) this.give("body", { uLoud: 0, uOther: 0, uDown: 0, uAbove: 0, uPlain: 0 });
    }
    if (this.steps && this.walkers.length) {
      gl.bindTexture(gl.TEXTURE_2D, this.steps); this.give("body", { uLoud: 0, uOther: 0, uDown: 0, uPlain: 0, uWalk: 1 });
      for (const p of this.walkers) { this.few.data.set([p.x, -BLOCK, p.z, p.moment, 1 / SMALL, 0, 0, p.on]); gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.few.data); this.give("body", { uGlow: p.light }); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, 1); }
      this.give("body", { uWalk: 0 });
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    if (this.hall > 0) {
      this.give("body", { uReach: [this.hall, this.clear], uHeed: this.heed, uSqueeze: this.squeeze, uPools: this.among ? 0 : 1, uKind: this.among ? 1 : 0, uFog: this.fog, uNear: 2.2, uGlow: this.glow, uRing: [0, 0] });
      this.rows.forEach((k, who) => { const t = this.sides[who]; if (!t) return; gl.bindTexture(gl.TEXTURE_2D, t); gl.bindVertexArray(k.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, k.n); });
    }
    if (this.kept > 0 && this.sides[0]) {
      this.give("body", { uReach: [this.kept, 0.1], uHeed: this.heed, uSqueeze: this.squeeze, uPools: 0, uKind: 1, uFog: this.fog, uNear: this.now.far, uGlow: this.glow, uRing: [0, 0], uSpin: this.spin, uWave: [this.wave.at, this.wave.on] });
      gl.bindTexture(gl.TEXTURE_2D, this.sides[0]!); gl.bindVertexArray(this.row.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, this.row.n);
    }
    if (this.wall > 0 && this.sides[0]) {
      this.give("body", { uReach: [this.wall, 0.1], uHeed: 0, uSqueeze: [1, 1], uPools: 0, uKind: 0, uFog: 0, uGlow: this.glow, uRing: [0, 0], uSpin: this.spin, uWave: [this.wave.at, this.wave.on] });
      gl.bindTexture(gl.TEXTURE_2D, this.sides[0]!); gl.bindVertexArray(this.all.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, this.all.n);
    }
    if (this.block > 0.02 || this.hall > 3) {
      use("mesh"); this.give("mesh", { uKey: key, uRing: ring, uOn: this.block, uFog: 0.1 }); gl.bindVertexArray(this.mesh);
      if (this.block > 0.02) gl.drawArrays(gl.TRIANGLES, 0, MESH.block);
      if (this.hall > 3 && !this.among && this.lamps) { this.give("mesh", { uOn: Math.min(1, this.glow) }); gl.drawArrays(gl.TRIANGLES, MESH.block, MESH.data.length / 7 - MESH.block); }
    }
    gl.bindVertexArray(this.none);
    if (this.air > 0 || this.floor > 0) {
      use("dots"); gl.depthMask(false); gl.colorMask(false, false, false, true);
      this.give("dots", { uEyeAt: this.at, uTime: time, uCells: cells, uOn: this.air, uFloor: this.floor, uDrift: this.drift }); gl.drawArrays(gl.POINTS, 0, AIR + (this.floor > 0 ? TILES * TILES : 0));
      gl.colorMask(true, true, true, true); gl.depthMask(true);
    }
  }

  /** Where something in the room is on the page, css px, and how far away. */
  spot(x: number, y: number, z: number): [number, number, number] | null {
    const m = this.see, w = m[3] * x + m[7] * y + m[11] * z + m[15]; if (w < 0.1) return null;
    return [((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * this.page[0], ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5) * this.page[1], w];
  }
  /** Where something on the first of them is on the page: across and down their picture, 0 to 1. */
  on(u: number, v: number): [number, number, number] | null {
    const p = this.people[0]; if (!p) return null; const a = Math.atan2(this.at[0] - p.x, this.at[2] - p.z), s = (u - 0.5) * SPAN; return this.spot(p.x + Math.cos(a) * s, (1 - v) * TALL - LOW, p.z - Math.sin(a) * s);
  }
  /** The same on the picture from above. */
  over(u: number, v: number): [number, number, number] | null {
    const p = this.people[0]; if (!p) return null; const a = Math.atan2(this.at[0] - p.x, this.at[2] - p.z), x = (u - 0.5) * HEAD_, y = (0.5 - v) * HEAD_, s = Math.sin(STEEP) * y;
    return this.spot(p.x + Math.cos(a) * x - Math.sin(a) * s, AIM + Math.cos(STEEP) * y, p.z - Math.sin(a) * x - Math.cos(a) * s);
  }
  /** Which side of the first of them is in view: 0 is the front, 36 the back. */
  get facing(): number { return this.people[0] ? this.side(this.people[0]) : 0; }
  /** How much of the page somebody takes up, css px: left, top, width, height. */
  extent(i: number): Rect | null { const p = this.people[i]; return !p || p.on < 0.5 ? null : this.box(p.x, i ? -BLOCK * this.block : 0, p.z, 1, this.side(p), p.who); }
  /** Whoever in the hall is nearest and wholly in view: which, and where on the page. */
  nearest(most: number, from = 1.6, to = 7.5): { id: number; at: Rect }[] {
    const m = this.see, out: { id: number; far: number; at: Rect }[] = [];
    HALL.forEach((l, who) => l.forEach(([x0, y, z0, , size, r], i) => {
      const x = x0 * this.squeeze[0], z = z0 * this.squeeze[1], far = m[3] * x + m[11] * z + m[15]; if (far < from || far > to || r > this.hall) return;
      const at = this.box(x, y, z, size, 0, who); if (at && at[0] > -at[2] * 0.2 && at[0] + at[2] * 0.8 < this.page[0] && at[1] > -at[3] * 0.2 && at[1] < this.page[1] * 0.75) out.push({ id: i * 2 + who + 1, far, at });
    }));
    out.sort((a, b) => a.far - b.far); const kept: typeof out = [];
    for (const o of out) { if (kept.length >= most) break; if (kept.every((k) => Math.min(o.at[0] + o.at[2], k.at[0] + k.at[2]) - Math.max(o.at[0], k.at[0]) < Math.min(o.at[2], k.at[2]) * 0.25)) kept.push(o); }
    return kept;
  }
  /** Somebody walking: a point beside them and above the floor, on the page. The camera is always square to them. */
  beside(x: number, y: number): [number, number, number] | null { const a = this.now.yaw; return this.spot(x * Math.cos(a), y - BLOCK, -x * Math.sin(a)); }
  private box(px: number, py: number, pz: number, size: number, side: number, who: number): Rect | null {
    const b = this.boxes[who]; if (!b) return null;
    const s0 = Math.round(side) % SIDES, over = s0 > SIDES / 2, k = (over ? SIDES - s0 : s0) * 4, u0 = over ? 255 - b[k + 2] : b[k], u1 = over ? 255 - b[k] : b[k + 2], a = Math.atan2(this.at[0] - px, this.at[2] - pz), out: number[][] = [];
    for (const u of [u0, u1]) for (const v of [b[k + 1], b[k + 3]]) { const s = (u / 255 - 0.5) * SPAN * size, q = this.spot(px + Math.cos(a) * s, ((1 - v / 255) * TALL - LOW) * size + py, pz - Math.sin(a) * s); if (!q) return null; out.push(q); }
    const xs = out.map((q) => q[0]), ys = out.map((q) => q[1]), x = Math.min(...xs), y = Math.min(...ys); return [x, y, Math.max(...xs) - x, Math.max(...ys) - y];
  }
}

/** Somebody from every side, and where they are in each picture. */
export interface Scan { sides: ImageBitmap; boxes: number[] }
const get = async (n: string) => { const r = await fetch(`/scans/${n}`); if (!r.ok) throw new Error(`no ${n}`); return r; };
export const fetchSides = async (name: string): Promise<ImageBitmap> => createImageBitmap(await (await get(`${name}.webp`)).blob(), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
/** A stride: how long it is, and where the head, the hip, a knee and an ankle are at every moment of it, in metres. */
export interface Stride { stride: number; joints: [number, number][][] }
let index: Promise<Record<string, number[]> & { walk: Stride }> | undefined;
const about = () => (index ??= get("statues.json").then((r) => r.json()));
export const fetchStride = async (): Promise<Stride> => (await about()).walk;
export async function fetchScan(who: number): Promise<Scan> {
  const [all, sides] = await Promise.all([about(), fetchSides(`${PEOPLE[who]}-statue`)]);
  return { sides, boxes: all[PEOPLE[who]] };
}
