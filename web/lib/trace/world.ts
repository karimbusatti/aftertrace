/**
 * THE WORLD.
 *
 * People standing still, and a camera that can go anywhere round them. Each is
 * a real person who was scanned, then photographed here from every side; only
 * those pictures are sent, never the scan. It is drawn as brightness and
 * person-or-not, the same two things the stage knows about a video, so every
 * effect treats them the way it treats a visitor.
 *
 * Out: how light a body is, whether it is a body, how light a thing is, dust.
 */
type GL = WebGL2RenderingContext;
type M4 = Float32Array;
export interface Person { who: number; x: number; z: number; turn: number; on: number }
/** Where the camera is: round, up, how far, what it looks at, and where on the page that is (-1 to 1). */
export interface Eye { yaw: number; pitch: number; far: number; x: number; y: number; z: number; sx: number; sy: number }
/** A box, or something round standing on end: its middle, its size, how light, and whether it is round. */
type Thing = [x: number, y: number, z: number, w: number, h: number, d: number, light: number, round: number];

/** Somebody walking with a folder, a man in a suit, a woman carrying a child, a woman in headphones. */
export const PEOPLE = ["d", "b", "c", "a"];
/** How the pictures are laid out: how many sides, in rows of nine, and how many metres one shows. */
const SIDES = 72, ACROSS = 9, DOWN = 8, SPAN = 1.1, TALL = 2.2, LOW = 0.1;
const FOV = 0.62, DUST = 70, FLOOR = 330;
export const TAN = Math.tan(FOV / 2);

/** A counter with a row of screens on it, that somebody stands behind. */
const ROOM: Thing[] = [
  [0, 0.56, 0, 1.25, 1.12, 0.4, 0, 0], [0, 0.20, 0.22, 1.25, 0.15, 0.04, 0.98, 0],
  ...Array.from({ length: 8 }, (_, i): Thing => [-0.45 + i * 0.128, 0.80, 0.22, 0.082, 0.10, 0.04, 0.92 - i * 0.105, 0]),
];
/** A block to stand on, a light over it, and two posts to be seen between. */
const STAND: Thing[] = [
  [0, -0.17, 0, 1.3, 0.34, 0.9, 0.7, 1], [0, 2.2, 0, 1.24, 0.26, 0.9, 0.74, 1], [-1.35, 1.0, 0.2, 0.05, 2.6, 0.05, 0.13, 1], [1.35, 1.0, -0.2, 0.05, 2.6, 0.05, 0.13, 1],
];

const HEAD = "#version 300 es\nprecision highp float; precision highp int; precision highp sampler2D;\n";
const BODY_VS = `${HEAD}
uniform mat4 uSee; uniform vec4 uStand; uniform vec2 uRight; out vec2 vAt; out float vFar;
void main() {
  vec2 k = vec2(gl_VertexID == 1 || gl_VertexID == 2 || gl_VertexID == 4 ? 1.0 : 0.0, gl_VertexID == 2 || gl_VertexID == 4 || gl_VertexID == 5 ? 1.0 : 0.0);
  float x = (k.x - 0.5) * ${SPAN}; vAt = vec2(k.x, 1.0 - k.y);
  gl_Position = uSee * vec4(uStand.x + uRight.x * x, uStand.w + k.y * ${TALL.toFixed(1)} - ${LOW}, uStand.z + uRight.y * x, 1.0); vFar = gl_Position.w;
}`;
const BODY_FS = `${HEAD}
uniform sampler2D uSides; uniform float uFace, uOn, uNear; in vec2 vAt; in float vFar; out vec4 o;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
vec4 from(float side) { side = mod(side, ${SIDES}.0); return texture(uSides, (vec2(mod(side, ${ACROSS}.0), floor(side / ${ACROSS}.0)) + clamp(vAt, 0.015, 0.985)) / vec2(${ACROSS}.0, ${DOWN}.0)); }
void main() {
  if (hash(floor(gl_FragCoord.xy * 0.5)) > uOn) discard;
  float s = floor(uFace), k = uFace - s; vec4 a = from(s), b = from(s + 1.0); float is = mix(a.a, b.a, k); if (is < 0.5) discard;
  float t = mix(a.r * a.a, b.r * b.a, k) / is;
  o = vec4(clamp(t * mix(1.0, 0.45, smoothstep(uNear + 0.7, uNear + 4.0, vFar)), 0.035, 1.0), 1.0, 0.0, 0.0);
}`;
const BOX_VS = `${HEAD}
uniform mat4 uSee; uniform vec3 uKey; uniform vec4 uAt[12], uSize[12]; uniform float uTurn; uniform vec4 uFront; out float vLight; out float vRound; out vec3 vIn;
void main() {
  int i = gl_VertexID % 6, f = gl_VertexID / 6; vec2 k = vec2(i == 1 || i == 2 || i == 4 ? 1.0 : -1.0, i == 2 || i == 4 || i == 5 ? 1.0 : -1.0);
  float s = f % 2 == 0 ? 1.0 : -1.0; vec3 n = f / 2 == 0 ? vec3(0.0, 0.0, s) : f / 2 == 1 ? vec3(s, 0.0, 0.0) : vec3(0.0, s, 0.0), p = f / 2 == 0 ? vec3(k, s) : f / 2 == 1 ? vec3(s, k.y, k.x) : vec3(k.x, s, k.y);
  float c = cos(uTurn), d = sin(uTurn); mat3 turn = mat3(c, 0.0, -d, 0.0, 1.0, 0.0, d, 0.0, c); vec4 at = uAt[gl_InstanceID], size = uSize[gl_InstanceID];
  vIn = p; vRound = size.w; vLight = at.w * (size.w > 0.5 ? 1.0 : 0.70 + 0.55 * max(0.0, dot(turn * n, uKey)));
  vec3 q = turn * (at.xyz + p * size.xyz * 0.5);
  // Something round looks the same from everywhere, so it always faces the camera.
  if (size.w > 0.5) { q = turn * at.xyz + vec3(uFront.x * p.x * size.x, p.y * size.y, uFront.y * p.x * size.x) * 0.5 + vec3(uFront.z, 0.0, uFront.w) * size.z * 0.5; if (f != 0) q = vec3(0.0); }
  gl_Position = uSee * vec4(q, 1.0);
}`;
const BOX_FS = `${HEAD}
in float vLight, vRound; in vec3 vIn; out vec4 o;
void main() { float t = min(1.0, vLight) * (vRound > 0.5 ? pow(max(0.0, 1.02 - vIn.x * vIn.x), 0.95) : 1.0); o = vec4(0.0, 0.0, t, t > 0.0 ? 0.0 : 0.02); }`;
const DUST_VS = `${HEAD}
uniform mat4 uSee; uniform float uTime, uOn, uLow; uniform vec2 uCells; out float vLight;
float hash(float n) { return fract(sin(n * 91.345) * 47453.545); }
void main() {
  float n = float(gl_VertexID), a = hash(n) * 6.2831853, r; vec3 at; float light;
  if (gl_VertexID < ${DUST}) { r = 0.9 + 3.6 * sqrt(hash(n + 1.0)); a += uTime * 0.05 * (0.4 + hash(n + 7.0)); at = vec3(cos(a) * r, 0.05 + 2.6 * fract(hash(n + 2.0) + uTime * 0.012), sin(a) * r); light = 0.08 + 0.55 * hash(n + 3.0); }
  // Every so often something goes out across the floor.
  else { r = 0.5 + 4.6 * sqrt(hash(n + 1.0)); float w = mod(uTime * 1.3, 6.4) - r; at = vec3(cos(a) * r, uLow, sin(a) * r); light = 0.08 + 0.72 * hash(n + 3.0) + 0.5 * exp(-w * w * 16.0); }
  vec4 q = uSee * vec4(at, 1.0);
  // One speck is one character: it goes in the middle of whichever cell it is in.
  if (q.w > 0.0) q.xy = ((floor((q.xy / q.w * 0.5 + 0.5) * uCells) + 0.5) / uCells * 2.0 - 1.0) * q.w;
  gl_Position = q; gl_PointSize = 2.0; vLight = min(1.0, light) * uOn;
}`;
const DUST_FS = `${HEAD}in float vLight; out vec4 o; void main() { if (vLight < 0.05) discard; o = vec4(0.0, 0.0, 0.0, vLight); }`;

const mul = (a: M4, b: M4): M4 => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; };

export class World {
  eye: Eye = { yaw: 0, pitch: 0, far: 5, x: 0, y: 0.95, z: 0, sx: 0, sy: 0 };
  people: Person[] = [];
  /** What else is there, and how far the block and everything on it has turned. */
  set: "" | "room" | "stand" = ""; table = 0;
  /** Below this line on the page, css px, the first of them is somebody else. */
  cut = 1e5; below = 0;
  dust = 1;
  readonly out: WebGLTexture;
  private fbo: WebGLFramebuffer; private depth: WebGLRenderbuffer; private w = 1; private h = 1;
  private sides: (WebGLTexture | undefined)[] = []; private boxes: number[][] = [];
  private see: M4 = new Float32Array(16); private at: [number, number, number] = [0, 0, 1]; private page = [1, 1];
  private p: Record<"body" | "box" | "dust", WebGLProgram>; private places = new Map<string, WebGLUniformLocation | null>();
  private none: WebGLVertexArrayObject;

  constructor(private gl: GL) {
    const make = (vs: string, fs: string) => {
      const p = gl.createProgram()!;
      for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) { const s = gl.createShader(t)!; gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(`world: ${gl.getShaderInfoLog(s)}`); gl.attachShader(p, s); gl.deleteShader(s); }
      gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`world: ${gl.getProgramInfoLog(p)}`);
      return p;
    };
    this.p = { body: make(BODY_VS, BODY_FS), box: make(BOX_VS, BOX_FS), dust: make(DUST_VS, DUST_FS) };
    this.out = gl.createTexture()!; this.fbo = gl.createFramebuffer()!; this.depth = gl.createRenderbuffer()!; this.none = gl.createVertexArray()!;
  }
  private u(p: keyof World["p"], n: string): WebGLUniformLocation | null { const k = p + n; if (!this.places.has(k)) this.places.set(k, this.gl.getUniformLocation(this.p[p], n)); return this.places.get(k)!; }

  /** The floor. The first of them stands on the block, if there is one. */
  private get low(): number { return this.set === "stand" ? -0.26 : 0; }
  has(who: number): boolean { return !!this.sides[who]; }

  /** What was fetched, handed to the graphics card. */
  add(who: number, scan: Scan): void {
    const gl = this.gl, t = gl.createTexture()!; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE_ALPHA, gl.LUMINANCE_ALPHA, gl.UNSIGNED_BYTE, scan.sides);
    // Any smaller than a quarter, and one side would run into the next.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, 2); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.sides[who] = t; this.boxes[who] = scan.boxes;
  }

  resize(w: number, h: number, page: [number, number]): void {
    this.page = page; if (w === this.w && h === this.h) return;
    const gl = this.gl; this.w = w; this.h = h;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.out); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.depth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
  }

  private look(): void {
    const e = this.eye, cy = Math.cos(e.yaw), sy = Math.sin(e.yaw), cp = Math.cos(e.pitch), sp = Math.sin(e.pitch);
    const f = [sy * cp, sp, cy * cp], at: [number, number, number] = [e.x + f[0] * e.far, e.y + f[1] * e.far, e.z + f[2] * e.far];
    const r = [cy, 0, -sy], u = [-sy * sp, cp, -cy * sp], dot = (a: number[]) => -(a[0] * at[0] + a[1] * at[1] + a[2] * at[2]);
    const V = new Float32Array([r[0], u[0], f[0], 0, r[1], u[1], f[1], 0, r[2], u[2], f[2], 0, dot(r), dot(u), dot(f), 1]);
    const n = 0.08, z = 60, a = this.page[0] / this.page[1];
    // Upside down on purpose: the first row of what comes out is the top of the page.
    const P = new Float32Array([1 / (TAN * a), 0, 0, 0, 0, -1 / TAN, 0, 0, -e.sx, e.sy, (z + n) / (n - z), -1, 0, 0, (2 * z * n) / (n - z), 0]);
    this.see = mul(P, V); this.at = at;
  }
  /** Which side of somebody the camera is on. */
  private side(p: Person): number { const a = Math.atan2(this.at[0] - p.x, this.at[2] - p.z) - p.turn; return ((a / 6.2831853 % 1) + 1) % 1 * SIDES; }

  draw(time: number): void {
    const gl = this.gl, e = this.eye, { body, box, dust } = this.p, cy = Math.cos(e.yaw), sy = Math.sin(e.yaw); this.look();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.out, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.depth); gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.viewport(0, 0, this.w, this.h); gl.depthMask(true); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.activeTexture(gl.TEXTURE0);
    gl.bindVertexArray(this.none);
    gl.useProgram(body); gl.uniformMatrix4fv(this.u("body", "uSee"), false, this.see); gl.uniform2f(this.u("body", "uRight"), cy, -sy); gl.uniform1i(this.u("body", "uSides"), 0); gl.uniform1f(this.u("body", "uNear"), e.far);
    const one = (p: Person, who: number) => {
      const t = this.sides[who] ?? this.sides.find(Boolean); if (!t || p.on <= 0) return;
      gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform4f(this.u("body", "uStand"), p.x, 0, p.z, p === this.people[0] ? 0 : this.low); gl.uniform1f(this.u("body", "uOn"), p.on); gl.uniform1f(this.u("body", "uFace"), this.side(p)); gl.drawArrays(gl.TRIANGLES, 0, 6);
    };
    const line = Math.round((this.cut / this.page[1]) * this.h);
    this.people.forEach((p, i) => {
      if (i || line >= this.h) { one(p, p.who); return; }
      gl.enable(gl.SCISSOR_TEST);
      if (line > 0) { gl.scissor(0, 0, this.w, line); one(p, p.who); } gl.scissor(0, Math.max(0, line), this.w, this.h - Math.max(0, line)); one(p, this.below);
      gl.disable(gl.SCISSOR_TEST);
    });
    if (this.set) {
      const things = this.set === "room" ? ROOM : STAND, l = Math.hypot(0.66, 0.56, 0.5), x = -0.66 / l, z = 0.5 / l;
      gl.useProgram(box); gl.uniformMatrix4fv(this.u("box", "uSee"), false, this.see); gl.uniform1f(this.u("box", "uTurn"), this.set === "room" ? 0 : this.table); gl.uniform4f(this.u("box", "uFront"), cy, -sy, sy, cy); gl.uniform3f(this.u("box", "uKey"), x * cy + z * sy, 0.56 / l, z * cy - x * sy);
      // A post goes out on its way past the front, so that it never cuts anybody in two.
      const ct = Math.cos(this.table), st = Math.sin(this.table), past = (t: Thing) => (this.set === "room" || !t[0] ? 1 : Math.min(1, Math.max(0, 0.9 - 1.8 * ((t[0] * ct + t[2] * st) * sy + (t[2] * ct - t[0] * st) * cy) / Math.hypot(t[0], t[2]))));
      gl.uniform4fv(this.u("box", "uAt"), things.flatMap((t) => [t[0], t[1], t[2], t[6] * past(t)])); gl.uniform4fv(this.u("box", "uSize"), things.flatMap((t) => (past(t) < 0.3 ? [0, 0, 0, 0] : [t[3], t[4], t[5], t[7]])));
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, things.length);
    }
    if (this.dust > 0) {
      gl.useProgram(dust); gl.depthMask(false); gl.colorMask(false, false, false, true);
      gl.uniformMatrix4fv(this.u("dust", "uSee"), false, this.see); gl.uniform1f(this.u("dust", "uTime"), time); gl.uniform2f(this.u("dust", "uCells"), this.w / 2, this.h / 2); gl.uniform1f(this.u("dust", "uOn"), this.dust); gl.uniform1f(this.u("dust", "uLow"), this.low);
      gl.drawArrays(gl.POINTS, 0, DUST + FLOOR); gl.colorMask(true, true, true, true); gl.depthMask(true);
    }
    gl.disable(gl.DEPTH_TEST);
  }

  /** How much of the page somebody takes up, css px: left, top, width, height. */
  extent(i: number): [number, number, number, number] | null {
    const p = this.people[i]; if (!p || p.on < 0.5) return null;
    const b = this.boxes[i === 0 && this.cut < this.page[1] * 0.5 ? this.below : p.who]; if (!b) return null;
    const k = (Math.round(this.side(p)) % SIDES) * 4, m = this.see, cy = Math.cos(this.eye.yaw), sy = Math.sin(this.eye.yaw), out: number[][] = [];
    for (const [u, v] of [[b[k], b[k + 1]], [b[k + 2], b[k + 3]]]) {
      const s = (u / 255 - 0.5) * SPAN, x = p.x + cy * s, y = (1 - v / 255) * TALL - LOW + (i ? this.low : 0), z = p.z - sy * s, w = m[3] * x + m[7] * y + m[11] * z + m[15]; if (w < 0.1) return null;
      out.push([((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * this.page[0], ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5) * this.page[1]]);
    }
    return [out[0][0], out[0][1], out[1][0] - out[0][0], out[1][1] - out[0][1]];
  }
}

/** Somebody from every side, and where they are in each picture. */
export interface Scan { sides: ImageBitmap; boxes: number[] }
let index: Promise<Record<string, number[]>> | undefined;
export async function fetchScan(who: number): Promise<Scan> {
  const get = async (n: string) => { const r = await fetch(`/scans/${n}`); if (!r.ok) throw new Error(`no ${n}`); return r; };
  const [all, sides] = await Promise.all([(index ??= get("scans.json").then((r) => r.json())), get(`${PEOPLE[who]}.webp`).then((r) => r.blob()).then((b) => createImageBitmap(b, { premultiplyAlpha: "none", colorSpaceConversion: "none" }))]);
  return { sides, boxes: all[PEOPLE[who]] };
}
