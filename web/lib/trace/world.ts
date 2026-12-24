/**
 * THE WORLD.
 *
 * Somebody standing still, in the round, and a camera that can go anywhere
 * round them. It is drawn as brightness and person-or-not, the same two things
 * the stage knows about a video, so every effect treats them the way it treats
 * a visitor. The name stands in front of them, and closes round them as a ring.
 *
 * Out: how light a body is, whether it is a body, how light a letter is, dust.
 */
type GL = WebGL2RenderingContext;
type M4 = Float32Array;
export interface Person { who: number; x: number; z: number; turn: number; on: number }
/** Where the camera is: round, up, how far, what it looks at, and where on the page that is (-1 to 1). */
export interface Eye { yaw: number; pitch: number; far: number; x: number; y: number; z: number; sx: number; sy: number }
interface Body { vao: WebGLVertexArrayObject; count: number; skin: WebGLTexture; hull: Float32Array }

export const PEOPLE = ["hood", "coat", "denim"];
const FOV = 0.62, RINGS = 13, DUST = 420, SLICES = 9, BENDS = 120;
export const TAN = Math.tan(FOV / 2);

const HEAD = "#version 300 es\nprecision highp float; precision highp int; precision highp sampler2D;\n";
const BODY_VS = `${HEAD}
layout(location = 0) in vec3 aAt; layout(location = 1) in vec3 aFace; layout(location = 2) in vec2 aSkin;
uniform mat4 uSee; uniform vec4 uStand; out vec3 vAt, vFace; out vec2 vSkin;
void main() {
  float c = cos(uStand.w), s = sin(uStand.w); mat3 turn = mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
  vAt = turn * (aAt * 2.0479375) + uStand.xyz; vFace = turn * aFace; vSkin = aSkin; gl_Position = uSee * vec4(vAt, 1.0);
}`;
const BODY_FS = `${HEAD}
uniform sampler2D uSkin; uniform vec3 uEye, uKey, uFill; uniform float uOn, uNear, uScanAt; in vec3 vAt, vFace; in vec2 vSkin; out vec4 o;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
void main() {
  if (hash(floor(gl_FragCoord.xy * 0.5)) > uOn) discard;
  vec3 n = normalize(vFace), skin = texture(uSkin, vSkin).rgb, e = uEye - vAt; float far = length(e); e /= far;
  // The folds of the cloth, leaning on how the picture lies on the body.
  vec3 px = dFdx(vAt), py = dFdy(vAt); vec2 ux = dFdx(vSkin), uy = dFdy(vSkin); float d = ux.x * uy.y - ux.y * uy.x;
  bool head = vSkin.x > 0.75;
  if (!head && abs(d) > 1e-12) { vec3 t = normalize((px * uy.y - py * ux.y) / d), b = normalize((py * ux.x - px * uy.x) / d); vec2 f = (skin.gb * 2.0 - 1.0) * 2.6; n = normalize(n + t * f.x - b * f.y); }
  float key = pow(max(0.0, dot(n, uKey) * 0.90 + 0.10), 1.35), fill = max(0.0, dot(n, uFill)), rim = pow(1.0 - max(0.0, dot(n, e)), 3.0);
  float t = (0.03 + 1.0 * key + 0.13 * fill) * (head ? 0.7 : mix(0.60, 1.10, smoothstep(0.05, 0.75, skin.r))) + rim * 0.30;
  // There is nobody in there: a face is only ever a shape.
  if (head) t = min(t * 0.34, 0.24);
  t *= mix(1.0, 0.5, smoothstep(uNear + 0.6, uNear + 3.4, far));
  t += exp(-abs(vAt.y - uScanAt) * 26.0) * 0.6;
  o = vec4(clamp(t, 0.035, 1.0), 1.0, 0.0, 0.0);
}`;
const WORD_VS = `${HEAD}
uniform mat4 uSee; uniform vec4 uSheet; uniform vec3 uBend; out vec2 vAt; out float vIn;   // sheet: wide, high, middle, front. bend: how far round, turned, thick
void main() {
  int q = gl_VertexID % 6, i = gl_VertexID / 6; vec2 k = vec2(q == 1 || q == 2 || q == 4 ? 1.0 : 0.0, q == 2 || q == 4 || q == 5 ? 1.0 : 0.0);
  vec2 p = vec2((float(i) + k.x) / ${BENDS}.0, k.y); float f = float(gl_InstanceID) / ${SLICES - 1}.0, away = -f * uBend.z;
  float R = uSheet.x / 6.2831853, r = R / max(uBend.x, 1e-3), a = (p.x - 0.5) * uSheet.x / r;
  vec3 at = vec3((r + away) * sin(a), uSheet.z + (0.5 - p.y) * uSheet.y, uSheet.w - r + (r + away) * cos(a));
  float c = cos(uBend.y), s = sin(uBend.y); at.xz = vec2(c * at.x + s * at.z, -s * at.x + c * at.z);
  vAt = p; vIn = f; gl_Position = uSee * vec4(at, 1.0);
}`;
const WORD_FS = `${HEAD}
uniform sampler2D uWord; uniform vec2 uView; uniform float uTime, uBack, uGone; in vec2 vAt; in float vIn; out vec4 o;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
void main() {
  float w = texture(uWord, vAt).r; if (w < 0.5 || hash(floor(gl_FragCoord.xy * 0.5) * 0.37) < uGone) discard;
  vec2 px = vAt * uView; float t = mix(0.42, 0.72 + 0.28 * (0.5 + 0.5 * sin(px.x * 0.008 + px.y * 0.013 - uTime * 2.4)), smoothstep(0.5, 0.95, w));
  o = vec4(0.0, 0.0, clamp(vIn < 0.01 ? t * mix(1.0, 0.52, uBack) : mix(0.30, 0.10, vIn), 0.04, 1.0), 0.0);
}`;
const DUST_VS = `${HEAD}
uniform mat4 uSee; uniform float uTime, uSize, uOn; out float vLight;
float hash(float n) { return fract(sin(n * 91.345) * 47453.545); }
void main() {
  int i = gl_VertexID; vec3 at; float light;
  if (i < ${DUST}) {
    float n = float(i), a = hash(n) * 6.2831853 + uTime * 0.05 * (0.4 + hash(n + 7.0)), r = 0.8 + 4.2 * sqrt(hash(n + 1.0));
    at = vec3(cos(a) * r, 0.05 + 3.1 * fract(hash(n + 2.0) + uTime * 0.012), sin(a) * r); light = 0.10 + 0.34 * hash(n + 3.0);
  } else {
    // The floor is a target. Every so often something goes out across it.
    int j = i - ${DUST}, k = 0, n = 26; for (; k < ${RINGS - 1} && j >= n; k++) { j -= n; n += 14; }
    float r = 0.42 + float(k) * 0.27, a = float(j) / float(n) * 6.2831853, w = mod(uTime * 1.15, 5.4) - r;
    at = vec3(cos(a) * r, 0.0, sin(a) * r); light = (0.16 + 0.80 * exp(-w * w * 20.0)) * smoothstep(4.2, 1.8, r);
  }
  gl_Position = uSee * vec4(at, 1.0); gl_PointSize = uSize; vLight = light * uOn;
}`;
const DUST_FS = `${HEAD}in float vLight; out vec4 o; void main() { if (vLight < 0.05) discard; o = vec4(0.0, 0.0, 0.0, vLight); }`;
const POINTS = (() => { let n = DUST; for (let k = 0; k < RINGS; k++) n += 26 + k * 14; return n; })();

const mul = (a: M4, b: M4): M4 => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; };

export class World {
  eye: Eye = { yaw: 0, pitch: 0, far: 5, x: 0, y: 0.95, z: 0, sx: 0, sy: 0 };
  people: Person[] = [{ who: 0, x: 0, z: 0, turn: 0, on: 1 }];
  /** The name: how far it has closed, how far the ring has turned, how much of it has gone, and how wide the sheet it is on is. */
  bend = 0; ring = 0; gone = 1; wide = 9.4; middle = 1.25;
  dust = 1; scan = -9;
  readonly out: WebGLTexture;
  private fbo: WebGLFramebuffer; private depth: WebGLRenderbuffer; private w = 1; private h = 1;
  private bodies: (Body | undefined)[] = []; private see: M4 = new Float32Array(16); private page = [1, 1];
  private p: Record<"body" | "word" | "dust", WebGLProgram>; private at = new Map<string, WebGLUniformLocation | null>();
  private none: WebGLVertexArrayObject;

  constructor(private gl: GL) {
    const make = (vs: string, fs: string) => {
      const p = gl.createProgram()!;
      for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) { const s = gl.createShader(t)!; gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(`world: ${gl.getShaderInfoLog(s)}`); gl.attachShader(p, s); gl.deleteShader(s); }
      gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`world: ${gl.getProgramInfoLog(p)}`);
      return p;
    };
    this.p = { body: make(BODY_VS, BODY_FS), word: make(WORD_VS, WORD_FS), dust: make(DUST_VS, DUST_FS) };
    this.out = gl.createTexture()!; this.fbo = gl.createFramebuffer()!; this.depth = gl.createRenderbuffer()!; this.none = gl.createVertexArray()!;
  }
  private u(p: keyof World["p"], n: string): WebGLUniformLocation | null { const k = p + n; if (!this.at.has(k)) this.at.set(k, this.gl.getUniformLocation(this.p[p], n)); return this.at.get(k)!; }

  has(who: number): boolean { return !!this.bodies[who]; }

  /** What was fetched, handed to the graphics card. */
  add(who: number, raw: ArrayBuffer, skin: ImageBitmap): void {
    const gl = this.gl, d = new DataView(raw), points = d.getUint32(0, true), count = d.getUint32(4, true), vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(raw, 8, points * 16), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.SHORT, true, 16, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.BYTE, true, 16, 8);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.UNSIGNED_SHORT, true, 16, 12);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint8Array(raw, 8 + points * 16, count * 2), gl.STATIC_DRAW);
    gl.bindVertexArray(this.none);
    const t = gl.createTexture()!; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, skin); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    // Enough of its points to know how much of the page it takes up.
    const step = Math.max(1, Math.floor(points / 160)), hull: number[] = []; for (let i = 0; i < points; i += step) for (let a = 0; a < 3; a++) hull.push(d.getInt16(8 + i * 16 + a * 2, true) / 16000);
    this.bodies[who] = { vao, count, skin: t, hull: new Float32Array(hull) };
  }

  resize(w: number, h: number, page: [number, number]): void {
    this.page = page; if (w === this.w && h === this.h) return;
    const gl = this.gl; this.w = w; this.h = h;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.out); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.depth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
  }

  /** From how far the sheet with the name on it fills the page exactly. */
  get start(): number { const [w, h] = this.page; return (this.wide * h) / w / 2 / TAN + this.wide / 6.2831853; }

  private look(): [number, number, number] {
    const e = this.eye, cy = Math.cos(e.yaw), sy = Math.sin(e.yaw), cp = Math.cos(e.pitch), sp = Math.sin(e.pitch);
    const f = [sy * cp, sp, cy * cp], at: [number, number, number] = [e.x + f[0] * e.far, e.y + f[1] * e.far, e.z + f[2] * e.far];
    const r = [cy, 0, -sy], u = [-sy * sp, cp, -cy * sp], dot = (a: number[]) => -(a[0] * at[0] + a[1] * at[1] + a[2] * at[2]);
    const V = new Float32Array([r[0], u[0], f[0], 0, r[1], u[1], f[1], 0, r[2], u[2], f[2], 0, dot(r), dot(u), dot(f), 1]);
    const n = 0.08, z = 60, a = this.page[0] / this.page[1];
    // Upside down on purpose: the first row of what comes out is the top of the page.
    const P = new Float32Array([1 / (TAN * a), 0, 0, 0, 0, -1 / TAN, 0, 0, -e.sx, e.sy, (z + n) / (n - z), -1, 0, 0, (2 * z * n) / (n - z), 0]);
    this.see = mul(P, V); return at;
  }

  draw(time: number, word: WebGLTexture): void {
    const gl = this.gl, eye = this.look(), e = this.eye, { body, word: W, dust } = this.p;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.out, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.depth); gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.viewport(0, 0, this.w, this.h); gl.depthMask(true); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.activeTexture(gl.TEXTURE0);
    const cy = Math.cos(e.yaw), sy = Math.sin(e.yaw), light = (x: number, y: number, z: number): [number, number, number] => { const l = Math.hypot(x, y, z); return [(x * cy + z * sy) / l, y / l, (z * cy - x * sy) / l]; };
    gl.useProgram(body); gl.uniformMatrix4fv(this.u("body", "uSee"), false, this.see); gl.uniform3f(this.u("body", "uEye"), ...eye); gl.uniform3f(this.u("body", "uKey"), ...light(-0.72, 0.52, 0.52)); gl.uniform3f(this.u("body", "uFill"), ...light(0.9, 0.1, 0.2));
    gl.uniform1i(this.u("body", "uSkin"), 0); gl.uniform1f(this.u("body", "uNear"), e.far); gl.uniform1f(this.u("body", "uScanAt"), this.scan);
    for (const p of this.people) {
      const b = this.bodies[p.who]; if (!b || p.on <= 0) continue;
      gl.bindTexture(gl.TEXTURE_2D, b.skin); gl.uniform4f(this.u("body", "uStand"), p.x, 0, p.z, p.turn); gl.uniform1f(this.u("body", "uOn"), p.on);
      gl.bindVertexArray(b.vao); gl.drawElements(gl.TRIANGLES, b.count, gl.UNSIGNED_SHORT, 0);
    }
    gl.bindVertexArray(this.none);
    if (this.gone < 1) {
      const high = (this.wide * this.page[1]) / this.page[0], R = this.wide / 6.2831853;
      gl.useProgram(W); gl.bindTexture(gl.TEXTURE_2D, word); gl.uniform1i(this.u("word", "uWord"), 0); gl.uniformMatrix4fv(this.u("word", "uSee"), false, this.see);
      gl.uniform4f(this.u("word", "uSheet"), this.wide, high, this.middle, R); gl.uniform3f(this.u("word", "uBend"), this.bend, this.ring, 0.2 * Math.min(1, this.bend * 4) + 0.001);
      gl.uniform2f(this.u("word", "uView"), this.page[0], this.page[1]); gl.uniform1f(this.u("word", "uTime"), time); gl.uniform1f(this.u("word", "uBack"), this.bend); gl.uniform1f(this.u("word", "uGone"), this.gone);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, BENDS * 6, SLICES);
    }
    if (this.dust > 0) {
      gl.useProgram(dust); gl.depthMask(false); gl.colorMask(false, false, false, true);
      gl.uniformMatrix4fv(this.u("dust", "uSee"), false, this.see); gl.uniform1f(this.u("dust", "uTime"), time); gl.uniform1f(this.u("dust", "uSize"), 2); gl.uniform1f(this.u("dust", "uOn"), this.dust);
      gl.drawArrays(gl.POINTS, 0, POINTS); gl.colorMask(true, true, true, true); gl.depthMask(true);
    }
    gl.disable(gl.DEPTH_TEST);
  }

  /** How much of the page somebody takes up, css px: left, top, width, height. */
  extent(i: number): [number, number, number, number] | null {
    const p = this.people[i], b = p && this.bodies[p.who]; if (!b || p.on < 0.5) return null;
    const m = this.see, c = Math.cos(p.turn), s = Math.sin(p.turn), h = b.hull; let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let k = 0; k < h.length; k += 3) {
      const x = c * h[k] + s * h[k + 2] + p.x, y = h[k + 1], z = -s * h[k] + c * h[k + 2] + p.z, w = m[3] * x + m[7] * y + m[11] * z + m[15]; if (w < 0.1) continue;
      const X = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * this.page[0], Y = ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5) * this.page[1];
      x0 = Math.min(x0, X); x1 = Math.max(x1, X); y0 = Math.min(y0, Y); y1 = Math.max(y1, Y);
    }
    return x1 > x0 ? [x0, y0, x1 - x0, y1 - y0] : null;
  }
  /** Where a height on the middle person is on the page, css px. */
  height(y: number): number { const m = this.see, w = m[7] * y + m[15]; return ((m[5] * y + m[13]) / w * 0.5 + 0.5) * this.page[1]; }
}

/** One person, fetched. */
export async function fetchPerson(who: number, on: (share: number) => void = () => {}): Promise<[ArrayBuffer, ImageBitmap]> {
  const get = async (ext: string) => { const r = await fetch(`/people/${PEOPLE[who]}.${ext}`); if (!r.ok) throw new Error(`no ${PEOPLE[who]}`); return r; };
  let n = 0; const one = <T,>(v: T): T => { on(++n / 2); return v; };
  return Promise.all([get("bin").then((r) => r.arrayBuffer()).then(one), get("webp").then((r) => r.blob()).then((b) => createImageBitmap(b)).then(one)]);
}
