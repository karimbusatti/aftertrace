/**
 * THE STAGE.
 *
 * One page of characters, looking at people. It never draws the video: what
 * comes in is brightness and where the people are, kept for two seconds, and
 * what goes out is characters.
 *
 * The more it knows, the sharper it gets. There are five sizes of character,
 * each half as large as the one before, and every place on the page has the one
 * that goes with how much attention is paid to it: a block of characters that is
 * looked at comes apart into four, and each of those into four again.
 *
 *   WORLD  somebody in the round, for when there is no video (world.ts)
 *   SENSE  one more layer of memory: brightness, and person or not
 *   STATE  what persists: where somebody was, which way they moved, what held
 *   LOOK   one character per cell. Each tracked box can have its own effect
 *   INK    draws the characters, and the lines round whoever is being followed
 *
 * Between two scenes the characters are let go on the CPU, fall, lie in a
 * heap and are picked up again as whatever comes next, so there is never a cut.
 */

import { Points } from "./points";
import { Reel } from "./reel";
import { World } from "./world";

/** Every character there is. The first of them is nothing. */
const GLYPHS = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i)).join("");
/** How many shades are told apart, and how many characters each can be. Which is which is measured from the letters themselves. */
const SHADES = 64, EACH = 8, CURVE = 1.18;
const G = (c: string) => Math.max(0, GLYPHS.indexOf(c));
/** What the letters turn into on their way up, one after another, all of them together. */
const WAVES = ["", "^*~", "/|", "\\|", "\\=", "=+", "+!"].map((w) => Array.from(w).map(G));
const f1 = (v: number) => v.toFixed(1);
/** The sizes: 0 is what words are written in, 2 is a quarter of that, -2 four times it. */
const SIZES = [-2, -1, 0, 1, 2], FINEST = 2, WIDE_ATLAS = 16;

export const NOTHING = 0, NAME = 1, WATCH = 2, THROUGH = 3;
export const FAINT = -1;
/** One layer more than is remembered: the moment the camera left. */
const SIDE = 256, DEPTH = 64, LEFT = 99, STEP = 1 / 30, BOXES = 8;

const WX = 80, WY = 50, HAND = 15, ROUGH = 8;

const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp sampler2DArray;
`;
const QUAD = `${HEAD}void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;

const SENSE = `${HEAD}
uniform sampler2D uVideo, uMask; uniform float uPacked, uWhole; uniform vec4 uRect; uniform vec2 uGrid;
out vec4 o;
vec2 film(vec2 uv) {
  if (uPacked > 1.5) { vec2 at = (uRect.xy + uv * uRect.zw) / uGrid; return at.x < 0.0 || at.y < 0.0 || at.x > 1.0 || at.y > 1.0 ? vec2(0.0) : textureLod(uVideo, at, 1.0).rg; }
  if (uPacked > 0.5) { float x = clamp(uv.x, 0.002, 0.998) * 0.5; return vec2(texture(uVideo, vec2(x, uv.y)).g, texture(uVideo, vec2(x + 0.5, uv.y)).g); }
  return vec2(dot(texture(uVideo, uv).rgb, vec3(0.299, 0.587, 0.114)), max(uWhole, texture(uMask, uv).r));
}
void main() {
  vec2 s = vec2(0.0);
  for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) s += film((gl_FragCoord.xy + (vec2(float(i), float(j)) - 0.5) * 0.5) / ${f1(SIDE)});
  o = vec4(s / 4.0, 0.0, 1.0);
}`;

/** What is in front of the camera now is looked at directly: it is sharper than remembering it. Every character sees exactly what is under it. */
const DIRECT = `
vec2 film(vec2 uv, float lv) {
  if (uReal > 0.5) return textureLod(uWorld, (uRect.xy + uv * uRect.zw) / uGrid, ${f1(FINEST)} - lv).rg;
  if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) return vec2(0.0);
  float l = max(0.0, uFilmLod - lv);
  if (uPacked > 0.5) { float m = 0.002 * exp2(l), x = clamp(uv.x, m, 1.0 - m) * 0.5; return vec2(textureLod(uVideo, vec2(x, uv.y), l).g, textureLod(uVideo, vec2(x + 0.5, uv.y), l).g); }
  return vec2(dot(textureLod(uVideo, uv, l).rgb, vec3(0.299, 0.587, 0.114)), max(uWhole, texture(uMask, uv).r));
}`;
const memory = (direct: boolean): string => `
uniform sampler2DArray uHist; uniform int uHead;${direct ? DIRECT : ""}
vec2 past(vec2 uv, int age) {
${direct ? "  if (age == 0) return film(uv, uLv);" : ""}
  if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) return vec2(0.0);
  int k = uHead - clamp(age, 0, ${DEPTH - 2});
  return texture(uHist, vec3(uv, float(age == ${LEFT} ? ${DEPTH} : k < 0 ? k + ${DEPTH} : k))).rg;
}`;

const STATE = `${HEAD}${memory(false)}
uniform sampler2D uS0, uS1; uniform float uFade;
layout(location = 0) out vec4 s0;   // presence, last tone, motion, direction
layout(location = 1) out vec4 s1;   // how long a point has held, how strong it is, person or not
const float T = 1.0 / ${f1(SIDE)};
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy); vec2 uv = gl_FragCoord.xy * T;
  vec4 a = texelFetch(uS0, c, 0), b = texelFetch(uS1, c, 0);
  vec2 now = past(uv, 0);
  float here = step(0.5, now.y);
  // Lucas-Kanade over a small window: which way did this patch actually go?
  float xx = 0.0, yy = 0.0, xy = 0.0, xt = 0.0, yt = 0.0;
  if (now.y > 0.2) for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
    vec2 q = uv + vec2(float(i), float(j)) * T * 1.5;
    float gx = (past(q + vec2(T, 0.0), 1).x - past(q - vec2(T, 0.0), 1).x) * 0.5;
    float gy = (past(q + vec2(0.0, T), 1).x - past(q - vec2(0.0, T), 1).x) * 0.5;
    float gt = past(q, 0).x - past(q, 3).x;
    xx += gx * gx; yy += gy * gy; xy += gx * gy; xt += gx * gt; yt += gy * gt;
  }
  float det = xx * yy - xy * xy + 1e-6;
  vec2 v = vec2(xy * yt - yy * xt, xy * xt - xx * yt) / det;
  float m = clamp(length(v) / 3.0, 0.0, 1.0) * smoothstep(0.0008, 0.006, xx + yy) * here;
  float keep = max(0.0, a.b * 0.94 - 0.006);
  float dir = m > keep * 0.8 && m > 0.03 ? atan(v.y, v.x) / 6.2831853 + 0.5 : a.a;
  float gx = past(uv + vec2(T * 2.0, 0.0), 0).x - past(uv - vec2(T * 2.0, 0.0), 0).x;
  float gy = past(uv + vec2(0.0, T * 2.0), 0).x - past(uv - vec2(0.0, T * 2.0), 0).x;
  float corner = min(abs(gx), abs(gy)) * here;
  s0 = vec4(here > 0.5 ? 1.0 : max(0.0, a.r - uFade), here > 0.5 ? now.x : a.g, max(m, keep), dir);
  s1 = vec4(corner > 0.02 ? min(1.0, b.r + 1.0 / 255.0) : max(0.0, b.r - 6.0 / 255.0), min(1.0, corner * 5.0), here, 1.0);
}`;

const PLACE = `
uniform vec4 uRect; uniform vec2 uView, uPan; uniform float uDolly, uMirror;
vec2 place(vec2 px) { vec2 c = uView * 0.5; vec2 uv = ((px - c) / uDolly + c + uPan - uRect.xy) / uRect.zw; if (uMirror > 0.5) uv.x = 1.0 - uv.x; return uv; }`;

const LOOK = `${HEAD}${PLACE}
uniform sampler2D uS0, uS1, uWord, uCaption, uWorld, uWake, uVideo, uMask; uniform vec2 uGrid; uniform float uReal, uLeftReal, uApart, uPacked, uWhole, uFilmLod, uWordLod;   // somebody in the round: their light is real, and does not have to be guessed
uniform float uLv;                         // which of the sizes is being drawn
${memory(true)}
uniform vec2 uCell, uBase, uFrom; uniform float uTime; uniform ivec3 uGiant;
uniform sampler2D uRamp; uniform int uScene;
uniform vec4 uQuiet[2];                    // where the words are; characters keep out
uniform float uScan;                       // css px; nothing has been seen below it yet
uniform vec4 uZoom;                        // the way in: focus px, scale, how far what is behind shows (2: nothing else is left)
uniform vec4 uLeft, uLeftBox; uniform vec3 uLeftAt; uniform float uLeftDim;   // the moment the camera left, and whoever it goes through
uniform int uLookA, uLookB; uniform float uTurn, uSplit;   // the effect everybody is under, and where on the page it changes
uniform int uBoxes, uBoxLook[${BOXES}], uBoxId[${BOXES}]; uniform vec4 uBox[${BOXES}];
uniform float uAlter[8], uDim, uKept;
uniform float uForce, uSharp, uBoxSharp[${BOXES}]; uniform vec3 uFront;   // how sharp: one size for everything, everybody, whoever is in a box; above and below a line
uniform vec4 uLens, uRough[${ROUGH}]; uniform float uRoughTo[${ROUGH}];     // where somebody is looking: css px, how wide, how much sharper. And what is not shown
out vec4 o;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }

float lit(vec2 uv, int age);
/** Whoever the camera goes through: how light, and whether they are the one. */
vec2 ahead(vec2 px) {
  vec2 at = uZoom.xy + (px - uZoom.xy) / uZoom.z, uv = ((at - uView * 0.5) / uLeftAt.z + uView * 0.5 + uLeftAt.xy - uLeft.xy) / uLeft.zw, b = (uv - uLeftBox.xy) / uLeftBox.zw;
  float full = lit(uv, ${LEFT}); return vec2(full, full > 0.0 && b.x > -0.03 && b.y > -0.03 && b.x < 1.03 && b.y < 1.03 ? 1.0 : 0.0);
}
/** How sharp a block of the page wants to be. Where there is nobody that is 0. */
float want(vec2 at, float lv) {
  float here;
  if (uScene == ${NAME} && uZoom.w < 0.6) here = textureLod(uWord, (uZoom.xy + (at - uZoom.xy) / uZoom.z) / uView, max(0.0, uWordLod - lv)).r;
  else if (uScene == ${THROUGH} && uZoom.w < 0.6 && ahead(at).x > 0.0) return 1.0;
  else if (uReal > 0.5) { vec4 w = textureLod(uWorld, at / uGrid, ${f1(FINEST)} - lv); here = max(w.g, w.b > 0.02 ? 1.0 : 0.0); }
  else here = film(place(at), lv).y;
  if (here < (lv < 0.0 ? 0.42 : 0.02)) return 0.0;
  float w = uFront.x > -1e5 ? (at.y < uFront.x ? uFront.y : uFront.z) : uSharp;
  for (int i = 0; i < uBoxes; i++) { vec4 b = uBox[i]; if (at.x > b.x && at.y > b.y && at.x < b.x + b.z && at.y < b.y + b.w) w = max(w, uBoxSharp[i]); }
  vec2 d = (at - uLens.xy) / max(1.0, uLens.z); w += uLens.w * exp(-dot(d, d));
  // Where a hand has been stays sharp for a while, and so does whatever it has a hold of.
  vec4 k = texture(uWake, at / uView); w += k.a * 3.0 + k.b * 1.4;
  w += (hash(floor(at) * 0.37 + lv) - 0.5) * 0.56;
  for (int i = 0; i < ${ROUGH}; i++) if (uRough[i].z > 0.0) { vec2 e = (at - uRough[i].xy) / uRough[i].zw; if (dot(e, e) < 1.0) w = min(w, uRoughTo[i]); }
  return w;
}
/** Which size a place on the page has. A block only comes apart as a whole. */
float size(vec2 px) {
  if (uForce > -9.0) return uForce;
  if (texelFetch(uCaption, ivec2(px / uBase), 0).r > 0.0) return 0.0;
  vec2 b = uBase * 4.0; if (want((floor(px / b) + 0.5) * b, -2.0) < -1.5) return -2.0;
  b = uBase * 2.0; if (want((floor(px / b) + 0.5) * b, -1.0) < -0.5) return -1.0;
  float w = want((floor(px / uBase) + 0.5) * uBase, 0.0); return w < 0.5 ? 0.0 : w < 1.5 ? 1.0 : 2.0;
}
vec2 D;                                    // one cell, in footage
bool WIDE = false;                         // everybody is under this effect, so it may use the whole page

/** How near a body is: 1 well inside one, and falling evenly to nothing far away from it. */
float near(vec2 uv) {
  float f = 0.0;
  for (int l = 3; l < 7; l++) { float e = 0.5 * exp2(float(l)) / 256.0; for (int i = 0; i < 4; i++) f += textureLod(uS1, uv + e * vec2(i < 2 ? -1.0 : 1.0, i % 2 == 0 ? -1.0 : 1.0), float(l)).b; }
  vec2 rim = smoothstep(vec2(0.0), vec2(0.10, 0.02), min(uv, 1.0 - uv)); return f / 16.0 * rim.x * rim.y;
}

/** A body, lit from the left and rounded by its own outline. 0 is nobody. */
float lit(vec2 uv, int age) {
  vec2 h = past(uv, age);
  if (h.y < 0.5) return 0.0;
  if ((age == ${LEFT} ? uLeftReal : uReal) > 0.5) return clamp(h.x / h.y, 0.035, 1.0);
  float sum = 0.0, n = 0.0; vec2 g = vec2(0.0);
  for (int i = 0; i < 10; i++) {
    float a = float(i) * 0.6283, r = i % 2 == 0 ? 0.017 : 0.033; vec2 d = vec2(cos(a), sin(a)), q = past(uv + d * r, age);
    sum += q.x * q.y; n += q.y; g += d * q.y;
  }
  g /= 10.0; if (uMirror > 0.5) g.x = -g.x;
  float t = pow(clamp((h.x - 0.05) / 0.62, 0.0, 1.0), 0.62), apart = n > 0.5 ? h.x - sum / n : 0.0, side = dot(g, vec2(0.876, 0.482)) * 1.35;
  return clamp((0.06 + 0.74 * t) * (1.0 + side) + apart * 3.2 + 0.10 * side, 0.04, 1.0);
}

// Each answers: what kind (1 a tone, 2 a certain character), which, how much ink.
const vec3 NONE = vec3(0.0);
/** Light is only ever how much of a cell a character covers. The ink is always white. */
vec3 tone(float t) { return vec3(1.0, t, 1.0); }
vec3 faint(vec2 uv) { float t = lit(uv, 0); if (uReal > 0.5 && t < 0.04) return NONE; return t > 0.0 ? mix(tone(t), vec3(1.0, 0.04 + 0.26 * t, 0.40 + 0.24 * t), uDim) : NONE; }

vec3 trace(vec2 uv, ivec2 c) {
  float t = lit(uv, 0); if (t > 0.0) return tone(t);
  // Somebody who only turns leaves nothing behind. So the moments are pulled apart: one outline after another, the newest in front.
  if (WIDE && uReal > 0.5) {
    for (int k = 1; k < 17; k++) {
      float f = float(k), gone = f / 17.0; if (gone > uKept) break; vec2 q = uv + vec2(f * 0.030 + f * f * 0.0009, 0.0); int age = k * 3;
      if (past(q, age).y < 0.5) continue;
      float in_ = min(min(past(q + vec2(D.x, 0.0) * 1.1, age).y, past(q - vec2(D.x, 0.0) * 1.1, age).y), min(past(q + vec2(0.0, D.y), age).y, past(q - vec2(0.0, D.y), age).y));
      return in_ < 0.5 ? vec3(1.0, 0.72 - 0.62 * gone, 1.0 - 0.72 * gone) : hash(vec2(c) + f) < 0.10 * (1.0 - gone) ? vec3(1.0, 0.04, 0.30) : NONE;
    }
    return NONE;
  }
  // What is left fades evenly, so lines of equal age are the outlines you had.
  float left = texture(uS0, uv).r; if (left <= 0.02) return NONE;
  float ring = fract(left * 7.0), edge = smoothstep(0.0, 0.12, ring) * smoothstep(0.52, 0.34, ring);
  if (edge > 0.4) return vec3(1.0, 0.10 + 0.52 * left * left, 0.34 + 0.66 * left);
  return hash(vec2(c)) < left * 0.30 ? vec3(1.0, 0.04, 0.42) : NONE;
}
/** A body made smooth: how much of one is here, and how light. */
vec2 soft(vec2 uv, float r) {
  float d = 0.0, n = 0.0, l = 0.0;
  for (int j = -4; j <= 4; j++) for (int i = -4; i <= 4; i++) { float w = exp(-float(i * i + j * j) / 9.0); vec2 h = past(uv + vec2(float(i), float(j)) * 0.0085 * r, 0); d += h.y * w; l += h.x * h.y * w; n += w; }
  return vec2(d / n, l / max(d, 0.01));
}
vec3 blob(vec2 uv) {
  if (WIDE && uReal > 0.5) { float t = lit(uv, 0); if (t > 0.0) return tone(t); }
  vec2 h = soft(uv, uAlter[1]); float d = h.x, l = h.y;
  if (d < 0.04) {
    if (!WIDE) return NONE;
    // The map does not stop at the shore.
    float f = near(uv); if (f < 0.012) return NONE;
    float ring = fract(sqrt(f) * 15.0 - uTime * 0.55), line = smoothstep(0.0, 0.10, ring) * smoothstep(0.44, 0.30, ring);
    return line > 0.4 ? vec3(1.0, 0.07 + 0.75 * f, 0.36 + 1.1 * f) : NONE;
  }
  // Height: how deep inside a body, and how light it is there. Drawn as a map.
  float ring = fract(d * 3.2 + l * (uReal > 0.5 ? 3.4 : 7.5) - uTime * 0.30), line = smoothstep(0.0, 0.14, ring) * smoothstep(0.50, 0.32, ring);
  if (d < 0.42) return line > 0.4 ? vec3(2.0, ${f1(G("."))}, 0.3 + d) : NONE;
  return line > 0.4 ? tone(0.45 + 0.55 * d) : vec3(1.0, 0.10, 0.4);
}
/** Lines running across everything. A body is where they are pushed aside. */
float hill(vec2 uv) { vec2 h = soft(uv, 0.8); return (h.x * (0.35 + 1.5 * h.y) + (WIDE ? near(uv) * 2.4 : 0.0)) * uBase.y * 3.4; }
vec3 flow(vec2 uv, ivec2 c) {
  float t = lit(uv, 0); if (t <= 0.0 && !WIDE) return NONE;
  float wide = uBase.y * 1.75, y = (float(c.y) + 0.5) * uCell.y, x = (float(c.x) + 0.5) * uCell.x, h = hill(uv), slope = (hill(uv + vec2(D.x * 1.5, 0.0)) - hill(uv - vec2(D.x * 1.5, 0.0))) / (3.0 * uCell.x);
  float at = (y + h) / wide, row = floor(at); if (fract(at) > uCell.y / wide * (1.0 + min(1.6, abs(slope) * 0.9))) return t > 0.0 && hash(vec2(c)) < 0.10 ? vec3(1.0, 0.03, 0.35) : NONE;
  // As fast as whoever is there moves, and the way they move.
  vec4 s = texture(uS0, uv); float strong = smoothstep(uAlter[2] * 0.5, 0.55, s.b), way = cos((s.a - 0.5) * 6.2831853) * (uMirror > 0.5 ? -1.0 : 1.0);
  float run = fract((x * (t > 0.0 && way < 0.0 ? -1.0 : 1.0)) / (120.0 + 150.0 * hash(vec2(row, 3.0))) - uTime * (0.32 + 0.4 * hash(vec2(row, 9.0)) + 0.5 * strong * step(0.001, t)) + hash(vec2(row, 7.0)));
  float head = smoothstep(0.15, 1.0, run), ink = t > 0.0 ? 0.42 + 0.75 * t + 0.3 * head : 0.16 + 0.72 * head * head;
  float g = slope > 0.55 ? ${f1(G("/"))} : slope < -0.55 ? ${f1(G("\\"))} : run > 0.97 ? (t > 0.0 && way < 0.0 ? ${f1(G("<"))} : ${f1(G(">"))}) : t > 0.45 || head > 0.8 ? ${f1(G("="))} : ${f1(G("-"))};
  return vec3(2.0, g, clamp(ink, 0.08, 1.0));
}
vec3 strata(vec2 uv, ivec2 c) {
  float y = float(c.y) * uCell.y / uView.y, bend = 0.5 + 0.5 * sin(y * 15.0 - uTime * 0.8);
  // Somebody in the round goes sideways as they go back in time, so that the moments can be told apart.
  if (WIDE && uReal > 0.5) uv.x += (bend - 0.5) * 0.30;
  float t = lit(uv, int(bend * ${f1(DEPTH - 4)} * uAlter[3])); return t > 0.0 ? tone(t) : NONE;
}
/** What it has a hold of is drawn over them, as thin lines. Here is only what that is on. */
vec3 feature(vec2 uv) {
  float t = lit(uv, 0); if (t <= 0.0) return NONE;
  float e = 0.0; for (int i = 0; i < 4; i++) { float a = float(i) * 1.5708; e += past(uv + vec2(cos(a), sin(a)) * D * 1.2, 0).y; }
  return e < 3.5 ? vec3(1.0, 0.6, 0.95) : vec3(1.0, 0.92 * t, 0.5 + 0.42 * t);
}
vec3 identity(vec2 uv, ivec2 c, int id, int col) {
  float t = lit(uv, 0); if (t <= 0.0) return NONE;
  int d[10] = int[10](${Array.from("0123456789").map(G).join(",")});
  int k = int(mod(float(c.x - col + (c.y % 2)), 3.0));
  if (id < 0) return (c.x + c.y * 2) % 3 == 0 ? vec3(2.0, ${f1(G("?"))}, 0.35 + 0.6 * t) : vec3(1.0, 0.05, 0.35);
  if (t < 0.13) return vec3(2.0, ${f1(G("."))}, 0.5);
  return k == 2 ? NONE : vec3(2.0, float(d[k == 0 ? (id / 10) % 10 : id % 10]), 0.34 + 0.9 * t);
}
vec3 echo(vec2 uv, ivec2 c) {
  for (int k = 0; k < 7; k++) for (int s = 0; s < (k == 0 ? 1 : 2); s++) {
    float f = float(k); vec2 q = uv + vec2((s == 0 ? 1.0 : -1.0) * f * uApart, 0.0);
    float t = lit(q, int(f * 9.0 * uAlter[6])); if (t <= 0.0) continue;
    if (k == 0) return tone(t);
    if (hash(vec2(c) + f) < f * 0.07) return NONE;
    return vec3(1.0, t * (0.74 - f * 0.095), 0.86 - f * 0.105);
  }
  return NONE;
}
/** What was kept, all at once: every so often a moment, hung one behind the other, and turned. */
vec3 solid(vec2 px) {
  float R = uRect.z * 0.62 * uDolly, tall = uRect.w / uRect.z, turn = uAlter[7], best = 1e9;
  vec2 mid = (uRect.xy + uRect.zw * 0.5 - uPan - uView * 0.5) * uDolly + uView * 0.5, p = (px - mid) / R;
  float c = cos(turn), s = sin(turn); vec3 r = NONE, ro = vec3(p, -3.4), rd = vec3(p * 0.20, 1.0), n = vec3(s, 0.0, c);
  float dn = dot(rd, n); if (abs(dn) < 0.02) return NONE;
  for (int i = 0; i < 16; i++) {
    float f = float(i) / 15.0; vec3 o = n * (f * 2.9 - 0.75);
    float t = dot(o - ro, n) / dn; if (t <= 0.0 || t >= best) continue;
    vec3 q = ro + rd * t - o; float u = dot(q, vec3(c, 0.0, -s)); if (abs(u) > 1.0 || abs(q.y) > tall) continue;
    if (uMirror > 0.5) u = -u;
    float l = lit(vec2(u, q.y / tall) * 0.5 + 0.5, int(f * ${f1(DEPTH - 4)})); if (l <= 0.0) continue;
    best = t; r = i == 0 ? tone(l) : tone(clamp(l * (0.74 - 0.62 * f), 0.03, 1.0)); r.z *= 1.0 - 0.6 * f;
  }
  return r;
}
vec3 see(int look, vec2 uv, ivec2 c, int id, int col) {
  if (look == 0) return trace(uv, c);
  if (look == 1) return blob(uv);
  if (look == 2) return flow(uv, c);
  if (look == 3) return strata(uv, c);
  if (look == 4) return feature(uv);
  if (look == 5) return identity(uv, c, id, col);
  if (look == 6) return echo(uv, c);
  if (look == 7) return solid((vec2(c) + 0.5) * uCell);
  return faint(uv);
}
vec3 watch(ivec2 c, vec2 px) {
  vec3 bare = NONE;
  vec2 uv = place(px);
  // Where the street stops short of the page it comes apart, it has no edge.
  if (uReal < 0.5 && uRect.x > 1.0 && (uSplit < -1e5 || (px.y > uSplit ? uLookB : uLookA) != 7) && hash(vec2(c) * 3.7) > smoothstep(0.0, 0.16, uMirror > 0.5 ? 1.0 - uv.x : uv.x)) return NONE;
  int id = -1, col = 0, own = -2;
  for (int i = 0; i < uBoxes; i++) { vec4 b = uBox[i]; if (px.x > b.x && px.y > b.y && px.x < b.x + b.z && px.y < b.y + b.w) { id = uBoxId[i]; col = int(b.x / uCell.x); own = uBoxLook[i]; } }
  if (uReal > 0.5) {
    vec4 w = textureLod(uWorld, px / uGrid, 2.0 - uLv);
    if (w.b > 0.02 && w.b > w.g * 0.5) bare = tone(w.b); else if (w.g < 0.5 && w.a > 0.04) bare = vec3(1.0, w.a, 0.94);
  }
  int all = (uSplit > -1e5 ? px.y > uSplit : hash(vec2(c) * 1.7) < uTurn) ? uLookB : uLookA;
  WIDE = all >= 0;
  vec3 r = see(own > -2 && all < 0 ? own : all, uv, c, id, col);
  // What an effect does outside a body goes behind what is really standing there.
  return r.x > 0.0 && (bare.x == 0.0 || lit(uv, 0) > 0.0 || r.z > bare.z) ? r : bare;
}

void main() {
  ivec2 c = ivec2(gl_FragCoord.xy); vec2 px = uFrom + (vec2(c) + 0.5) * uCell;
  // One character as large as the page, while it loads. How far it is, is how full it is.
  if (uGiant.x >= 0) { o = c == uGiant.yz ? vec4(float(uGiant.x) / 255.0, 1.0, 0.0, 1.0) : vec4(0.0); return; }
  float own_ = size(px), mark = (own_ + 10.0) / 255.0; if (uLv != 0.0 && own_ != uLv) { o = vec4(0.0); return; }
  // Where a hand has just been, everything is still being dragged along.
  vec4 wake = texture(uWake, px / uView); px -= (wake.rg * 255.0 - 128.0) / 127.0 * 54.0;
  D = uCell / uRect.zw / uDolly; if (uMirror > 0.5) D.x = -D.x;
  vec3 r = NONE; float hot = 0.0;
  if (uScene == ${WATCH}) {
    if (px.y < uScan) { r = watch(c, px); hot = exp((px.y - uScan) / 46.0); if (r.x == 1.0) { r.y = min(1.0, r.y + hot * 0.8); r.z = max(r.z, hot); } }
    if (abs(px.y - uScan) < uCell.y * 0.5 && uScan < uView.y) r = vec3(2.0, hash(vec2(c)) < 0.8 ? ${f1(G("-"))} : ${f1(G("="))}, 0.9);
  } else if (uScene == ${NAME} || uScene == ${THROUGH}) {
    // The way in is a letter, or a person. Far off they are solid. Closer they
    // thin out to dots, and somebody is behind them. Then the dots go too.
    vec2 at = uZoom.xy + (px - uZoom.xy) / uZoom.z; float thin = min(uZoom.w, 1.0), gone = max(uZoom.w - 1.0, 0.0), full; bool way;
    if (uScene == ${NAME}) {
      float w = textureLod(uWord, at / uView, max(0.0, uWordLod - uLv)).r; way = w > (uLv < -1.0 ? 0.12 : 0.5);
      full = uLv < -1.0 ? w : mix(0.42, 0.72 + 0.28 * (0.5 + 0.5 * sin(px.x * 0.008 + px.y * 0.013 - uTime * 2.4)), smoothstep(0.5, 0.95, w));
    } else {
      vec2 q = ahead(px); full = q.x; way = q.y > 0.5;
      if (full > 0.0 && !way) r = mix(tone(full), vec3(1.0, 0.04 + 0.26 * full, 0.40 + 0.24 * full), uLeftDim);
    }
    if (way) { r = tone(mix(full, 0.10, thin)); r.z = mix(r.z, 0.42, thin); if (hash(vec2(c) * 5.1) < gone) r = NONE; }
    float open = way ? thin * 1.7 : gone;
    if (hash(vec2(c) * 2.3) < open) { vec3 q = watch(c, px); if (q.x > 0.0) r = q; else if (!way) r = NONE; }
  }
  if (r.x == 0.0 && hash(vec2(c) * 4.3) < wake.b * 0.8 - 0.05) r = vec3(1.0, 0.04 + 0.6 * wake.b * wake.b, 0.26 + 0.6 * wake.b);
  if (uScene == ${WATCH} && uSplit > 0.0 && uSplit < uView.y && abs(px.y - uSplit) < uCell.y * 0.5) r = vec3(2.0, ${f1(G("-"))}, 0.55);
  for (int i = 0; i < 2; i++) if (uQuiet[i].z > 0.0) { vec2 d = max(uQuiet[i].xy - px, px - uQuiet[i].xy - uQuiet[i].zw); if (hash(vec2(c) * 1.9) >= smoothstep(0.0, 60.0, length(max(d, 0.0)))) r = NONE; }
  float cap = uLv == 0.0 ? floor(texelFetch(uCaption, c, 0).r * 255.0 + 0.5) : 0.0;
  if (cap > 0.5) r = vec3(2.0, cap - 1.0, 1.0);
  if (r.x == 0.0) { o = vec4(0.0, 0.0, mark, 1.0); return; }
  if (r.x > 1.5) { o = vec4(r.y / 255.0, clamp(r.z, 0.0, 1.0), mark, 1.0); return; }
  float seed = hash(vec2(c) * 1.31 + floor(uTime * (hot > 0.3 ? 22.0 : 1.6) + hash(vec2(c.yx) * 0.71) * 9.0) * 0.173);
  int k = int(clamp(floor(r.y * ${f1(SHADES - 1)} + 0.5 + (seed - 0.5) * 2.6), 0.0, ${f1(SHADES - 1)}));
  o = vec4(texelFetch(uRamp, ivec2(k, int(fract(seed * 17.0) * ${f1(EACH)}) + (int(max(uLv, -2.0)) + 2) * ${EACH}), 0).r, clamp(r.z, 0.0, 1.0), mark, 1.0);
}`;

const INK = `${HEAD}
uniform sampler2D uCells, uOver, uAtlas; uniform ivec2 uCellPx, uSize; uniform int uAt[${SIZES.length}]; uniform float uDpr, uSettle;
uniform ivec3 uHuge; uniform float uApart;   // larger than any of the sizes: how many times doubled, and where the first starts. How many have come apart
uniform int uBoxes; uniform vec4 uBox[${BOXES}], uQuiet[2]; uniform float uBoxOn[${BOXES}], uLines, uHair;
out vec4 o;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
/** One bit of a character of one of the sizes. */
float bit(vec4 v, ivec2 at, ivec2 size, int lv) { int g = int(v.r * 255.0 + 0.5); return g == 0 ? 0.0 : texelFetch(uAtlas, ivec2(g % ${WIDE_ATLAS} * size.x, uAt[lv + 2] + g / ${WIDE_ATLAS} * size.y) + at, 0).r * v.g; }
/** The same of one that is larger than any of them: its edge is found between the dots of the largest. */
float large(ivec2 p) {
  int k = uHuge.x; ivec2 q = p - uHuge.yz, size = uCellPx << k, c = q / size, own = uCellPx * 4; int from = 4;
  if (hash(vec2(c) * 0.71 + float(k)) < uApart) { k--; from = 3; size /= 2; c = q / size; }
  vec4 v = texelFetch(uCells, c, from); if (v.r == 0.0) return 0.0;
  vec2 f = (vec2(q - c * size) + 0.5) / vec2(size) * vec2(own) - 0.5; ivec2 i = ivec2(floor(f)); f -= vec2(i); vec4 one = vec4(v.r, 1.0, 0.0, 0.0);
  #define B(x, y) bit(one, clamp(i + ivec2(x, y), ivec2(0), own - 1), own, -2)
  float t = mix(mix(B(0, 0), B(1, 0), f.x), mix(B(0, 1), B(1, 1), f.x), f.y); return clamp((t - 0.5) * float(size.x / own.x) + 0.5, 0.0, 1.0) * v.g;
}
void main() {
  ivec2 p = ivec2(int(gl_FragCoord.x), uSize.y - 1 - int(gl_FragCoord.y)), c = p / uCellPx; float a = 0.0;
  if (uHuge.x > 0) a = large(p);
  else if (uSettle >= 1.0 || hash(vec2(c) * 0.93) < uSettle) {
    vec4 v = texelFetch(uCells, c, 2); int lv = int(v.b * 255.0 + 0.5) - 10; ivec2 size = uCellPx, q = c;
    if (lv != 0) { size = lv > 0 ? uCellPx >> lv : uCellPx << -lv; q = p / size; v = texelFetch(uCells, q, 2 - lv); }
    a = bit(v, p - q * size, size, lv);
  }
  // Characters in the air lie over the scene they are turning into.
  if (uSettle < 1.0) { ivec2 size = uCellPx / 2, q = p / size; a = max(a, bit(texelFetch(uOver, q, 0), p - q * size, size, 1)); }
  vec2 css = (vec2(p) + 0.5) / uDpr;
  // Whoever is being followed: a hairline, and four corners.
  float clear = uSettle;
  for (int i = 0; i < 2; i++) if (uQuiet[i].z > 0.0) { vec2 qd = max(uQuiet[i].xy - css, css - uQuiet[i].xy - uQuiet[i].zw); clear *= smoothstep(-4.0, 40.0, max(qd.x, qd.y)); }
  if (uLines > 0.0) for (int i = 0; i < uBoxes; i++) {
    float on = uBoxOn[i]; vec4 b = uBox[i]; vec2 grow = b.zw * (1.0 - on) * 0.35;
    vec2 lo = floor((b.xy - grow) * uDpr) / uDpr, hi = floor((b.xy + b.zw + grow) * uDpr) / uDpr, d = max(lo - css, css - hi);
    float edge = max(d.x, d.y);
    if (edge > 0.0 || edge < -2.0) continue;
    vec2 far = min(css - lo, hi - css); float len = min(16.0, min(b.z, b.w) * 0.28);
    bool corner = max(far.x, far.y) < len;
    a = max(a, clear * uLines * on * (corner ? 1.0 : edge > -1.0 ? uHair : 0.0));
  }
  o = vec4(mix(vec3(0.0941), vec3(1.0, 1.0, 0.985), a), 1.0);
}`;

/** A line from here to there, with its edges worked out, so that it is thin and never broken. */
const THREAD_VS = `${HEAD}
layout(location = 0) in vec4 aLine; layout(location = 1) in float aInk; uniform vec2 uView; uniform float uDpr; out float vInk, vSide; out vec2 vAt;
void main() {
  float s = gl_VertexID == 1 || gl_VertexID == 2 || gl_VertexID == 4 ? 1.0 : 0.0, t = gl_VertexID == 2 || gl_VertexID == 4 || gl_VertexID == 5 ? 1.0 : -1.0;
  vec2 d = aLine.zw - aLine.xy; d /= max(0.001, length(d)); vSide = t * (0.5 + 0.5 / uDpr); vAt = mix(aLine.xy, aLine.zw, s) + vec2(-d.y, d.x) * vSide; vInk = aInk;
  gl_Position = vec4((vAt / uView * 2.0 - 1.0) * vec2(1.0, -1.0), 0.0, 1.0);
}`;
const THREAD_FS = `${HEAD}in float vInk, vSide; in vec2 vAt; uniform float uDpr, uOn; uniform vec4 uQuiet[2]; out vec4 o;
void main() {
  float a = uOn * vInk * clamp((0.5 + 0.5 / uDpr - abs(vSide)) * uDpr, 0.0, 1.0);
  for (int i = 0; i < 2; i++) if (uQuiet[i].z > 0.0) { vec2 d = max(uQuiet[i].xy - vAt, vAt - uQuiet[i].xy - uQuiet[i].zw); a *= smoothstep(-4.0, 40.0, max(d.x, d.y)); }
  o = vec4(1.0, 1.0, 0.985, a);
}`;

type GL = WebGL2RenderingContext;
class Program {
  private at = new Map<string, WebGLUniformLocation | null>();
  readonly p: WebGLProgram;
  constructor(private gl: GL, fs: string, vs = QUAD) {
    const p = (this.p = gl.createProgram()!);
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(`shader: ${gl.getShaderInfoLog(s)}`);
      gl.attachShader(p, s); gl.deleteShader(s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`link: ${gl.getProgramInfoLog(p)}`);
  }
  u(n: string): WebGLUniformLocation | null { if (!this.at.has(n)) this.at.set(n, this.gl.getUniformLocation(this.p, n)); return this.at.get(n)!; }
}

type Rect = [number, number, number, number];
export interface Source { video: HTMLVideoElement | Reel; packed: boolean; mirror: boolean; mask?: () => TexImageSource | null }
/** Somebody being followed. Where they are is in footage, 0 to 1. */
export interface Box { id: number; x: number; y: number; w: number; h: number; look: number; on: number; hot?: boolean; tag?: string; sharp?: number }
/** A place on the page that is not shown: css px, half as wide, half as high, and the size of character it is kept at. */
export interface Rough { x: number; y: number; w: number; h: number; to: number }

/** One character on its way: where it is, where it rests, where it is wanted. */
interface Loose { x: number; y: number; vx: number; vy: number; g: number; b: number; wait: number; down: boolean; fx: number; fy: number; tx: number; ty: number; tg: number; tb: number; go: number; seed: number; mx?: number; my?: number; extra?: boolean }

export class Stage {
  width = 0; height = 0; cols = 0; rows = 0; cw = 8; ch = 16;
  scene = NOTHING;
  scan = 1e6; look = FAINT; lines = 1;
  /** How sharp everybody is, from -2 to 2. Whoever is in a box can be sharper. */
  sharp = 1;
  /** One size of character for the whole page, or nothing. */
  force: number | null = null;
  /** Sharp to one side of a line across the page, and rough to the other: where, above it, below it. */
  front: [number, number, number] | null = null;
  /** Where somebody is looking: css px, how wide, and how much sharper it is there. */
  lens = { x: 0, y: 0, r: 120, by: 0 };
  /** What is never shown. */
  rough: Rough[] = [];
  /** The page as one character, and then four, and so on: how many times doubled. 0 is not at all. */
  huge = 0;
  /** While it loads there is that one character: how full. Nothing once it has. */
  giant = -1;
  /** Lines as thin as the screen can draw them, css px: from, to, how clear. */
  strokes: number[] = [];
  /** One more of them, if both ends are on the page. */
  stroke(a: readonly number[] | null | undefined, b: readonly number[] | null | undefined, ink = 1): void { if (a && b && ink > 0.02) this.strokes.push(a[0], a[1], b[0], b[1], ink); }
  /** How clear the lines are between the corners of a box. */
  hair = 0.36;
  /** Nobody was found in the picture, so all of it is looked at. */
  whole = false;
  boxes: Box[] = [];
  /** One number for each effect: how long, how thick, how sure. The last is an angle. */
  alter = [1.6, 1, 0.12, 0.9, 0.16, 5, 1, 0];
  zoom = 1; through = 0; dolly = 1; pan = { x: 0, y: 0 };
  /** Two effects at once: `above` this line on the page, `look` below it. */
  split = -1e6; above = FAINT;
  /** How far whoever is not being followed has receded. */
  dim = 1;
  /** Where words are, css px. Two at most. */
  quiet: Rect[] = [];
  focus = { x: 0, y: 0 };
  /** Somebody in the round, and a camera that can go anywhere. Used instead of a video while `real`. */
  readonly world: World; real = false;
  /** Where on a page they stand, 0 to 1. */
  anchor = 0.5; rise = 0.5;
  /** Written beside whoever is being followed: what they are under. */
  caption = "";
  /** How much of what they left behind is still kept. */
  kept = 1;
  /** The spots it has a hold of. Only followed while somebody wants to know. */
  readonly points = new Points(SIDE); gripping = false;
  private lent: { buffer: WebGLBuffer; sync: WebGLSync | null; px: Uint8Array; at: number } | null = null;
  /** Small words anywhere on the page, css px. */
  notes: { x: number; y: number; s: string }[] = [];
  /** Whoever is at the page, css px. They are being followed as well. */
  hand: { x: number; y: number } | null = null;
  /** A hand moving over the page, and what it is still dragging along: across, down, how much. */
  private wake = new Float32Array(WX * WY * 3); private wakeOut = new Uint8Array(WX * WY * 4); private stirred = false;
  /** What it pays more attention to than to the rest. */
  private mind = new Float32Array(WX * WY); private minded = false;
  private leftReal = false;
  private left = { rect: [0, 0, 1, 1] as Rect, at: [0, 0, 1] as [number, number, number], box: [0, 0, 1, 1] as Rect, page: [0, 0, 1, 1] as Rect, focus: { x: 0, y: 0 }, dim: 0 };
  private burst = false;
  private from = FAINT; private turned = 1; private quick = 0.5;
  private gl: GL; private plain: WebGLVertexArrayObject; private sense: Program; private state: Program; private see: Program; private ink: Program;
  private tex: Record<string, WebGLTexture> = {}; private hist: WebGLTexture; private fbo: WebGLFramebuffer; private flip = 0; private head = 0; private owed = 0;
  private cellPx: [number, number] = [8, 16]; private dpr = 1; private starts: number[] = [0, 0, 0, 0, 0]; private order = new Uint8Array(1); private threads: { p: WebGLProgram; vao: WebGLVertexArrayObject; buffer: WebGLBuffer; data: Float32Array } | null = null;
  private src: Source | null = null; private rect: Rect = [0, 0, 1, 1]; private seen = -1;
  private clock = 0; private filmed = 0; private written = new Uint8Array(1);
  private loose: Loose[] = []; private heap = new Int16Array(1); private phase: "" | "fall" | "gather" = ""; private settle = 1; private since = 0; private grid = new Uint8Array(4);

  /** The time in here, seconds. */
  get time(): number { return this.clock; }
  /** Whether anything is in the air or in a heap. */
  get loosened(): boolean { return this.phase !== ""; }

  constructor(readonly canvas: HTMLCanvasElement, private mono: string, private display: string) {
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, powerPreference: "high-performance", preserveDrawingBuffer: process.env.NODE_ENV !== "production" });
    if (!gl) throw new Error("webgl2");
    this.gl = gl;
    this.world = new World(gl); this.sense = new Program(gl, SENSE); this.state = new Program(gl, STATE); this.see = new Program(gl, LOOK); this.ink = new Program(gl, INK);
    this.plain = gl.createVertexArray()!; gl.bindVertexArray(this.plain);
    this.fbo = gl.createFramebuffer()!;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    for (const k of ["video", "mask"]) { this.make(k, gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); }
    this.make("wake", gl.LINEAR); this.stir();
    this.hist = gl.createTexture()!; this.forget();
  }

  private stir(): void {
    const { wake: w, wakeOut: o, gl } = this; for (let i = 0; i < WX * WY; i++) { o[i * 4] = 128 + w[i * 3] * 127; o[i * 4 + 1] = 128 + w[i * 3 + 1] * 127; o[i * 4 + 2] = w[i * 3 + 2] * 255; o[i * 4 + 3] = this.mind[i] * 255; }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex.wake); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, WX, WY, 0, gl.RGBA, gl.UNSIGNED_BYTE, o);
  }
  /** A hand went from here to there, css px. */
  brush(x0: number, y0: number, x1: number, y1: number): void {
    const kx = WX / this.width, ky = WY / this.height, dx = x1 - x0, dy = y1 - y0, l = Math.hypot(dx, dy); if (l < 0.5) return;
    const hard = Math.min(1, l / 34), n = Math.min(24, Math.ceil(l / 14)), w = this.wake, R = 58; this.stirred = true;
    for (let s = 1; s <= n; s++) {
      const px = x0 + (dx * s) / n, py = y0 + (dy * s) / n;
      for (let j = Math.max(0, Math.floor((py - R * 2) * ky)); j <= Math.min(WY - 1, (py + R * 2) * ky); j++) for (let i = Math.max(0, Math.floor((px - R * 2) * kx)); i <= Math.min(WX - 1, (px + R * 2) * kx); i++) {
        const a = ((i + 0.5) / kx - px) / R, b = ((j + 0.5) / ky - py) / R, k = Math.exp(-(a * a + b * b)) * hard * (1.6 / n + 0.12), at = (j * WX + i) * 3;
        w[at] += ((dx / l) - w[at]) * Math.min(1, k); w[at + 1] += ((dy / l) - w[at + 1]) * Math.min(1, k); w[at + 2] = Math.min(1, w[at + 2] + k * 0.9);
      }
    }
  }
  /** Look harder at a place on the page, for as long as this is said: css px, how wide, and how hard (1 is three sizes sharper). */
  attend(x: number, y: number, r: number, k: number): void {
    const kx = WX / this.width, ky = WY / this.height, m = this.mind; this.minded = true;
    for (let j = Math.max(0, Math.floor((y - r * 1.8) * ky)); j <= Math.min(WY - 1, (y + r * 1.8) * ky); j++) for (let i = Math.max(0, Math.floor((x - r * 1.8) * kx)); i <= Math.min(WX - 1, (x + r * 1.8) * kx); i++) {
      const a = ((i + 0.5) / kx - x) / r, b = ((j + 0.5) / ky - y) / r, at = j * WX + i; m[at] = Math.min(1, m[at] + k * Math.exp(-(a * a + b * b)));
    }
  }
  private still(dt: number): void {
    if (!this.stirred) { if (this.minded) { this.stir(); this.minded = this.mind.some((v) => v > 0); this.mind.fill(0); } return; }
    const w = this.wake, a = Math.exp(-dt * 3.4), b = Math.exp(-dt * 1.5); let top = 0;
    for (let i = 0; i < w.length; i += 3) { w[i] *= a; w[i + 1] *= a; w[i + 2] *= b; if (w[i + 2] > top) top = w[i + 2]; }
    if (top < 0.02) { w.fill(0); this.stirred = false; } this.stir(); this.minded = this.mind.some((v) => v > 0); this.mind.fill(0);
  }

  /** Nothing that was seen before this survives it. */
  forget(): void {
    const gl = this.gl; this.points.forget();
    gl.deleteTexture(this.hist); this.hist = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.hist); gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RG8, SIDE, SIDE, DEPTH + 1);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, p, gl.LINEAR);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, p, gl.CLAMP_TO_EDGE);
    for (const k of ["a0", "a1", "b0", "b1"]) { this.make(k, gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, SIDE, SIDE, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(SIDE * SIDE * 4)); if (k[0] === "b") { gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.generateMipmap(gl.TEXTURE_2D); } }
  }

  private make(k: string, filter: number): void {
    const gl = this.gl;
    if (this.tex[k]) gl.deleteTexture(this.tex[k]);
    gl.bindTexture(gl.TEXTURE_2D, (this.tex[k] = gl.createTexture()!));
    for (const [n, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, n, v);
  }

  resize(width: number, height: number, dpr: number, fontPx: number): void {
    const gl = this.gl, was = [this.cols, this.rows], same = this.width === width && this.height === height;
    this.width = width; this.height = height; this.dpr = dpr;
    const W = (this.canvas.width = Math.round(width * dpr)), H = (this.canvas.height = Math.round(height * dpr));
    // Every character has to come apart into four, twice, and the largest is four of them wide.
    const cx = Math.max(4, Math.round((fontPx * dpr * 0.6) / 4) * 4), cy = cx * 2;
    this.cellPx = [cx, cy]; this.cw = cx / dpr; this.ch = cy / dpr;
    this.cols = Math.ceil(W / cx / 4) * 4; this.rows = Math.ceil(H / cy / 4) * 4;
    this.letters();
    this.make("cells", gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST_MIPMAP_NEAREST); gl.texStorage2D(gl.TEXTURE_2D, SIZES.length, gl.RGBA8, this.cols * 4, this.rows * 4);
    this.make("over", gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, this.cols * 2, this.rows * 2, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    this.make("caption", gl.NEAREST); this.written = new Uint8Array(this.cols * this.rows);
    this.grid = new Uint8Array(this.cols * this.rows * 16);
    if (!same) this.word(); this.world.resize(this.cols * 4, this.rows * 4, [this.cols * this.cw, this.rows * this.ch]); this.lay();
    // A heap is still a heap on a page of another size.
    if (this.phase === "fall") {
      const kx = this.cols / was[0], ky = this.rows / was[1], n = this.cols * 2; this.heap = new Int16Array(n);
      for (const p of this.loose) { p.x = Math.min(n - 1, p.x * kx); p.y *= ky; if (p.down) { const i = Math.round(p.x); p.y = this.rows * 2 - 1 - this.heap[i]++; } }
    } else if (this.phase) { this.phase = ""; this.loose = []; this.settle = 1; }
  }

  /**
   * Every character in every size, and for every size which of them goes with
   * which shade: they are put in order of how much of their cell they cover, and
   * every shade gets the eight that come nearest to it. The small ones are drawn
   * a little heavier, or they would only be grey.
   */
  private letters(): void {
    const gl = this.gl, [cx, cy] = this.cellPx, n = GLYPHS.length, tall = Math.ceil(n / WIDE_ATLAS), at = (l: number): [number, number] => [cx * 2 ** -l, cy * 2 ** -l];
    let y = 0; this.starts = SIZES.map((l) => { const from = y; y += at(l)[1] * tall; return from; });
    const cv = document.createElement("canvas"); cv.width = at(-2)[0] * WIDE_ATLAS; cv.height = y;
    const c = cv.getContext("2d", { willReadFrequently: true })!; c.fillStyle = "#000"; c.fillRect(0, 0, cv.width, y); c.fillStyle = c.strokeStyle = "#fff"; c.textBaseline = "alphabetic"; c.lineJoin = "round";
    SIZES.forEach((l, k) => {
      const [w, h] = at(l); c.font = `400 ${(w / 0.6) * 0.94}px ${this.mono}`; c.lineWidth = w * [0.02, 0.03, 0.06, 0.09, 0.1][k];
      Array.from(GLYPHS).forEach((g, i) => { const x = (i % WIDE_ATLAS) * w, top = this.starts[k] + Math.floor(i / WIDE_ATLAS) * h; c.save(); c.beginPath(); c.rect(x, top, w, h); c.clip(); const m = x + (w - c.measureText(g).width) / 2, b = top + h * 0.75; c.fillText(g, m, b); c.strokeText(g, m, b); c.restore(); });
    });
    const px = c.getImageData(0, 0, cv.width, y).data, one = new Uint8Array(cv.width * y), ramp = new Uint8Array(SHADES * EACH * SIZES.length); this.order = new Uint8Array(SHADES);
    SIZES.forEach((l, k) => {
      const [w, h] = at(l), gain = [1.25, 1.3, 1.45, 1.6, 1.75][k], all: { i: number; c: number }[] = [];
      for (let i = 0; i < n; i++) {
        let sum = 0; for (let b = 0; b < h; b++) for (let a = 0; a < w; a++) { const q = (this.starts[k] + Math.floor(i / WIDE_ATLAS) * h + b) * cv.width + (i % WIDE_ATLAS) * w + a; sum += one[q] = Math.min(255, px[q * 4] * gain); }
        if (i) all.push({ i, c: sum });
      }
      all.sort((a, b) => a.c - b.c); const most = all[all.length - 4].c, least = all[0].c;
      for (let j = 0; j < SHADES; j++) {
        const want = most * Math.pow(j / (SHADES - 1), CURVE), near = [...all].sort((a, b) => Math.abs(a.c - want) - Math.abs(b.c - want));
        for (let e = 0; e < EACH; e++) ramp[(k * EACH + e) * SHADES + j] = want < (least * (e + 0.5)) / EACH ? 0 : near[e].i; if (!k) this.order[j] = near[0].i;
      }
    });
    this.make("atlas", gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, cv.width, y, 0, gl.RED, gl.UNSIGNED_BYTE, one);
    this.make("ramp", gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, SHADES, EACH * SIZES.length, 0, gl.RED, gl.UNSIGNED_BYTE, ramp);
  }

  private word(): void {
    const gl = this.gl, lines = ["after", "trace"];
    const k = Math.min(2, 2048 / Math.max(this.width, this.height));
    const cv = document.createElement("canvas"); cv.width = Math.round(this.width * k); cv.height = Math.round(this.height * k);
    const c = cv.getContext("2d")!, font = (s: number) => `700 ${s}px ${this.display}`;
    c.font = font(100);
    const size = Math.min((100 * cv.width * 0.84) / Math.max(...lines.map((l) => c.measureText(l).width)), cv.height * 0.42);
    c.font = font(size); c.fillStyle = "#fff"; c.textAlign = "center"; c.filter = `blur(${Math.max(1, this.cw * k * 0.22)}px)`;
    const tallness = size * 0.62, lead = size * 0.86, y0 = cv.height * 0.47 + tallness / 2 - ((lines.length - 1) * lead) / 2;
    lines.forEach((l, i) => c.fillText(l, cv.width / 2, y0 + i * lead));
    // On its own black, so that a large character sees how much of it is letter.
    c.globalCompositeOperation = "destination-over"; c.filter = "none"; c.fillStyle = "#000"; c.fillRect(0, 0, cv.width, cv.height);
    this.make("word", gl.LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, cv); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.generateMipmap(gl.TEXTURE_2D);
    // The way in is the thickest ink there is, so that it fills the page first.
    const px = c.getImageData(0, 0, cv.width, cv.height).data, step = Math.max(2, Math.round(size * 0.02));
    let best = -1; const ink = (x: number, y: number) => x >= 0 && y >= 0 && x < cv.width && y < cv.height && px[(Math.round(y) * cv.width + Math.round(x)) * 4] > 200;
    for (let y = 0; y < cv.height; y += step) for (let x = 0; x < cv.width; x += step) {
      if (!ink(x, y)) continue;
      let r = 0; while (r < size && [0, 1, 2, 3, 4, 5, 6, 7].every((a) => ink(x + Math.cos(a * 0.785) * r, y + Math.sin(a * 0.785) * r))) r += step / 2;
      const score = r - Math.abs(x - cv.width / 2) * 0.004;
      if (score > best) { best = score; this.focus = { x: x / k, y: y / k }; }
    }
  }

  setSource(s: Source | null): void { this.src = s; this.seen = -1; this.lay(); }
  lay(): void {
    // Whoever is in the round is remembered in a square of the page that moves with them.
    if (this.real) { const k = this.height * 1.06; this.rect = [this.width * this.anchor - k / 2, this.height * this.rise - k / 2, k, k]; this.pan = { x: 0, y: 0 }; this.dolly = 1; return; }
    const s = this.src; if (!s?.video.videoWidth) return;
    const vw = s.video.videoWidth / (s.packed ? 2 : 1), vh = s.video.videoHeight, wide = s.packed && this.width > this.height * 1.15;
    // On a wide page the street stands to the right of the words, whole.
    const k = wide ? Math.max((this.height * 1.1) / vh, (this.width * 0.66) / vw) : Math.max(this.width / vw, this.height / vh), w = vw * k, h = vh * k;
    this.rect = [wide ? this.width - w : (this.width - w) / 2, (this.height - h) * (s.packed ? 0.12 : 0.5), w, h];
  }

  /** Change what is being looked at: somebody in the round, or a video. */
  swap(real: boolean): void { this.real = real; this.seen = -1; this.lay(); }
  /** Something on the page, as a box in what is remembered. */
  toMemory([x, y, w, h]: Rect): { x: number; y: number; w: number; h: number } { const [a, b, c, d] = this.rect; return { x: (x - a) / c, y: (y - b) / d, w: w / c, h: h / d }; }

  /** Aim: put this point of the footage at this point of the page, as far as its edges allow. */
  aim(u: number, v: number, x: number, y: number, dolly: number): { x: number; y: number } {
    const [rx, ry, rw, rh] = this.rect, cx = this.width / 2, cy = this.height / 2, U = this.src?.mirror ? 1 - u : u;
    const hold = (p: number, r: number, R: number, V: number) => Math.min(r + R - V / 2 - V / 2 / dolly, Math.max(r - V / 2 + V / 2 / dolly, p));
    return { x: hold(rx + U * rw - cx - (x - cx) / dolly, rx, rw, this.width), y: hold(ry + v * rh - cy - (y - cy) / dolly, ry, rh, this.height) };
  }
  /** Where a box in the footage is on the page, css px. */
  toPage(b: { x: number; y: number; w: number; h: number }): [number, number, number, number] {
    const [rx, ry, rw, rh] = this.rect, cx = this.width / 2, cy = this.height / 2, u = this.src?.mirror ? 1 - b.x - b.w : b.x;
    return [(rx + u * rw - this.pan.x - cx) * this.dolly + cx, (ry + b.y * rh - this.pan.y - cy) * this.dolly + cy, b.w * rw * this.dolly, b.h * rh * this.dolly];
  }

  /** Put everybody under another effect. Characters turn over one at a time. */
  turnTo(look: number, quick = 0.5): void { if (look === this.look) return; this.from = this.look; this.look = look; this.turned = 0; this.quick = quick; }

  /** What is in every cell right now, all of it in the size things fall in: x, y, character, ink. */
  private read(): number[][] {
    const gl = this.gl, cols = this.cols * 2, rows = this.rows * 2, px = new Uint8Array(cols * rows * 4), out: number[][] = [];
    this.compute(1); this.target(this.tex.cells, null, 1); gl.readPixels(0, 0, cols, rows, gl.RGBA, gl.UNSIGNED_BYTE, px);
    for (let i = 0; i < cols * rows; i++) if (px[i * 4]) out.push([i % cols, (i / cols) | 0, px[i * 4], px[i * 4 + 1]]);
    return out;
  }

  /** Let go of everything on screen. It comes away in holes, then all at once. */
  crumble(x: number, y: number): void {
    const cx = (x / this.cw) * 2, cy = (y / this.ch) * 2, rows = this.rows * 2;
    const all = this.read(), spare = 1 - Math.min(1, (this.cols * rows * 0.3) / Math.max(1, all.length));
    this.loose = all.map(([gx, gy, g, b]) => {
      const seed = Math.random(), far = Math.hypot((gx - cx) * 0.6, gy - cy) / rows;
      return { x: gx, y: gy, vx: (Math.random() + Math.random() + Math.random() - 1.5) * this.cols * 0.42 + (gx - cx) * 0.25, vy: -Math.random() * rows * 0.24, g, b, wait: Math.pow(seed, 0.6) * 0.34 + far * 0.3, down: false, fx: gx, fy: gy, tx: 0, ty: 0, tg: 0, tb: 0, go: 0, seed, extra: Math.random() < spare };
    });
    this.heap = new Int16Array(this.cols * 2);
    this.phase = "fall"; this.settle = 0; this.since = this.clock; this.scene = NOTHING;
  }

  /** The camera leaves this moment by way of somebody in it. What is seen after this is behind them. */
  leave(b: { x: number; y: number; w: number; h: number }, fx: number, fy: number): void {
    const gl = this.gl, [x, y, w, h] = this.toPage(b);
    this.left = { rect: [...this.rect], at: [this.pan.x, this.pan.y, this.dolly], box: [b.x, b.y, b.w, b.h], page: [x, y, w, h], focus: { x: x + w * fx, y: y + h * fy }, dim: this.dim };
    this.leftReal = this.real;
    gl.viewport(0, 0, SIDE, SIDE); this.film(DEPTH);
    this.scene = THROUGH; this.zoom = 1; this.through = 0; this.boxes = [];
  }

  /** Pick the heap up and set it down as something else. A burst goes up first, and comes down as it. */
  gather(scene: number, burst = false): void {
    this.burst = burst; this.scene = scene; if (scene === NAME) { this.zoom = 1; this.through = 0; }
    const will = this.read(), have = this.loose, cols = this.cols * 2, rows = this.rows * 2; if (!have.length) { this.phase = ""; this.settle = 1; return; }
    have.sort((a, b) => a.x - b.x + (a.seed - b.seed) * cols * 0.3);
    will.sort((a, b) => a[0] - b[0]);
    const n = Math.max(have.length, will.length), next: Loose[] = [];
    for (let i = 0; i < n; i++) {
      const p = have[Math.floor((i * have.length) / n)], w = will.length ? will[Math.floor((i * will.length) / n)] : null;
      const extra = i > 0 && have[Math.floor(((i - 1) * have.length) / n)] === p;
      const spare = !!w && i > 0 && will[Math.floor(((i - 1) * will.length) / n)] === w;
      next.push({ ...p, fx: p.x, fy: p.y, tx: w ? w[0] : p.x, ty: w ? w[1] : p.y, tg: w && !spare ? w[2] : 0, tb: w ? w[3] : 0, b: extra && !burst ? 0 : p.b, go: Math.random() * 0.34 + (1 - p.y / rows) * 0.17, seed: Math.random(),
        mx: (p.x + (w ? w[0] : p.x)) / 2 + (Math.random() - 0.5) * cols * 0.5, my: Math.min(p.y, w ? w[1] : p.y) - (0.1 + Math.random()) * rows * 0.42 });
    }
    this.loose = next; this.phase = "gather"; this.settle = 0; this.since = this.clock;
  }

  private carry(dt: number): void {
    const { grid } = this, cols = this.cols * 2, rows = this.rows * 2, t = this.clock - this.since;
    grid.fill(0);
    const put = (x: number, y: number, g: number, b: number) => {
      const i = Math.round(x), j = Math.round(y); if (!g || b < 8 || i < 0 || j < 0 || i >= cols || j >= rows) return;
      const at = (j * cols + i) * 4; if (grid[at + 1] <= b) { grid[at] = g; grid[at + 1] = b; }
    };
    const long = this.burst ? 1.45 : 1, wave = (p: Loose) => { const w = WAVES[Math.min(WAVES.length - 1, Math.floor(t / 0.17 + p.seed * 0.7))]; return w.length ? w[Math.floor(p.seed * 997) % w.length] : other(p, 16); };
    const other = (p: Loose, rate: number): number => 1 + ((Math.floor(t * rate + p.seed * 97) * 31 + Math.floor(p.seed * 997)) % (GLYPHS.length - 1));
    let moving = 0;
    for (const p of this.loose) {
      if (this.phase === "fall") {
        if (!p.down && t > p.wait) {
          p.vy += rows * 3.4 * dt; p.x += p.vx * dt; p.y += p.vy * dt;
          if (p.x < 0 || p.x > cols - 1) { p.vx *= -0.4; p.x = Math.min(cols - 1, Math.max(0, p.x)); }
          let i = Math.round(p.x); const floor = () => rows - 1 - this.heap[i];
          if (p.y >= floor()) {
            if (p.extra) { p.down = true; p.b = 0; p.y = rows; continue; }
            // Roll downhill until there is somewhere to lie.
            const reach = 1 + Math.floor(p.seed * 4);
            for (let s = 0; s < 60; s++) { const L = i >= reach ? this.heap[i - reach] : 999, R = i < cols - reach ? this.heap[i + reach] : 999, me = this.heap[i]; if (L < me && (L < R || (L === R && (p.seed * 9) % 1 < 0.5))) i -= reach; else if (R < me) i += reach; else break; }
            p.x = i; p.y = floor(); this.heap[i]++; p.down = true; p.g = other(p, 1); p.b = Math.max(p.b, 150);
          }
        }
        if (!p.down) moving++;
        put(p.x, p.y, p.down || t < p.wait ? p.g : other(p, 14), p.b);
      } else {
        const u = Math.min(1, Math.max(0, (t - p.go) / (0.62 * long))), e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
        if (u < 1) moving++;
        if (this.burst) { const k = Math.pow(u, 0.8), a = (1 - k) * (1 - k), m = 2 * k * (1 - k); p.x = a * p.fx + m * p.mx! + k * k * p.tx; p.y = a * p.fy + m * p.my! + k * k * p.ty; }
        else { p.x = p.fx + (p.tx - p.fx) * e; p.y = p.fy + (p.ty - p.fy) * e - Math.sin(u * Math.PI) * rows * 0.05 * p.seed; }
        if (u >= 1) put(p.tx, p.ty, p.tg, p.tb * (1 - this.settle));
        else put(p.x, p.y, u > 0 ? (this.burst ? wave(p) : other(p, 16)) : p.g, u > 0 ? Math.max(p.b, p.tg ? p.tb * u : p.b * (1 - u)) : p.b);
      }
    }
    // What they are becoming may be moving, so it takes over as they land.
    if (this.phase === "gather") this.settle = Math.min(1, Math.max(0, (t - 0.5 * long) / 0.62));
    if (!moving && this.phase === "gather" && this.settle >= 1) { this.phase = ""; this.loose = []; }
    const gl = this.gl; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex.over); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, cols, rows, gl.RGBA, gl.UNSIGNED_BYTE, grid);
  }

  private upload(): boolean {
    if (this.real) { this.lay(); this.world.draw(this.clock); return true; }
    const s = this.src, v = s?.video; if (v instanceof Reel) v.step();
    if (!s || !v || v.readyState < 2 || !v.videoWidth) return false;
    if (v.currentTime === this.seen) return true;
    if (this.seen < 0) this.lay();
    this.seen = v.currentTime;
    const gl = this.gl; gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex.video); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, v instanceof Reel ? v.picture! : v);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.generateMipmap(gl.TEXTURE_2D);
    const m = s.mask?.(); if (m) { gl.bindTexture(gl.TEXTURE_2D, this.tex.mask); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, m); }
    return true;
  }

  private bind(p: Program, list: string[], hist = false): void {
    const gl = this.gl; gl.useProgram(p.p);
    list.forEach((k, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, this.tex[k]); gl.uniform1i(p.u(/^[ab]\d$/.test(k) ? `uS${k[0] === "a" ? 0 : 1}` : `u${k[0].toUpperCase()}${k.slice(1)}`), i); });
    if (hist) { gl.activeTexture(gl.TEXTURE0 + list.length); gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.hist); gl.uniform1i(p.u("uHist"), list.length); gl.uniform1i(p.u("uHead"), this.head); }
  }
  private target(a: WebGLTexture, b: WebGLTexture | null = null, level = 0): void {
    const gl = this.gl; gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, a, level);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, b, 0);
    gl.drawBuffers(b ? [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1] : [gl.COLOR_ATTACHMENT0]);
  }

  /** Put what is in front of the camera into one layer of the memory. */
  private film(layer: number): void {
    const gl = this.gl;
    // The layer about to be written must not be bound for reading.
    gl.activeTexture(gl.TEXTURE0 + 2); gl.bindTexture(gl.TEXTURE_2D_ARRAY, null); gl.activeTexture(gl.TEXTURE0 + 8); gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, null, 0);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this.hist, 0, layer); gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    this.bind(this.sense, ["video", "mask"]); gl.uniform1f(this.sense.u("uPacked"), this.real ? 2 : this.src?.packed ? 1 : 0);
    if (this.real) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.world.out); }
    gl.uniform4f(this.sense.u("uRect"), ...this.rect); gl.uniform2f(this.sense.u("uGrid"), this.cols * this.cw, this.rows * this.ch); gl.uniform1f(this.sense.u("uWhole"), this.whole ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private remember(): void {
    const gl = this.gl;
    this.head = (this.head + 1) % DEPTH; this.filmed = this.clock;
    gl.viewport(0, 0, SIDE, SIDE);
    this.film(this.head);
    const r = this.flip, w = (this.flip ^= 1);
    this.target(this.tex[`a${w}`], this.tex[`b${w}`]);
    this.bind(this.state, [`a${r}`, `b${r}`], true); gl.uniform1f(this.state.u("uFade"), STEP / Math.max(0.2, this.alter[0]));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex[`b${w}`]); gl.generateMipmap(gl.TEXTURE_2D);
  }

  private label(): void {
    const { cols, rows, written: d } = this, gl = this.gl;
    d.fill(0);
    const write = (x: number, y: number, s: string) => { if (this.quiet.some(([qx, qy, qw, qh]) => y > qy - this.ch && y < qy + qh && x < qx + qw && x + s.length * this.cw > qx)) return; const i0 = Math.round(x / this.cw), j = Math.floor(y / this.ch); if (j < 0 || j >= rows) return; for (let k = 0; k < s.length; k++) { const i = i0 + k; if (i >= 0 && i < cols) d[j * cols + i] = G(s[k]) + 1; } };
    if (this.scene === WATCH && this.lines > 0.5) for (const b of this.boxes) if (b.on > 0.9) {
      const [x, y, w, h] = this.toPage(b);
      write(x, y - this.ch * 0.8, `${b.tag ?? `id ${String(b.id % 100).padStart(2, "0")}`}${b.hot && this.caption ? ` ${this.caption}` : ""} `);
      if (b.hot) write(x, y + h + this.ch * 0.9, `x${Math.round(x + w / 2)} y${Math.round(y + h / 2)} `);
    }
    if (this.scene === WATCH || this.scene === NAME) for (const n of this.notes) write(n.x, n.y, n.s);
    if (this.scene === WATCH && this.hand) write(this.hand.x + HAND + this.cw, this.hand.y - HAND + this.ch * 0.5, "you");
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex.caption);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, cols, rows, 0, gl.RED, gl.UNSIGNED_BYTE, d);
  }

  private hush(): Float32Array { const q = new Float32Array(8); this.quiet.slice(0, 2).forEach((v, i) => q.set(v, i * 4)); return q; }

  /** How often one character has to come apart before it is of the largest ordinary size, if it is as large as the page. */
  get most(): number { return Math.max(3, Math.round(Math.log2(this.height / this.ch))); }
  /** Where characters larger than that start, css px, so that they come apart into the ordinary ones; and which of them is in the middle. */
  private corner(): { x: number; y: number; i: number; j: number } {
    const k = 2 ** this.most, [w, h] = [this.cw * k, this.ch * k], mid = (v: number, c: number) => Math.round(v / 2 / (c * 4)) * c * 4, [mx, my] = [mid(this.width, this.cw), mid(this.height, this.ch)], i = Math.max(0, Math.ceil((mx - w / 2) / w)), j = Math.max(0, Math.ceil((my - h / 2) / h));
    return { x: mx - w / 2 - i * w, y: my - h / 2 - j * h, i, j };
  }

  private compute(force = this.force): void {
    const gl = this.gl, p = this.see, from = this.corner(), k = Math.ceil(this.huge), big = k > 2 && force === this.force;
    this.label();
    this.bind(p, [`a${this.flip}`, `b${this.flip}`, "word", "caption", "wake", "ramp", "video", "mask"], true);
    gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, this.world.out); gl.uniform1i(p.u("uWorld"), 9); gl.uniform2f(p.u("uGrid"), this.cols * this.cw, this.rows * this.ch);
    gl.uniform1f(p.u("uReal"), this.real ? 1 : 0); gl.uniform1f(p.u("uLeftReal"), this.leftReal ? 1 : 0); gl.uniform1f(p.u("uApart"), this.real ? 0.15 : 0.055);
    const v = this.src?.video, cell = Math.sqrt(this.cw * this.ch), packed = this.src?.packed ? 1 : 0;
    gl.uniform1f(p.u("uPacked"), packed); gl.uniform1f(p.u("uWhole"), this.whole ? 1 : 0);
    gl.uniform1f(p.u("uFilmLod"), v?.videoWidth ? Math.log2((cell / this.dolly) * Math.sqrt((v.videoWidth / (packed + 1) / this.rect[2]) * (v.videoHeight / this.rect[3]))) : 0);
    gl.uniform1f(p.u("uWordLod"), Math.log2((cell * Math.min(2, 2048 / Math.max(this.width, this.height))) / this.zoom));
    gl.uniform4f(p.u("uRect"), ...this.rect); gl.uniform1f(p.u("uMirror"), !this.real && this.src?.mirror ? 1 : 0); gl.uniform1f(p.u("uDolly"), this.dolly);
    gl.uniform2f(p.u("uPan"), this.pan.x, this.pan.y); gl.uniform2f(p.u("uView"), this.width, this.height); gl.uniform2f(p.u("uBase"), this.cw, this.ch);
    gl.uniform1f(p.u("uTime"), this.clock); gl.uniform1i(p.u("uScene"), this.scene); gl.uniform4fv(p.u("uQuiet"), this.hush()); gl.uniform1f(p.u("uScan"), this.scan);
    const l = this.left, f = this.scene === THROUGH ? l.focus : this.focus;
    gl.uniform4f(p.u("uZoom"), f.x, f.y, this.zoom, this.through);
    gl.uniform4f(p.u("uLeft"), ...l.rect); gl.uniform4f(p.u("uLeftBox"), ...l.box); gl.uniform3f(p.u("uLeftAt"), ...l.at); gl.uniform1f(p.u("uLeftDim"), l.dim);
    gl.uniform1f(p.u("uSplit"), this.split); gl.uniform1f(p.u("uDim"), this.dim); gl.uniform1i(p.u("uLookA"), this.split > -1e5 ? this.above : this.from); gl.uniform1i(p.u("uLookB"), this.look); gl.uniform1f(p.u("uTurn"), this.turned); gl.uniform1fv(p.u("uAlter"), this.alter);
    const list = this.boxes.slice(0, BOXES); gl.uniform1i(p.u("uBoxes"), list.length);
    if (list.length) { gl.uniform4fv(p.u("uBox"), list.flatMap((b) => this.toPage(b))); gl.uniform1iv(p.u("uBoxLook"), list.map((b) => (b.on > 0.6 ? b.look : FAINT))); gl.uniform1iv(p.u("uBoxId"), list.map((b) => b.id % 100)); gl.uniform1fv(p.u("uBoxSharp"), list.map((b) => (b.sharp === undefined ? -9 : this.sharp + (b.sharp - this.sharp) * b.on))); }
    gl.uniform1f(p.u("uKept"), this.kept); gl.uniform1f(p.u("uSharp"), this.sharp); gl.uniform3f(p.u("uFront"), ...(this.front ?? ([-1e6, 0, 0] as const))); gl.uniform4f(p.u("uLens"), this.lens.x, this.lens.y, this.lens.r, this.lens.by);
    const hide = new Float32Array(ROUGH * 4), to = new Float32Array(ROUGH); this.rough.slice(0, ROUGH).forEach((r, i) => { hide.set([r.x, r.y, r.w, r.h], i * 4); to[i] = r.to; }); gl.uniform4fv(p.u("uRough"), hide); gl.uniform1fv(p.u("uRoughTo"), to);
    gl.uniform3i(p.u("uGiant"), this.giant < 0 ? -1 : this.order[Math.round(Math.min(1, this.giant) * (SHADES - 1))], from.i, from.j);
    /** One size: which, where it goes, how large its characters are, where on the page the first of them is. */
    const draw = (lv: number, level: number, times: number, x = 0, y = 0) => {
      this.target(this.tex.cells, null, level); gl.viewport(0, 0, (this.cols * 4) >> level, (this.rows * 4) >> level);
      gl.uniform1f(p.u("uLv"), lv); gl.uniform1f(p.u("uForce"), big ? lv : (force ?? -99)); gl.uniform2f(p.u("uCell"), this.cw * times, this.ch * times); gl.uniform2f(p.u("uFrom"), x, y); gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    if (big) { draw(-k, 4, 2 ** k, from.x, from.y); if (k > this.huge) draw(1 - k, 3, 2 ** (k - 1), from.x, from.y); return; }
    for (const lv of SIZES) if (lv === 0 || force === null || lv === force) draw(lv, FINEST - lv, 2 ** -lv);
  }

  /** The lines over it, as thin as a screen can draw them. */
  private thread(on: number): void {
    const gl = this.gl, n = Math.min(4000, Math.floor(this.strokes.length / 5)); if (!n) return;
    if (!this.threads) {
      const { p } = new Program(gl, THREAD_FS, THREAD_VS), vao = gl.createVertexArray()!, buffer = gl.createBuffer()!, data = new Float32Array(4000 * 5); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      for (const [i, size, at] of [[0, 4, 0], [1, 1, 16]]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, size, gl.FLOAT, false, 20, at); gl.vertexAttribDivisor(i, 1); } this.threads = { p, vao, buffer, data };
    }
    const { p, vao, buffer, data } = this.threads, u = (k: string) => gl.getUniformLocation(p, k); for (let i = 0; i < n * 5; i++) data[i] = this.strokes[i];
    gl.useProgram(p); gl.uniform2f(u("uView"), this.canvas.width / this.dpr, this.canvas.height / this.dpr); gl.uniform1f(u("uDpr"), this.dpr); gl.uniform1f(u("uOn"), on); gl.uniform4fv(u("uQuiet"), this.hush());
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferSubData(gl.ARRAY_BUFFER, 0, data.subarray(0, n * 5));
    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, n); gl.disable(gl.BLEND); gl.bindVertexArray(this.plain); gl.bindBuffer(gl.ARRAY_BUFFER, null);
  }

  /** Hand the last picture to whoever follows the points. It is asked for now and read when it has arrived, so nothing waits. */
  private lend(): void {
    const gl = this.gl, P = gl.PIXEL_PACK_BUFFER, bytes = SIDE * SIDE * 4;
    if (!this.lent) { const buffer = gl.createBuffer()!; gl.bindBuffer(P, buffer); gl.bufferData(P, bytes, gl.STREAM_READ); gl.bindBuffer(P, null); this.lent = { buffer, sync: null, px: new Uint8Array(bytes), at: 0 }; }
    const l = this.lent;
    if (l.sync) {
      const s = gl.clientWaitSync(l.sync, 0, 0); if (s === gl.TIMEOUT_EXPIRED) return;
      gl.deleteSync(l.sync); l.sync = null; if (s !== gl.WAIT_FAILED) { gl.bindBuffer(P, l.buffer); gl.getBufferSubData(P, 0, l.px); gl.bindBuffer(P, null); this.points.push(l.px, l.at); }
    }
    if (l.at === this.filmed) return; l.at = this.filmed;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, null, 0); gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, this.hist, 0, this.head); gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.bindBuffer(P, l.buffer); gl.readPixels(0, 0, SIDE, SIDE, gl.RGBA, gl.UNSIGNED_BYTE, 0); gl.bindBuffer(P, null); l.sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush();
  }

  /** Draw once with everything, unseen, so that nothing is prepared in the middle of a movement. */
  warm(): void {
    const { scene, gl } = this, px = new Uint8Array(4);
    this.remember();
    for (const k of [WATCH, THROUGH, NAME]) { this.scene = k; this.compute(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); }
    this.scene = scene; this.frame(0);
  }

  frame(dt: number): void {
    const gl = this.gl; if (!this.cols || gl.isContextLost()) return;
    this.clock += dt; this.turned = Math.min(1, this.turned + dt / this.quick); this.still(dt);
    if (this.upload()) { this.owed = Math.min(this.owed + dt, STEP * 3); while (this.owed >= STEP) { this.owed -= STEP; this.remember(); } }
    if (this.gripping) this.lend(); else if (this.points.list.length) this.points.forget();
    this.alter[7] = 0.95 + 0.42 * Math.sin(this.clock * 0.6);
    if (this.phase) this.carry(Math.min(dt, 0.033));
    // Nothing to look at has to be drawn too, or what was there last would stay.
    if (this.scene !== NOTHING || !this.phase) this.compute();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    const p = this.ink; this.bind(p, ["cells", "over", "atlas"]); gl.uniform1f(p.u("uSettle"), this.phase ? this.settle : 1);
    gl.uniform2i(p.u("uCellPx"), ...this.cellPx); gl.uniform1iv(p.u("uAt"), this.starts);
    const k = Math.ceil(this.huge), from = this.corner(); gl.uniform3i(p.u("uHuge"), k > 2 ? k : 0, Math.round(from.x * this.dpr), Math.round(from.y * this.dpr)); gl.uniform1f(p.u("uApart"), k - this.huge); gl.uniform2i(p.u("uSize"), this.canvas.width, this.canvas.height); gl.uniform1f(p.u("uDpr"), this.dpr);
    // The box round whoever the camera goes through opens as it gets there.
    const l = this.left, f = l.focus, z = this.zoom, list: { on: number; at: Rect }[] = this.scene === WATCH ? this.boxes.slice(0, BOXES).map((b) => ({ on: b.on, at: this.toPage(b) }))
      : this.scene === THROUGH ? [{ on: 1, at: [f.x + (l.page[0] - f.x) * z, f.y + (l.page[1] - f.y) * z, l.page[2] * z, l.page[3] * z] }] : [];
    if (this.scene === WATCH && this.hand && list.length < BOXES) list.push({ on: 1, at: [this.hand.x - HAND, this.hand.y - HAND, HAND * 2, HAND * 2] });
    gl.uniform1i(p.u("uBoxes"), list.length); gl.uniform1f(p.u("uLines"), this.lines); gl.uniform1f(p.u("uHair"), this.hair); gl.uniform4fv(p.u("uQuiet"), this.hush());
    if (list.length) { gl.uniform4fv(p.u("uBox"), list.flatMap((b) => b.at)); gl.uniform1fv(p.u("uBoxOn"), list.map((b) => b.on)); }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const on = this.phase ? 0 : this.scene === WATCH ? 1 : this.scene === NAME ? this.through - 1 : 0; if (on > 0) this.thread(on);
  }

  dispose(): void { this.src = null; this.gl.getExtension("WEBGL_lose_context")?.loseContext(); }
}
