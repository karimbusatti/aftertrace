import { ENGINES, ECHO_VARIANTS, SCENE_LAYER } from "../tracefield/browser/engines";
import type { EffectDefinition, EngineLayer } from "./types";

/**
 * THE REGISTRY.
 *
 * One authoritative list. Every screen reads from here; no component holds an
 * effect array and no component names an effect id. Curating the public set is
 * a change to `visibility` and `order` in this file and nowhere else.
 *
 * The public set is the seven character-field perceptions and nothing else:
 * black and white, all rendered by the same engine, so every move between them
 * can leave residue. The OpenCV treatments that used to alternate with them
 * are in the lab, intact.
 */

/** The trace-field engines, keyed by their id in `browser/engines.ts`. */
const TF = Object.fromEntries(ENGINES.map((e) => [e.id, e]));

function layers(id: string): EngineLayer[] {
  const e = TF[id];
  if (!e) throw new Error(`registry: no trace-field engine "${id}"`);
  return e.layers;
}

/** The perception over the scene it was read from. See `SCENE_LAYER`. */
function overScene(ls: EngineLayer[]): EngineLayer[] {
  return [SCENE_LAYER, ...ls];
}

/** A trace field remembers, so it can leave residue. Everything else cuts. */
const TRACEFIELD_TRANSITION = { out: ["residue", "cut"], in: ["cut"] } as const;
const CUT_ONLY = { out: ["cut"], in: ["cut"] } as const;

/**
 * Server presets that are kept but not offered.
 *
 * Nothing here is deleted: every one of these still renders, and promoting one
 * is a change of `visibility`. Names and descriptions are the ones the
 * pipeline has always used.
 */
const ARCHIVED_PRESETS: [id: string, name: string, line: string][] = [
  ["blob_track", "Blob Track", "boxes and ids over the footage."],
  ["codenet_overlay", "CodeNet", "a feature graph, linked by proximity."],
  ["point_cloud", "Point Cloud", "a depth field sampled by luminance."],
  ["binary_bloom", "Binary Bloom", "the subject resolved to ones and zeroes."],
  ["ocular_overload", "Ocular", "contrast threshold and ocular displacement."],
  ["data_body", "Matrix", "glyph density mapped to luminance."],
  ["signal_bloom", "Signal Bloom", "threshold bloom with heat falloff."],
  ["cursor_cloud", "Cursor Cloud", "a field of pointer glyphs."],
  ["neon_glow", "Neon Glow", "an edge outline, cycling hue."],
  ["light_trails", "Light Trails", "long exposure accumulation."],
  ["motion_trace", "Motion Flow", "dense optical flow trails."],
  ["signal_map", "Signal Map", "contour boxes and readouts."],
  ["code_shadow", "Code Shadow", "an ascii density map."],
  ["glyph_trace", "Glyph Trace", "glyphs along detected edges."],
  ["ascii_core", "ASCII Core", "a fine ascii grid."],
  ["slit_scan", "Slit Scan", "time displacement, one row at a time."],
  ["tv_static", "TV Static", "the subject replaced with noise."],
  ["halftone", "Halftone", "dot size by luminance."],
  ["blacktone", "Blacktone", "halftone, inverted."],
  ["ink", "Ink", "an edge-preserving threshold."],
  ["dither_trace", "Dither Trace", "an ordered bayer dither."],
  ["kaleidoscope", "Kaleidoscope", "a polar mirror."],
];

export const EFFECTS: EffectDefinition[] = [
  // ── public ────────────────────────────────────────────────────────────
  {
    id: "trace",
    name: "TRACE",
    line: "what persists.",
    family: "TRACE",
    engine: "tracefield",
    visibility: "public",
    order: 1,
    preview: { kind: "tracefield", live: true, layers: overScene(layers("trace")) },
    export: { kind: "tracefield-canvas" },
    alter: {
      label: "persistence", min: 250, max: 2800, step: 50, value: 900,
      format: (v) => `${(v / 1000).toFixed(2)}s`,
    },
    transition: TRACEFIELD_TRANSITION,
    inspect: { reading: "persistence" },
  },
  {
    id: "contour",
    name: "CONTOUR",
    line: "only the edges it could find.",
    family: "EDGE",
    engine: "server",
    visibility: "lab",
    order: 0,
    preview: { kind: "server", live: false, presetId: "contour_trace" },
    export: { kind: "server", presetId: "contour_trace" },
    alter: {
      label: "edge depth", min: 0.4, max: 2, step: 0.05, value: 1,
      format: (v) => `${v.toFixed(2)}x`,
    },
    transition: CUT_ONLY,
    note: "Moved to the lab when the public set became the seven character-field perceptions. Renders through the server pipeline; nothing about it was removed.",
  },
  {
    id: "flow",
    name: "FLOW",
    line: "only what moves against the scene.",
    family: "FLOW",
    engine: "tracefield",
    visibility: "public",
    order: 3,
    preview: { kind: "tracefield", live: true, layers: overScene(layers("flow")) },
    export: { kind: "tracefield-canvas" },
    alter: {
      label: "motion sensitivity", min: 0.05, max: 0.34, step: 0.01, value: 0.14,
      format: (v) => v.toFixed(2),
    },
    transition: TRACEFIELD_TRANSITION,
    inspect: { reading: "motion" },
  },
  {
    id: "crystallise",
    name: "CRYSTALLISE",
    line: "the image broken onto tracked points.",
    family: "MESH",
    engine: "server",
    visibility: "lab",
    order: 0,
    preview: { kind: "server", live: false, presetId: "crystallize" },
    export: { kind: "server", presetId: "crystallize" },
    alter: {
      label: "fracture", min: 0.4, max: 2.2, step: 0.05, value: 1,
      format: (v) => `${v.toFixed(2)}x`,
    },
    transition: CUT_ONLY,
    note: "Moved to the lab when the public set became the seven character-field perceptions. Renders through the server pipeline; nothing about it was removed.",
  },
  {
    id: "blob",
    name: "BLOB",
    line: "a body as one thing, or two it cannot separate.",
    family: "BLOB",
    engine: "tracefield",
    visibility: "public",
    order: 2,
    preview: { kind: "tracefield", live: true, layers: overScene(layers("blob")) },
    export: { kind: "tracefield-canvas" },
    alter: {
      label: "grouping", min: 0.11, max: 0.34, step: 0.01, value: 0.2,
      format: (v) => v.toFixed(2),
    },
    transition: TRACEFIELD_TRANSITION,
    inspect: { reading: "mass" },
  },
  {
    id: "chromatic",
    name: "CHROMATIC",
    line: "each colour arrives from a different moment.",
    family: "TEMPORAL",
    engine: "server",
    visibility: "lab",
    order: 0,
    preview: { kind: "server", live: false, presetId: "chromatic_ghost" },
    export: { kind: "server", presetId: "chromatic_ghost" },
    alter: {
      label: "delay", min: 0.4, max: 2.4, step: 0.05, value: 1,
      format: (v) => `${v.toFixed(2)}x`,
    },
    transition: CUT_ONLY,
    note: "The one deliberately extreme legacy treatment in the provisional set. Its channel delay is a real temporal offset, which is why it survived the audit.",
  },
  {
    id: "strata",
    name: "STRATA",
    line: "change, filed by how old it is.",
    family: "DIFFERENCE",
    engine: "tracefield",
    visibility: "public",
    order: 4,
    preview: { kind: "tracefield", live: true, layers: overScene(layers("strata")) },
    export: { kind: "tracefield-canvas" },
    alter: {
      label: "temporal depth", min: 0.4, max: 3, step: 0.05, value: 1,
      format: (v) => `${v.toFixed(2)}x`,
    },
    transition: TRACEFIELD_TRANSITION,
    inspect: { reading: "change" },
  },
  {
    id: "identity",
    name: "IDENTITY",
    line: "a number where a person was.",
    family: "IDENTITY",
    engine: "tracefield",
    visibility: "public",
    order: 6,
    preview: { kind: "tracefield", live: true, layers: overScene(layers("identity")) },
    export: { kind: "tracefield-canvas" },
    alter: {
      label: "track duration", min: 2, max: 26, step: 1, value: 8,
      format: (v) => `${Math.round(v)} frames`,
    },
    transition: TRACEFIELD_TRANSITION,
    inspect: { reading: "identity" },
  },

  // ── lab ───────────────────────────────────────────────────────────────
  {
    id: "echo",
    name: "ECHO",
    line: "four moments, remembered differently.",
    family: "ECHO",
    engine: "tracefield",
    visibility: "public",
    order: 7,
    preview: { kind: "tracefield", live: true, layers: overScene(ECHO_VARIANTS.a) },
    export: { kind: "tracefield-canvas" },
    alter: {
      label: "memory depth", min: 0.35, max: 2.6, step: 0.05, value: 1,
      format: (v) => `${v.toFixed(2)}x`,
    },
    transition: TRACEFIELD_TRANSITION,
    inspect: { reading: "memory" },
    note: "Exceptional on a continuous single-subject shot, weaker on cut-heavy footage. Public by request; the caveat stands.",
  },
  {
    id: "feature",
    name: "FEATURE",
    line: "what it could hold on to.",
    family: "FEATURE",
    engine: "tracefield",
    visibility: "public",
    order: 5,
    preview: { kind: "tracefield", live: true, layers: overScene(layers("feature")) },
    export: { kind: "tracefield-canvas" },
    alter: {
      label: "attention", min: 80, max: 420, step: 10, value: 300,
      format: (v) => `${Math.round(v)} points`,
    },
    transition: TRACEFIELD_TRANSITION,
    inspect: { reading: "persistence" },
  },

  // ── archived ──────────────────────────────────────────────────────────
  ...ARCHIVED_PRESETS.map<EffectDefinition>(([id, name, line]) => ({
    id,
    name,
    line,
    family: "LEGACY",
    engine: "server" as const,
    visibility: "archived" as const,
    order: 0,
    preview: { kind: "server" as const, live: false, presetId: id },
    export: { kind: "server" as const, presetId: id },
    transition: CUT_ONLY,
  })),
];
