import type { Compositor } from "../compositor";
import { FRAMING } from "@/lib/framing";
import { MEDIA_RAMP, TRACE_RAMP, TRACE_RAMP_EDGE, type Ramp } from "../ramp";
import { MediaSource } from "../sources/media";
import { FrameReader } from "../lab/reader";
import { BlobTracker } from "../lab/blob";
import { FlowSource } from "../lab/flow";
import { FeatureFieldSource } from "../lab/featurefield";
import { MassSource } from "./mass";
import { EchoLayerSource } from "./echo";
import { EchoCompositionSource, type EchoComposition } from "./echo2";
import { SectionSource } from "./section";
import { NumeralSource } from "./numeral";
import { SOLID, RIND, HATCH, DUST, SHARD, SCENE, LAYER_GREY } from "./materials";

/**
 * The six machine perceptions, as the browser mounts them.
 *
 * An engine is a STACK of fields, not a single one. That is the central
 * decision in this pass: six treatments rendered into one buffer at one grain
 * through one ramp will read as six settings of the same effect, however
 * different their maths is. Giving an engine two or four fields — each with its
 * own cell size, its own material and its own grey — is what lets ECHO's ages
 * occupy space differently and lets a BLOB mass have an inside.
 *
 * Every layer owns its own FrameReader. Sharing one across compositors is not
 * possible: the reader advances on the first compositor that steps it and
 * reports "no new frame" to the second, which would silently freeze every
 * temporal signal on every layer but the first.
 *
 * ONE VARIABLE EACH
 * Each engine exposes exactly one native quantity, and its default already
 * produces the strongest output. The control is hidden behind `alter`; nothing
 * in the default experience presents a setting.
 */

export interface EngineLayer {
  key: string;
  /** Glyph size in px. Line height is derived at 1.22, matching the shipped grid. */
  cell: number;
  ramp: Ramp;
  gamma?: number;
  historyMs?: number;
  historyDiffusion?: number;
  historyFloor?: number;
  /** Layer colour. Greys only; the value carries age, depth or confidence. */
  color: string;
  /**
   * Build the layer. Returns a function that applies the engine's one variable,
   * so a change reconfigures live sources instead of tearing the field down and
   * losing every temporal buffer it had filled.
   */
  setup(c: Compositor, video: () => HTMLVideoElement | null): (v: number) => void;
}

export interface Engine {
  id: string;
  /** Machine name. Uppercase mono in the UI. */
  name: string;
  /** Human line. Lowercase, editorial. */
  line: string;
  /** What the one control alters, in the user's words. */
  variable: { label: string; min: number; max: number; step: number; value: number; unit(v: number): string };
  layers: EngineLayer[];
}

/** Framing shared by every engine, so a cut between them is a cut in treatment only. */
/** Read at setup time, not import time: the framing follows the source. */
const frame = () => ({ fit: "cover" as const, zoom: FRAMING.zoom, fy: FRAMING.fy });
/*
 * One framing for all six. The shipped compositions read this clip at zoom
 * 1.5-2.8 and they are right to: at zoom 1 the crowd is small enough that a
 * pedestrian is four cells across, and every treatment collapses into an even
 * texture with no figure in it. Cropping is shared rather than per-engine
 * because the comparison is supposed to be between perceptions of the same
 * shot, not between framings.
 */

function reader(c: Compositor, video: () => HTMLVideoElement | null): FrameReader {
  const rd = new FrameReader("read", video, frame());
  c.add(rd);
  return rd;
}

/**
 * THE SCENE.
 *
 * Six of the seven perceptions draw only what CHANGES — motion, age, tracked
 * corners, separated bodies. On footage that cuts every second and a half,
 * that left the screen mostly black with marks floating in it, and nobody
 * could tell what the marks were marks OF. The machine's reading needs the
 * thing it is reading.
 *
 * So the footage itself is laid underneath, as characters: a fine, dim
 * luminance field, the same material as everything above it. The perception
 * then reads as what it is — a selection made from a scene you can see —
 * rather than as noise. It is still only glyphs, still black and white.
 */
/**
 * STRATA's change gate. Admitting the strongest sixth of the frame every
 * frame filed most of a hand-held shot as "recent" within half a second, and
 * the section became a wall. A narrower share keeps the bands to what moved.
 */
const STRATA_GATE = { keep: 0.06, gate: 0.13 };

export const SCENE_LAYER: EngineLayer = {
  key: "scene",
  cell: 7,
  ramp: SCENE,
  color: "#55554f",
  setup(c, video) {
    // Tone, not edges: edges are what the perceptions draw, so the scene
    // keeps none of its own and cannot be mistaken for one.
    c.add(new MediaSource("scene", video, { edgeBoost: 0.12, gamma: 1.1, floor: 0.1, ...frame() }));
    return () => {};
  },
};

export const ENGINES: Engine[] = [
  // ---------------------------------------------------------------- TRACE --
  {
    id: "trace",
    name: "TRACE",
    line: "what persists.",
    variable: { label: "persistence", min: 250, max: 2800, step: 50, value: 900, unit: (v) => `${(v / 1000).toFixed(2)}s` },
    layers: [
      {
        key: "trace",
        cell: 9,
        ramp: TRACE_RAMP_EDGE,
        historyMs: 900,
        historyDiffusion: 0.13,
        historyFloor: 0.06,
        color: LAYER_GREY[0],
        setup(c, video) {
          // Structure, not tone. Weighted toward edges, the street's flat grey
          // drops out and what is drawn is the outline of things — which is
          // also what leaves a trail when it moves. Weighted toward tone, a
          // light street filled every cell and the field was a wall; with the
          // old high floor and little edge weight it fell apart into fragments.
          c.add(new MediaSource("m", video, {
            edgeBoost: 0.9, gamma: 1.7, floor: 0.4, ...frame(),
          }));
          return (v) => { c.historyMs = v; };
        },
      },
    ],
  },

  // ------------------------------------------------------------- IDENTITY --
  {
    id: "identity",
    name: "IDENTITY",
    line: "a number where a person was.",
    variable: { label: "track duration", min: 2, max: 26, step: 1, value: 8, unit: (v) => `${v} frames` },
    layers: [
      {
        key: "numeral",
        cell: 9,
        ramp: TRACE_RAMP,
        color: LAYER_GREY[0],
        setup(c, video) {
          const rd = reader(c, video);
          const tracker = new BlobTracker(rd, { patience: 8, holdFrames: 14 });
          c.add(new NumeralSource("id", rd, tracker));
          return (v) => tracker.configure({ patience: Math.round(v), holdFrames: Math.round(6 + v * 1.1) });
        },
      },
    ],
  },

  // ----------------------------------------------------------------- FLOW --
  {
    id: "flow",
    name: "FLOW",
    line: "only what moves is drawn.",
    variable: { label: "motion sensitivity", min: 0.05, max: 0.34, step: 0.01, value: 0.14, unit: (v) => v.toFixed(2) },
    layers: [
      {
        key: "vector",
        cell: 8,
        ramp: TRACE_RAMP_EDGE,
        color: LAYER_GREY[0],
        setup(c, video) {
          const rd = reader(c, video);
          const flow = new FlowSource("flow", rd, { variant: "field" });
          c.add(flow);
          return (v) => flow.configure({ minChange: v });
        },
      },
    ],
  },

  // ----------------------------------------------------------------- BLOB --
  {
    id: "blob",
    name: "BLOB",
    line: "one body, or two the machine cannot separate.",
    variable: { label: "grouping", min: 0.11, max: 0.34, step: 0.01, value: 0.2, unit: (v) => v.toFixed(2) },
    layers: [
      {
        key: "rind",
        cell: 13,
        ramp: RIND,
        color: LAYER_GREY[1],
        setup(c, video) {
          const rd = reader(c, video);
          const tracker = new BlobTracker(rd, { gate: 0.2, keep: 0.3, minArea: 0.005, group: 2 });
          c.add(new MassSource("rind", rd, tracker, { layer: "rind", depth: 1 }));
          return (v) => tracker.configure({ gate: v });
        },
      },
      {
        key: "core",
        cell: 13,
        ramp: SOLID,
        color: LAYER_GREY[0],
        setup(c, video) {
          const rd = reader(c, video);
          const tracker = new BlobTracker(rd, { gate: 0.2, keep: 0.3, minArea: 0.005, group: 2 });
          c.add(new MassSource("core", rd, tracker, { layer: "core", depth: 1 }));
          return (v) => tracker.configure({ gate: v });
        },
      },
    ],
  },

  // ----------------------------------------------------------------- ECHO --
  //
  // The rescued composition. `ECHO_VARIANTS.a` — TERRITORY — is assigned after
  // the array is built, because the variants are defined below it. The version
  // the first study judged is kept as `ECHO_LEGACY_LAYERS` for the before /
  // after comparison; nothing was deleted.
  {
    id: "echo",
    name: "ECHO",
    line: "four moments, remembered differently.",
    variable: { label: "memory depth", min: 0.35, max: 2.6, step: 0.05, value: 1, unit: (v) => `${v.toFixed(2)}x` },
    layers: [],
  },


  // ------------------------------------------------------------- DIFFERENCE --
  {
    id: "strata",
    name: "STRATA",
    line: "a section cut through movement.",
    variable: { label: "temporal depth", min: 0.4, max: 3, step: 0.05, value: 1, unit: (v) => `${v.toFixed(2)}x` },
    layers: [
      {
        key: "old",
        cell: 17,
        ramp: DUST,
        color: LAYER_GREY[2],
        setup(c, video) {
          const rd = reader(c, video);
          const s = new SectionSource("s2", rd, { band: "old", minAge: 15, maxAge: 60, survival: 0.22, ...STRATA_GATE });
          c.add(s);
          return (v) => s.configure({ minAge: Math.round(15 * v), maxAge: Math.round(60 * v) });
        },
      },
      {
        key: "recent",
        cell: 12,
        ramp: HATCH,
        color: LAYER_GREY[1],
        setup(c, video) {
          const rd = reader(c, video);
          const s = new SectionSource("s1", rd, { band: "recent", minAge: 3, maxAge: 10, pitch: 2, ...STRATA_GATE });
          c.add(s);
          return (v) => s.configure({ minAge: Math.max(1, Math.round(3 * v)), maxAge: Math.round(10 * v) });
        },
      },
      {
        key: "now",
        cell: 9,
        ramp: RIND,
        color: LAYER_GREY[0],
        setup(c, video) {
          const rd = reader(c, video);
          const s = new SectionSource("s0", rd, { band: "now", minAge: 0, maxAge: 2, ...STRATA_GATE });
          c.add(s);
          return (v) => s.configure({ maxAge: Math.max(1, Math.round(2 * v)) });
        },
      },
    ],
  },
];

/**
 * ECHO rescue candidates.
 *
 * Three structurally different compositions, built because the study found the
 * shipped ECHO compositionally unresolved and correctly diagnosed that as not a
 * parameter problem. Each is selected in the bench with `?echo=a|b|c`; the
 * default stack above is the version the study judged, kept for the before /
 * after comparison.
 *
 * The ages are deliberately not evenly spaced in any of them. Even spacing is
 * what produced four equal layers averaging into one texture.
 */
function echoLayers(
  composition: EchoComposition,
  spec: { cell: number; age: number; material: "photographic" | "structure" | "mass" | "fragment";
          ramp: Ramp; grey: string; block?: number; erode?: number; survival?: number;
          gate?: number; keep?: number; floor?: number }[]
): EngineLayer[] {
  const ages = spec.map((x) => x.age);
  return spec.map((x, idx) => ({
    key: `${composition}-${idx}`,
    cell: x.cell,
    ramp: x.ramp,
    color: x.grey,
    setup(c, video) {
      const rd = reader(c, video);
      const src = new EchoCompositionSource(`ec${idx}`, rd, {
        composition,
        age: x.age,
        younger: ages.filter((a) => a < x.age),
        material: x.material,
        block: x.block ?? 2,
        erode: x.erode ?? 0,
        survival: x.survival ?? 0.3,
        gate: x.gate ?? 0.15,
        keep: x.keep ?? 0.14,
        floor: x.floor ?? 0.11,
      });
      c.add(src);
      return (v) => src.configure({
        age: Math.round(x.age * v),
        younger: ages.filter((a) => a < x.age).map((a) => Math.round(a * v)),
      });
    },
  }));
}

/** The stack the first study judged. Kept for the before / after comparison. */
// --------------------------------------------------------------- FEATURE --
//
// Promoted from the lab study `feat-anchors`. The drawn quantity is a direct
// measurement — how long the tracker has held a corner — so a two-frame contact
// and a two-second anchor are different glyphs, not different opacities.
//
// What changed on promotion: a short history. Alone, anchors at browsing grain
// are a scatter of marks too sparse to read as a figure (the study rendered
// almost black). Letting each mark persist for a fraction of a second makes the
// held points draw the paths they were held along, which is still nothing but
// the measurement, seen over time.
ENGINES.push({
  id: "feature",
  name: "FEATURE",
  line: "what it could hold on to.",
  variable: { label: "attention", min: 80, max: 420, step: 10, value: 300, unit: (v) => `${Math.round(v)} points` },
  layers: [
    {
      key: "anchors",
      cell: 9,
      ramp: TRACE_RAMP,
      historyMs: 700,
      historyDiffusion: 0.06,
      historyFloor: 0.06,
      color: LAYER_GREY[0],
      setup(c, video) {
        const rd = reader(c, video);
        const f = new FeatureFieldSource("feat", rd, { variant: "anchors", capacity: 300, minDistance: 2 });
        c.add(f);
        return (v) => f.configure({ capacity: Math.round(v) });
      },
    },
  ],
});

export const ECHO_LEGACY_LAYERS: EngineLayer[] = [
  {
    key: "legacy-forgotten", cell: 21, ramp: SHARD, color: LAYER_GREY[3],
    setup(c, video) {
      const rd = reader(c, video);
      const s = new EchoLayerSource("e3", rd, { age: 112, material: "fragment", block: 3, survival: 0.18, gate: 0.22, keep: 0.07 });
      c.add(s);
      return (v) => s.configure({ age: Math.round(112 * v) });
    },
  },
  {
    key: "legacy-old", cell: 15, ramp: SOLID, color: LAYER_GREY[2],
    setup(c, video) {
      const rd = reader(c, video);
      const s = new EchoLayerSource("e2", rd, { age: 40, material: "mass", block: 3, gate: 0.2, keep: 0.11, floor: 0.14 });
      c.add(s);
      return (v) => s.configure({ age: Math.round(40 * v) });
    },
  },
  {
    key: "legacy-recent", cell: 11, ramp: TRACE_RAMP_EDGE, color: LAYER_GREY[1],
    setup(c, video) {
      const rd = reader(c, video);
      const s = new EchoLayerSource("e1", rd, { age: 11, material: "structure", gate: 0.16, keep: 0.13, floor: 0.11 });
      c.add(s);
      return (v) => s.configure({ age: Math.round(11 * v) });
    },
  },
  {
    key: "legacy-now", cell: 8, ramp: MEDIA_RAMP, color: LAYER_GREY[0],
    setup(c, video) {
      const rd = reader(c, video);
      c.add(new EchoLayerSource("e0", rd, { age: 0, material: "photographic", gate: 0.15, keep: 0.085, gain: 1.4, floor: 0.12 }));
      return () => {};
    },
  },
];

export const ECHO_VARIANTS: Record<string, EngineLayer[]> = {
  // A — TERRITORY. Exclusive occupancy; the present takes every cell it can
  // speak for and memory is drawn only on ground it has vacated.
  a: echoLayers("territory", [
    { cell: 21, age: 96, material: "fragment", ramp: SHARD, grey: LAYER_GREY[3], block: 3, survival: 0.34, gate: 0.2, keep: 0.1 },
    { cell: 15, age: 34, material: "mass", ramp: SOLID, grey: LAYER_GREY[2], block: 2, gate: 0.18, keep: 0.13 },
    { cell: 11, age: 9, material: "structure", ramp: TRACE_RAMP_EDGE, grey: LAYER_GREY[1], gate: 0.16, keep: 0.16 },
    { cell: 8, age: 0, material: "photographic", ramp: MEDIA_RAMP, grey: LAYER_GREY[0], gate: 0.15, keep: 0.12 },
  ]),

  // B — DRIFT. Memory held in world coordinates; the frame slides off it.
  b: echoLayers("drift", [
    { cell: 23, age: 140, material: "fragment", ramp: SHARD, grey: LAYER_GREY[3], block: 3, survival: 0.3, gate: 0.2, keep: 0.1 },
    { cell: 17, age: 52, material: "mass", ramp: SOLID, grey: LAYER_GREY[2], block: 2, gate: 0.18, keep: 0.13 },
    { cell: 12, age: 14, material: "structure", ramp: TRACE_RAMP_EDGE, grey: LAYER_GREY[1], gate: 0.16, keep: 0.16 },
    { cell: 8, age: 0, material: "photographic", ramp: MEDIA_RAMP, grey: LAYER_GREY[0], gate: 0.15, keep: 0.12 },
  ]),

  // C — SURVIVAL. Each age eroded harder than the last; the oldest is fragments
  // in a mostly black frame, and the spacing is deliberately lopsided.
  c: echoLayers("survival", [
    { cell: 22, age: 156, material: "fragment", ramp: SHARD, grey: LAYER_GREY[3], block: 3, erode: 3, survival: 0.22, gate: 0.22, keep: 0.08 },
    { cell: 16, age: 52, material: "mass", ramp: SOLID, grey: LAYER_GREY[2], block: 2, erode: 2, gate: 0.19, keep: 0.12 },
    { cell: 11, age: 8, material: "structure", ramp: TRACE_RAMP_EDGE, grey: LAYER_GREY[1], erode: 1, gate: 0.16, keep: 0.17 },
    { cell: 8, age: 0, material: "photographic", ramp: MEDIA_RAMP, grey: LAYER_GREY[0], gate: 0.15, keep: 0.12 },
  ]),
};

/**
 * TERRITORY is the shipped ECHO stack. Chosen over DRIFT and SURVIVAL on the
 * evidence: on a continuous single-subject shot all three resolve, and
 * TERRITORY is the one whose temporal ordering can be read without labels,
 * because its materials degrade in one direction along the path the body
 * actually took. DRIFT is close and reads as smear on a crowd; SURVIVAL erodes
 * to near-nothing at several moments.
 */
ENGINES.find((e) => e.id === "echo")!.layers = ECHO_VARIANTS.a;
ECHO_VARIANTS.legacy = ECHO_LEGACY_LAYERS;
