import { EFFECTS } from "./registry";
import type { EffectDefinition } from "./registry";

/**
 * Compatibility view over the registry.
 *
 * This file used to BE the catalogue: two hand-written arrays of ids, names and
 * descriptions that the browser, the instrument and the result panel each read
 * directly. The registry replaced it as the single source of truth, and this
 * module now derives the same shapes from there so those three components keep
 * working untouched while Phase B replaces them.
 *
 * There is deliberately no effect data below — only a projection. When the
 * public set changes, it changes in `registry/effects.ts` and this file follows.
 */

export interface EffectDef {
  /** Backend preset key. Must not be renamed. */
  id: string;
  name: string;
  description: string;
  /** True when a pre-rendered loop exists under /previews. */
  hasPreview: boolean;
}

/**
 * Loops that exist on disk.
 *
 * Recorded here rather than assumed: these were rendered on a synthetic test
 * pattern rather than on footage, so `hasPreview` means "a file exists", not
 * "this shows the effect". Phase B replaces them with live preview on the
 * visitor's own clip.
 */
const PRERENDERED = new Set([
  "blob_track", "codenet_overlay", "point_cloud", "binary_bloom",
  "crystallize", "ocular_overload", "data_body", "signal_bloom",
]);

/** Every registry entry that the Python pipeline can render, keyed by preset. */
function serverBacked(): { def: EffectDefinition; preset: string }[] {
  const out: { def: EffectDefinition; preset: string }[] = [];
  for (const def of EFFECTS) {
    if (def.export.kind !== "server") continue;
    out.push({ def, preset: def.export.presetId });
  }
  return out;
}

function toDef({ def, preset }: { def: EffectDefinition; preset: string }): EffectDef {
  return {
    id: preset,
    // The old UI title-cased its names; the registry holds the machine voice.
    name: def.name.length > 3 ? def.name[0] + def.name.slice(1).toLowerCase() : def.name,
    description: def.line.replace(/\.$/, ""),
    hasPreview: PRERENDERED.has(preset),
  };
}

const SERVER = serverBacked();

export const FLAGSHIP: EffectDef[] = SERVER.filter((s) => PRERENDERED.has(s.preset)).map(toDef);
export const LAB: EffectDef[] = SERVER.filter((s) => !PRERENDERED.has(s.preset)).map(toDef);
export const ALL_EFFECTS: EffectDef[] = [...FLAGSHIP, ...LAB];

export function findEffect(id: string): EffectDef | undefined {
  return ALL_EFFECTS.find((e) => e.id === id);
}

export function previewSources(id: string): { video: string; poster: string } {
  return { video: `/previews/${id}.mp4`, poster: `/previews/${id}.jpg` };
}

export const SOURCE_PREVIEW = {
  id: "source",
  name: "Original",
  description: "Unprocessed source",
  video: "/previews/source.mp4",
  poster: "/previews/source.jpg",
};

/** Authored mode names, with the technical label retained for clarity. */
export const MODES = [
  { id: "single", name: "Trace", technical: "SINGLE", hint: "One vision system across the clip." },
  { id: "sequence", name: "Cut", technical: "SEQUENCE", hint: "Systems alternate across time." },
  { id: "overlay", name: "Stack", technical: "OVERLAY", hint: "Multiple systems coexist." },
] as const;

export type ModeId = (typeof MODES)[number]["id"];
