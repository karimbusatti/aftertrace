import { EFFECTS } from "./effects";
import type { EffectDefinition, TransitionKind, Visibility } from "./types";

export * from "./types";
export { EFFECTS } from "./effects";

/**
 * Queries over the registry.
 *
 * Every screen asks a question here rather than filtering a list of its own.
 * Nothing exported below mentions a specific effect, which is what makes the
 * public set changeable from one file.
 */

function byOrder(a: EffectDefinition, b: EffectDefinition) {
  return a.order - b.order || a.id.localeCompare(b.id);
}

const BY_ID = new Map(EFFECTS.map((e) => [e.id, e]));

/** The rail, in order. Length is the only count any screen may use. */
export function publicEffects(): EffectDefinition[] {
  return EFFECTS.filter((e) => e.visibility === "public").sort(byOrder);
}

export function effectsWith(visibility: Visibility): EffectDefinition[] {
  return EFFECTS.filter((e) => e.visibility === visibility).sort(byOrder);
}

export function effectById(id: string): EffectDefinition | undefined {
  return BY_ID.get(id);
}

/** Position in the public rail, or -1. */
export function publicIndexOf(id: string): number {
  return publicEffects().findIndex((e) => e.id === id);
}

export function canPreviewLive(e: EffectDefinition): boolean {
  return e.preview.live;
}

export function canExport(e: EffectDefinition): boolean {
  return e.export.kind !== "none";
}

/**
 * What actually happens between two effects.
 *
 * Residue only where the outgoing effect can leave one AND the arriving effect
 * can be written into the same material — which today means both are trace
 * fields. Anything else is a cut, and that difference is left visible on
 * purpose: an effect that remembers leaves something behind when it goes, and
 * an effect that does not, does not. Faking residue for a renderer with no
 * memory representation would be the machine claiming a capability it lacks.
 */
export function transitionBetween(
  from: EffectDefinition | null,
  to: EffectDefinition
): TransitionKind {
  if (!from) return "cut";
  const sameMaterial = from.engine === "tracefield" && to.engine === "tracefield";
  if (!sameMaterial) return "cut";
  return from.transition.out.includes("residue") ? "residue" : "cut";
}

/**
 * Registry invariants, checked once in development.
 *
 * A duplicate id or a duplicated rail position is the kind of mistake that
 * shows up as a screen quietly rendering the wrong effect, so it is worth
 * failing loudly at import time instead.
 */
export function validateRegistry(): string[] {
  const problems: string[] = [];
  const ids = new Set<string>();
  for (const e of EFFECTS) {
    if (ids.has(e.id)) problems.push(`duplicate id: ${e.id}`);
    ids.add(e.id);
    if (e.visibility === "public") {
      if (e.order <= 0) problems.push(`${e.id}: public effects need a positive order`);
      if (!e.alter) problems.push(`${e.id}: public effects need one alter control`);
      if (!canExport(e)) problems.push(`${e.id}: public effects must be exportable`);
    }
    if (e.alter && (e.alter.value < e.alter.min || e.alter.value > e.alter.max)) {
      problems.push(`${e.id}: alter default is outside its own range`);
    }
  }
  const orders = publicEffects().map((e) => e.order);
  if (new Set(orders).size !== orders.length) problems.push("duplicate public order");
  return problems;
}

if (process.env.NODE_ENV !== "production") {
  const problems = validateRegistry();
  if (problems.length) {
    console.error("[registry] " + problems.join("\n[registry] "));
  }
}
