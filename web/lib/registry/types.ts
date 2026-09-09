import type { EngineLayer } from "../tracefield/browser/engines";

export type { EngineLayer };

/**
 * The product contract.
 *
 * Aftertrace deliberately has more than one rendering technology: a character
 * field in the browser, a Python/OpenCV pipeline on the server, and room for
 * whatever a future photographic or geometric treatment needs. The mistake
 * would be to force them all through one engine so that the UI can be simple.
 * What they share is not an implementation, it is a CONTRACT:
 *
 *   a source video  ->  a preview  ->  one alterable parameter  ->  a file
 *
 * Everything in this file describes that contract and nothing else. An effect
 * declares what it can actually do; no screen may assume a capability that has
 * not been declared, and no capability is faked on an effect's behalf.
 */

/**
 * How an effect is computed. This is a technology, not a style.
 *
 * `tracefield`   the character-field compositor, rendered live in the browser
 * `server`       a preset in the Python pipeline, rendered on upload
 * `canvas`       a browser effect drawing pixels directly (none yet)
 * `photographic` a future tone/colour transform (none yet)
 * `legacy`       kept for reference, not routed anywhere (none yet)
 */
export type EngineType = "tracefield" | "server" | "canvas" | "photographic" | "legacy";

/**
 * Where an effect may appear.
 *
 * `public`   offered to visitors
 * `lab`      reachable in development only
 * `archived` retained in the codebase, routed nowhere
 *
 * Curation is a change to this field and nothing else. No screen filters by id.
 */
export type Visibility = "public" | "lab" | "archived";

/**
 * How one effect can give way to another.
 *
 * `residue` is only possible where the outgoing effect HAS a memory
 * representation to leave behind — its source is detached while its history
 * decays in place as the arriving effect writes into the same cells. That is a
 * property of the trace field, not a transition anyone can apply.
 *
 * Everything else cuts. The difference is not hidden: an effect that remembers
 * leaves something when it goes, and an effect that does not, does not.
 */
export type TransitionKind = "residue" | "cut";

export interface TransitionSpec {
  /** What this effect can leave behind when it is cut away from. */
  readonly out: readonly TransitionKind[];
  /** How this effect can arrive. */
  readonly in: readonly TransitionKind[];
}

/**
 * Live preview.
 *
 * `live` is the honest flag the UI must read. A server effect has no browser
 * renderer, so it cannot show the visitor's own footage until something has
 * been rendered; a screen that assumes otherwise would have to invent a preview.
 */
export type PreviewSpec =
  | { kind: "tracefield"; live: true; layers: EngineLayer[] }
  | { kind: "server"; live: false; presetId: string }
  | { kind: "none"; live: false };

/** How a finished file is produced. */
export type ExportSpec =
  | { kind: "tracefield-canvas" }
  | { kind: "server"; presetId: string }
  | { kind: "none"; reason: string };

/**
 * The one creative control.
 *
 * Exactly one per effect, and its default must already be the strongest
 * output. It names a real quantity inside the effect — never "intensity".
 */
export interface AlterSpec {
  /** Shown to the visitor, lower case. */
  label: string;
  min: number;
  max: number;
  step: number;
  /** The default, which is the recommended setting. */
  value: number;
  format(v: number): string;
}

/**
 * Which machine reading this treatment corresponds to underneath.
 *
 * Deliberately thin for now. The Inspect layer must adapt to what the machine
 * actually found in a given clip rather than replay a fixed storyboard, so the
 * real mapping is a Phase D/E problem. This field exists so that Phase A does
 * not accidentally close the door on it.
 */
export interface InspectMapping {
  reading: string;
}

export interface EffectDefinition {
  id: string;
  /** Machine voice. Displayed uppercase; stored as written. */
  name: string;
  /** Human voice. One lower-case sentence. */
  line: string;
  family: string;
  engine: EngineType;
  visibility: Visibility;
  /** Position in the public rail. Ignored for lab and archived entries. */
  order: number;
  preview: PreviewSpec;
  export: ExportSpec;
  alter?: AlterSpec;
  transition: TransitionSpec;
  inspect?: InspectMapping;
  /** Why this is not public, when it is not. Kept honest and short. */
  note?: string;
}
