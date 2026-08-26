/**
 * The glyph ramp.
 *
 * This is the project's vocabulary, not a generic ASCII gradient. The classic
 * ` .:-=+*#%@` ramp is avoided deliberately: it reads as "ASCII art converter",
 * it says nothing about the subject, and everyone has seen it.
 *
 * THE RULE THAT GOVERNS THIS FILE
 * ------------------------------
 * Intensity is not brightness. Intensity is EVIDENCE — how strongly, and for
 * how long, the machine held something at that cell.
 *
 *   low   fleeting contact, a mark that will not survive
 *   mid   linear structure, an edge being followed
 *   high  a bounded, repeatedly-confirmed observation
 *
 * The glyphs are ordered to carry that meaning, not merely to get darker:
 *
 *   ·  .     a single contact, barely registered
 *   :  ;     a contact seen more than once
 *   -  |     structure with direction — an edge the tracker can follow
 *   /  \     structure under motion
 *   +        a crossing; two directions agreeing
 *   <  >     a vector; direction resolved
 *   [  ]     bounded — the machine has enclosed something
 *   0        held. a persistent identity.
 *
 * Reading the ramp top to bottom is meant to read as the tracker gaining
 * confidence, which is exactly what the intensity value means.
 */

export interface Ramp {
  id: string;
  /** Index 0 is blank. Ascending index = stronger evidence. */
  glyphs: string[];
}

/** Blank cell. U+00A0 keeps column geometry under `white-space: pre`. */
export const BLANK = " ";

export const TRACE_RAMP: Ramp = {
  id: "trace",
  glyphs: [BLANK, "·", ".", ":", ";", "-", "|", "/", "\\", "+", "<", ">", "[", "]", "0"],
};

/**
 * A shorter ramp for small blocks, where fifteen steps cannot be told apart at
 * a glance and the extra levels only add noise.
 */
export const TRACE_RAMP_SHORT: Ramp = {
  id: "trace-short",
  glyphs: [BLANK, "·", ":", "-", "|", "+", ">", "[", "0"],
};

/**
 * Contour-weighted variant: mid-range structural glyphs dominate, so edges
 * stay legible while interiors stay quiet. Used by the sparse body style.
 */
export const TRACE_RAMP_EDGE: Ramp = {
  id: "trace-edge",
  glyphs: [BLANK, "·", ".", ":", "-", "|", "/", "\\", "+", "[", "]"],
};

export const RAMPS: Record<string, Ramp> = {
  [TRACE_RAMP.id]: TRACE_RAMP,
  [TRACE_RAMP_SHORT.id]: TRACE_RAMP_SHORT,
  [TRACE_RAMP_EDGE.id]: TRACE_RAMP_EDGE,
};

/**
 * Precompute a 256-entry lookup from quantised intensity to glyph.
 *
 * The renderer runs this per cell per frame — up to 12,000 times at 60fps —
 * so it must be an array index, never a multiply-and-round in the hot loop.
 */
export function buildLookup(ramp: Ramp, gamma = 1): string[] {
  const table = new Array<string>(256);
  const last = ramp.glyphs.length - 1;
  for (let i = 0; i < 256; i++) {
    const v = gamma === 1 ? i / 255 : Math.pow(i / 255, gamma);
    table[i] = ramp.glyphs[Math.min(last, Math.round(v * last))];
  }
  return table;
}
