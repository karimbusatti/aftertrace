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

/**
 * MEDIA RAMP — for photographic tone, not machine evidence.
 *
 * The trace ramp above is a vocabulary: each glyph means something about
 * confidence. That is right for evidence and wrong for a face. This ramp is
 * chosen for one property only: an even climb in INK COVERAGE.
 *
 * The glyphs and their order are MEASURED, not chosen by eye. Each candidate
 * was rendered in IBM Plex Mono to an offscreen canvas and its coverage taken
 * as mean alpha over the cell; the ramp is then the monotonic sequence whose
 * coverages sit closest to evenly-spaced targets across the full range.
 *
 * Coverage of each step, measured (0 = blank cell, 0.1230 = densest glyph):
 *
 *   ' ' 0.0000   '.' 0.0121   "'" 0.0164   ':' 0.0243   ';' 0.0327
 *   '!' 0.0378   '|' 0.0463   '>' 0.0525   'v' 0.0585   '?' 0.0650
 *   'n' 0.0712   '1' 0.0777   'V' 0.0839   'P' 0.0906   'E' 0.0971
 *   'D' 0.1034   'R' 0.1102   'M' 0.1165   'W' 0.1230
 *
 * Steps are 0.004-0.0085 apart, against a total range of 0.1230.
 *
 * WHY THIS REPLACED THE FIRST ATTEMPT
 * -----------------------------------
 * The first media ramp was `· ' : ; ! 7 ? j t u o c C O Q R B N M`, ordered by
 * assumption. Measured afterwards, it was not monotonic — '7' 0.0723 outranked
 * '?' 0.0650, 'j' 0.0747 outranked 't' 0.0702, and 'c' 0.0608 fell below both
 * 'u' and 'o' — and its levels 6 through 14 spanned an ink range of just 0.018.
 * Nine consecutive steps that the eye could not separate, sitting exactly where
 * skin tone lives. Faces rendered through it came out as flat filled busts with
 * no features, which is precisely the failure this ramp exists to fix.
 *
 * Deliberately not the classic ` .:-=+*#%@`: no '#', '%', '&', '$' or '@',
 * because those are the signature of an ASCII-art converter.
 */
export const MEDIA_RAMP: Ramp = {
  id: "media",
  glyphs: [
    BLANK, ".", "'", ":", ";", "!", "|", ">", "v", "?",
    "n", "1", "V", "P", "E", "D", "R", "M", "W",
  ],
};

/**
 * Coarser media ramp for small blocks, where 19 steps are indistinguishable.
 * Measured the same way; steps are 0.008-0.0136 apart.
 *
 *   ' ' 0.0000  '.' 0.0121  ':' 0.0243  ';' 0.0327  '|' 0.0463  'v' 0.0585
 *   'i' 0.0667  '1' 0.0777  '9' 0.0895  'K' 0.1000  '8' 0.1126  'W' 0.1230
 */
export const MEDIA_RAMP_SHORT: Ramp = {
  id: "media-short",
  glyphs: [BLANK, ".", ":", ";", "|", "v", "i", "1", "9", "K", "8", "W"],
};

/**
 * RESIDUE — what is left when almost nothing is left.
 *
 * Eight steps, none of them dense: the whole ramp lives in the bottom of the
 * ink range so an old trace cannot compete with a live field even where its
 * persistence is still high. Doubled entries at the low end widen the band
 * that renders as a single faint mark, which is what keeps a dying memory
 * reading as texture rather than as a picture.
 */
export const RESIDUE_RAMP: Ramp = {
  id: "residue",
  glyphs: [BLANK, "·", "·", ".", ".", ":", ";", "'"],
};

export const RAMPS: Record<string, Ramp> = {
  [MEDIA_RAMP.id]: MEDIA_RAMP,
  [MEDIA_RAMP_SHORT.id]: MEDIA_RAMP_SHORT,
  [TRACE_RAMP.id]: TRACE_RAMP,
  [TRACE_RAMP_SHORT.id]: TRACE_RAMP_SHORT,
  [TRACE_RAMP_EDGE.id]: TRACE_RAMP_EDGE,
  [RESIDUE_RAMP.id]: RESIDUE_RAMP,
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
