import { BLANK, type Ramp } from "../ramp";

/**
 * MATERIALS — the production browser's answer to the glyph problem.
 *
 * Six treatments rendered through one text engine will read as one effect
 * unless they are made of different stuff. The obvious lever, new glyphs, is
 * closed: block elements (U+2588 and friends) are not in IBM Plex Mono, the
 * browser substitutes another face for them, and the substituted advance width
 * is not the measured one — a single block character shears the entire grid.
 * Measured in the running app: every block, box-drawing and geometric-shape
 * candidate failed the advance test; only ASCII and Latin passed.
 *
 * So material comes from three things the glyph set cannot provide:
 *
 *   GRAIN        cell size per effect. At 9px a mark is a character; at 18px it
 *                is a slab. Same engine, different substance.
 *   STRUCTURE    contiguous fill, hatch on alternate columns, scattered
 *                contact. What the marks DO together, not what each one is.
 *   LAYERS       several fields stacked, each with its own grain and its own
 *                grey. Monochrome is preserved and the greys carry data — age,
 *                depth, confidence — rather than decoration.
 *
 * The ramps below are short on purpose. A long ramp produces a gradient and
 * gradients all look alike; four steps produce a substance.
 *
 * Relative ink, measured in IBM Plex Mono in the running app:
 *   ' ' 0   '.' .0006   '·' .0007   ':' .0012   '-' .0013   '|' .0032
 *   '+' .0044   '0' .0068   'M' .0118
 */

/** BLOB core. Four steps, all heavy: a body, not a gradient. */
export const SOLID: Ramp = {
  id: "solid",
  glyphs: [BLANK, "+", "0", "M"],
};

/** BLOB boundary. Light and broken, so the edge of a mass stays ragged. */
export const RIND: Ramp = {
  id: "rind",
  glyphs: [BLANK, "·", ":", "-", "+"],
};

/** STRATA recent. One mark, one weight: a hatch, not a tone. */
export const HATCH: Ramp = {
  id: "hatch",
  glyphs: [BLANK, "|", "|", "+"],
};

/** Old contact. Dust, and nothing above dust. */
export const DUST: Ramp = {
  id: "dust",
  glyphs: [BLANK, "·", "·", "."],
};

/**
 * The scene underneath a perception. Weight only — no letterforms, nothing
 * directional — so the footage reads as a quiet halftone and every shaped
 * glyph on screen belongs to what the machine marked.
 */
export const SCENE: Ramp = {
  id: "scene",
  glyphs: [BLANK, "·", ".", ".", ":", ":", "-", "="],
};

/** ECHO's oldest layer. Fragments — present, unreadable. */
export const SHARD: Ramp = {
  id: "shard",
  glyphs: [BLANK, ".", ":", "-", "="],
};

/**
 * Greys for stacked layers, brightest first.
 *
 * These are the field's `color`, so they set how present a layer is. The
 * spacing is wide because two adjacent layers a few percent apart read as one
 * layer with noise in it.
 */
export const LAYER_GREY = ["#f0f0ec", "#8d8d86", "#4e4e4a", "#2e2e2c"];
