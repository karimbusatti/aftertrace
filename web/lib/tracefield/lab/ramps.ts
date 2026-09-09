import { BLANK, type Ramp } from "../ramp";

/**
 * Ramps added for the new families, measured the same way the shipped ones were.
 *
 * MEASUREMENT
 * -----------
 * Each candidate was rendered into an offscreen canvas in IBM Plex Mono at the
 * lab's own cell proportions and its ink taken as mean alpha over the box.
 * Relative coverage, ascending, from that run:
 *
 *   ' ' 0      '.' .0006   '·' .0007   ',' .0010   "'" .0010   ':' .0012
 *   '-' .0013  ';' .0017   '!' .0026   '/' .0028   '\' .0029   '|' .0032
 *   '(' .0038  '1' .0039   '?' .0042   '+' .0044   ']' .0044   '[' .0048
 *   'v' .0048  '<' .0050   '>' .0050   'n' .0057   'o' .0060   '0' .0068
 *   'P' .0069  '8' .0077   'E' .0081   'D' .0085   'R' .0091   'W' .0116
 *   'M' .0118
 *
 * Note what this says about TRACE_RAMP: it is NOT monotonic in ink — '.' sits
 * below '·', '-' below ';', both slashes below '|', and ']' below '['. That is
 * correct and deliberate there, because that ramp is a VOCABULARY ordered by
 * what each mark means about the machine's confidence, and the shipped file
 * says so. It is the right ramp for evidence and the wrong one for mass.
 *
 * WHY MASS NEEDS ITS OWN
 * ----------------------
 * BLOB and IDENTITY measure how solidly a region is held. Rendered through
 * TRACE_RAMP their mid-high range lands on '<' and '>', which in that
 * vocabulary mean "a vector; direction resolved" — a claim about direction
 * that neither effect makes. The glyph would be asserting a measurement that
 * was never taken.
 *
 * MASS_RAMP is therefore monotonic in ink AND consistent in meaning: contact,
 * repeated contact, structure, a crossing, bounded, held, and then two steps
 * of pure density for the core of a body the machine is certain about.
 */
export const MASS_RAMP: Ramp = {
  id: "mass",
  glyphs: [BLANK, "·", ":", ";", "|", "+", "[", "0", "D", "M"],
};

/**
 * A shorter, harder mass ramp. Fewer steps means a body reads as one solid
 * thing rather than as a gradient, which is what the fracture study wants:
 * there, the interesting variation is WHICH cells survive, not how bright
 * each one is, and a long ramp muddies that by making every dropout gradual.
 */
export const MASS_RAMP_HARD: Ramp = {
  id: "mass-hard",
  glyphs: [BLANK, "·", ":", "+", "0", "M"],
};
