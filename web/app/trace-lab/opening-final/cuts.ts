import type { Label } from "@/lib/tracefield";

/**
 * Three cuts of the same opening, from one vocabulary.
 *
 * The footage is a real eight-shot CCTV reel and its own hard cuts drive the
 * piece: the video plays start to finish and scenes advance when it crosses a
 * cut. Nothing is seeked, so nothing stalls, and the rhythm of the edit is the
 * rhythm of the actual camera network rather than a timeline we imposed.
 *
 * Shot map, measured from the source:
 *
 *   1  0.00-1.46  elevated crosswalk, dense crowd, subject hard to find
 *   2  1.46-2.79  subject large, walking toward camera
 *   3  2.79-3.96  street level, traffic crossing the foreground
 *   4  3.96-5.29  subway entrance, pedestrians passing in front
 *   5  5.29-6.50  street corner, clean full body
 *   6  6.50-7.62  crowd crossing, SUBJECT ABSENT
 *   7  7.62-8.75  close-up head and shoulders
 *   8  8.75-10.0  high angle, wide, subject tiny
 *
 * One deliberate departure from the brief's ordering: the brief asked for an
 * empty camera and then a reacquisition elsewhere. In this footage the shot
 * after the empty crowd IS the close-up. Losing someone in a crowd and then
 * being face to face with them is a harder cut than finding them again at a
 * distance, so reacquisition and the intrusive close-up are the same beat.
 */

/**
 * Shot boundaries, plus two beats taken INSIDE a shot.
 *
 * `contact` splits shot 2 so the person can arrive sharp and only then start
 * leaving a trace: acquisition and memory are different ideas and want
 * different pictures, even though the camera never cut between them.
 */
export const SHOT = {
  s1: 1.46,
  contact: 2.15,
  s2: 2.79, s3: 3.96, s4: 5.29,
  s5: 6.50, s6: 7.62,
  /** Inside shot 7: the face has been held long enough; start losing it. */
  faceDecay: 8.18,
  s7: 8.75, end: 9.96,
} as const;

export type SlotId = "wide" | "body" | "residue" | "face" | "echo";
export type RampId = "media" | "media-short" | "trace-edge";

export interface SlotState {
  /** Visible on screen. A block may sample while invisible — see `source`. */
  on: boolean;
  /**
   * Sampling the video this scene.
   *
   * Independent of `on`: a block with `source` true and `on` false runs and
   * accumulates without being seen, which is how a small block can arrive at a
   * later scene already holding a memory of an earlier one. `false` with `on`
   * true means the block is showing memory alone.
   */
  source: boolean;
  /**
   * Persistence floor. Cells below it are cut, and lone survivors go with them,
   * so a fading trace stops having a rectangular edge.
   */
  floor?: number;
  historyMs: number;
  diffusion: number;
  ramp?: RampId;
  /** Empty the memory when this block turns on. */
  resetOnEnter?: boolean;
  /** Labels written INTO the field, never floating above it. */
  labels?: Label[];
  /** Tone shaping, merged over the base. */
  localContrast?: number;
  gamma?: number;
}

export interface Mark {
  text: string;
  /** Percent of the stage. */
  x: number;
  y: number;
  align?: "left" | "right";
  kind: "machine" | "human";
}

export interface Scene {
  id: string;
  /** Advance when video.currentTime passes this. */
  untilVideo?: number;
  /** Advance after this many ms. Used before playback and after it ends. */
  ms?: number;
  slots: Partial<Record<SlotId, SlotState>>;
  marks?: Mark[];
}

export type CutId = "A" | "B" | "C";

const off: SlotState = { on: false, source: false, historyMs: 0, diffusion: 0 };

/** Camera identity, written small into the field itself. */
const id03 = (x: number, y: number): Label[] => [
  { text: "03", x, y, weight: 0.55 },
];

/* ------------------------------------------------------------------ CUT A */
/**
 * SILENCE. The most reduced version: two machine marks in the whole piece,
 * one block on screen at a time until the final composition, long holds.
 */
const CUT_A: Scene[] = [
  { id: "black", ms: 440, slots: {} },

  // SHOT 1 — a crowd. The subject is in there and the viewer has to find them.
  { id: "camera-01", untilVideo: SHOT.s1,
    slots: { wide: { on: true, source: true, historyMs: 260, diffusion: 0, resetOnEnter: true } },
    // Sits BELOW the camera field, in black. A label laid over the field
    // becomes a badge floating on an image, which is the one thing the
    // machine-information rule forbids.
    marks: [{ text: "CAM 03", x: 6, y: 31, kind: "machine" }] },

  // SHOT 2 — hard cut. One person, close, sharp, no memory yet.
  { id: "contact", untilVideo: SHOT.contact,
    slots: { body: { on: true, source: true, historyMs: 280, diffusion: 0, resetOnEnter: true } } },

  // Still shot 2. Memory switches on: the walked-through poses stay behind.
  // This is the signature image of the whole project.
  { id: "held", untilVideo: SHOT.s2,
    slots: {
      body: { on: true, source: true, historyMs: 900, diffusion: 0.04, labels: id03(0.66, 0.22) },
      residue: { on: true, source: true, historyMs: 900, diffusion: 0, resetOnEnter: true },
    } },

  // SHOT 3 — traffic crosses the foreground. The representation starts failing.
  { id: "occlusion", untilVideo: SHOT.s3,
    slots: {
      body: { on: true, source: true, historyMs: 900, diffusion: 0.14, ramp: "media-short", localContrast: 0.3 },
      residue: { on: true, source: false, historyMs: 11000, diffusion: 0.025, floor: 0.06 },
    } },

  // SHOT 4 — pedestrians pass in front. Structure only.
  { id: "crossing", untilVideo: SHOT.s4,
    slots: {
      body: { on: true, source: true, historyMs: 1000, diffusion: 0.22, ramp: "trace-edge", localContrast: 0.2 },
      residue: { on: true, source: false, historyMs: 11000, diffusion: 0.03, floor: 0.06 },
    } },

  // SHOT 5 — clean again. Held, sharp, walking.
  { id: "walking", untilVideo: SHOT.s5,
    slots: { body: { on: true, source: true, historyMs: 800, diffusion: 0.03, ramp: "media" } } },

  // SHOT 6 — the camera sees a crowd with nobody in it. The machine still has
  // them, lower left. The strongest idea in the piece; it is given a whole shot.
  { id: "empty", untilVideo: SHOT.s6,
    slots: {
      wide: { on: true, source: true, historyMs: 200, diffusion: 0, resetOnEnter: true },
      residue: { on: true, source: false, historyMs: 12000, diffusion: 0.03, floor: 0.07 },
    } },

  // SHOT 7 — reacquisition and intrusion in one cut: a face, close.
  //
  // `echo` samples the same head at a fraction of the size WITHOUT being shown,
  // so that by the next scene it is already holding a small memory of this
  // moment. Nothing is duplicated on screen; one camera, two records of it.
  { id: "face", untilVideo: SHOT.faceDecay,
    slots: {
      face: { on: true, source: true, historyMs: 240, diffusion: 0, resetOnEnter: true },
      echo: { on: false, source: true, historyMs: 400, diffusion: 0, resetOnEnter: true },
    } },

  // Still shot 7, and still this close — but observation has stopped.
  //
  // Detail goes before mass: the eyes and the mouth stop being separable from
  // the skin around them while the head is still unmistakably a head. The
  // machine keeps the person for longer than it keeps who they were, and this
  // is the beat where you watch that happen at arm's length.
  { id: "face-decay", untilVideo: SHOT.s7,
    slots: {
      face: { on: true, source: false, historyMs: 700, diffusion: 0.22, floor: 0.07 },
      echo: { on: false, source: true, historyMs: 400, diffusion: 0 },
    } },

  // SHOT 8 — the city has moved on and nothing here is live.
  //
  // Three records of one person, at three ages, at three sizes, in three
  // unrelated places: the body from two cameras ago, large and running off the
  // right edge; the head from the last camera, small and high on the left,
  // already coming apart; and the oldest trace, tiny and low, nearly gone.
  // Each has its own persistence floor so none of them fades as a rectangle.
  { id: "temporal-city", untilVideo: SHOT.end,
    slots: {
      body: { on: true, source: false, historyMs: 2600, diffusion: 0.12, floor: 0.08 },
      echo: { on: true, source: false, historyMs: 1400, diffusion: 0.18, floor: 0.1, ramp: "media-short" },
      residue: { on: true, source: false, historyMs: 12000, diffusion: 0.035, floor: 0.08 },
    } },

  { id: "residue", ms: 760,
    slots: {
      body: { on: true, source: false, historyMs: 900, diffusion: 0.24, floor: 0.12, ramp: "trace-edge" },
      echo: { on: true, source: false, historyMs: 700, diffusion: 0.26, floor: 0.14, ramp: "trace-edge" },
      residue: { on: true, source: false, historyMs: 1600, diffusion: 0.09, floor: 0.1, ramp: "trace-edge" },
    } },

  // VERSION C, chosen over "word + residue" and "word + half the residue".
  // The word arrives into a screen the traces have already left. Keeping any
  // of them alive underneath turns the moment into a composition with a logo
  // in it; letting them finish first makes the word the only thing that
  // survived, which is what it is supposed to mean.
  { id: "aftertrace", ms: 760,
    slots: {},
    marks: [{ text: "aftertrace", x: 7, y: 62, kind: "human" }] },

  { id: "entry", slots: {},
    marks: [
      { text: "aftertrace", x: 7, y: 62, kind: "human" },
      { text: "see what cameras keep.", x: 7, y: 68, kind: "human" },
    ] },
];

/* ------------------------------------------------------------------ CUT B */
/**
 * NETWORK. Distributed observation: camera identity changes are visible, more
 * blocks coexist, the residue block is present for most of the piece so the
 * viewer reads one subject being handed between cameras.
 */
const CUT_B: Scene[] = [
  { id: "black", ms: 520, slots: {} },

  { id: "camera-01", untilVideo: SHOT.s1,
    slots: { wide: { on: true, source: true, historyMs: 260, diffusion: 0, resetOnEnter: true, labels: id03(0.46, 0.52) } },
    marks: [{ text: "CAM 01", x: 6, y: 5, kind: "machine" }] },

  { id: "contact", untilVideo: SHOT.contact,
    slots: {
      body: { on: true, source: true, historyMs: 320, diffusion: 0, resetOnEnter: true },
      // Acquires here so that from the next cut onward it is genuinely holding
      // the previous camera rather than showing an empty grid.
      residue: { on: true, source: true, historyMs: 900, diffusion: 0, resetOnEnter: true },
    },
    marks: [{ text: "CAM 02", x: 6, y: 5, kind: "machine" }] },

  { id: "held", untilVideo: SHOT.s2,
    slots: {
      body: { on: true, source: true, historyMs: 900, diffusion: 0.04, labels: id03(0.6, 0.18) },
      residue: { on: true, source: false, historyMs: 1800, diffusion: 0.08 },
    } },

  { id: "occlusion", untilVideo: SHOT.s3,
    slots: {
      body: { on: true, source: true, historyMs: 900, diffusion: 0.14, ramp: "media-short", localContrast: 0.3 },
      residue: { on: true, source: false, historyMs: 1800, diffusion: 0.08 },
    },
    marks: [{ text: "CAM 03", x: 6, y: 5, kind: "machine" }] },

  { id: "crossing", untilVideo: SHOT.s4,
    slots: {
      body: { on: true, source: true, historyMs: 1000, diffusion: 0.2, ramp: "trace-edge", localContrast: 0.2 },
      residue: { on: true, source: false, historyMs: 1900, diffusion: 0.07 },
      wide: { on: true, source: false, historyMs: 2200, diffusion: 0.09 },
    },
    marks: [{ text: "CAM 04", x: 6, y: 5, kind: "machine" }] },

  { id: "walking", untilVideo: SHOT.s5,
    slots: {
      body: { on: true, source: true, historyMs: 700, diffusion: 0.03, ramp: "media" },
      wide: { on: true, source: false, historyMs: 2000, diffusion: 0.07 },
    },
    marks: [{ text: "CAM 04", x: 6, y: 5, kind: "machine" }] },

  { id: "empty", untilVideo: SHOT.s6,
    slots: {
      wide: { on: true, source: true, historyMs: 220, diffusion: 0, resetOnEnter: true },
      residue: { on: true, source: false, historyMs: 2400, diffusion: 0.05 },
    },
    marks: [{ text: "CAM 05", x: 6, y: 5, kind: "machine" }] },

  { id: "face", untilVideo: SHOT.s7,
    slots: {
      face: { on: true, source: true, historyMs: 240, diffusion: 0, resetOnEnter: true },
      residue: { on: true, source: false, historyMs: 2400, diffusion: 0.06 },
    },
    marks: [{ text: "CAM 06", x: 6, y: 5, kind: "machine" }] },

  { id: "temporal-city", untilVideo: SHOT.end,
    slots: {
      wide: { on: true, source: true, historyMs: 400, diffusion: 0, resetOnEnter: true },
      face: { on: true, source: false, historyMs: 700, diffusion: 0.2, ramp: "media-short" },
      residue: { on: true, source: false, historyMs: 2600, diffusion: 0.06 },
    } },

  { id: "residue", ms: 820,
    slots: {
      face: { on: true, source: false, historyMs: 900, diffusion: 0.22, ramp: "trace-edge" },
      residue: { on: true, source: false, historyMs: 1600, diffusion: 0.08, ramp: "trace-edge" },
      wide: { on: true, source: false, historyMs: 1200, diffusion: 0.12, ramp: "trace-edge" },
    } },

  { id: "aftertrace", ms: 820,
    slots: { residue: { on: true, source: false, historyMs: 700, diffusion: 0.12, ramp: "trace-edge" } },
    marks: [{ text: "aftertrace", x: 7, y: 62, kind: "human" }] },

  { id: "entry", slots: {},
    marks: [
      { text: "aftertrace", x: 7, y: 62, kind: "human" },
      { text: "see what cameras keep.", x: 7, y: 68, kind: "human" },
    ] },
];

/* ------------------------------------------------------------------ CUT C */
/**
 * LOSS. Degradation is the subject. The occlusion runs longer and further, the
 * empty camera is held, and the only machine word in the piece is LOST — which
 * arrives after the representation has already visibly failed, never before.
 */
const CUT_C: Scene[] = [
  { id: "black", ms: 700, slots: {} },

  { id: "camera-01", untilVideo: SHOT.s1,
    slots: { wide: { on: true, source: true, historyMs: 300, diffusion: 0, resetOnEnter: true } },
    marks: [{ text: "CAM 03", x: 6, y: 5, kind: "machine" }] },

  { id: "contact", untilVideo: SHOT.contact,
    slots: { body: { on: true, source: true, historyMs: 340, diffusion: 0, resetOnEnter: true } } },

  { id: "held", untilVideo: SHOT.s2,
    slots: {
      body: { on: true, source: true, historyMs: 1000, diffusion: 0.05, labels: id03(0.62, 0.2) },
      residue: { on: true, source: true, historyMs: 900, diffusion: 0, resetOnEnter: true },
    } },

  { id: "degrading", untilVideo: SHOT.s3,
    slots: {
      body: { on: true, source: true, historyMs: 1000, diffusion: 0.2, ramp: "media-short", localContrast: 0.3, gamma: 4.6 },
      residue: { on: true, source: false, historyMs: 1600, diffusion: 0.1 },
    } },

  { id: "structural-2", untilVideo: SHOT.s4,
    slots: {
      body: { on: true, source: true, historyMs: 1100, diffusion: 0.28, ramp: "trace-edge", localContrast: 0.2, gamma: 4.8 },
      residue: { on: true, source: false, historyMs: 2000, diffusion: 0.09 },
    } },

  { id: "structural", untilVideo: SHOT.s5,
    slots: {
      body: { on: true, source: true, historyMs: 1100, diffusion: 0.3, ramp: "trace-edge", localContrast: 0.15, gamma: 5.0 },
      residue: { on: true, source: false, historyMs: 2000, diffusion: 0.1 },
    },
    marks: [] },

  { id: "empty", untilVideo: SHOT.s6,
    slots: {
      wide: { on: true, source: true, historyMs: 200, diffusion: 0, resetOnEnter: true,
              labels: [{ text: "03 / LOST", x: 0.5, y: 0.86, align: "center", weight: 0.5 }] },
      residue: { on: true, source: false, historyMs: 2600, diffusion: 0.05 },
    } },

  { id: "face", untilVideo: SHOT.s7,
    slots: { face: { on: true, source: true, historyMs: 260, diffusion: 0, resetOnEnter: true } } },

  { id: "anonymous", untilVideo: SHOT.end,
    slots: {
      face: { on: true, source: false, historyMs: 800, diffusion: 0.26, ramp: "media-short" },
      residue: { on: true, source: false, historyMs: 2600, diffusion: 0.06 },
    } },

  { id: "residue", ms: 1100,
    slots: {
      face: { on: true, source: false, historyMs: 900, diffusion: 0.28, ramp: "trace-edge" },
      residue: { on: true, source: false, historyMs: 1700, diffusion: 0.08, ramp: "trace-edge" },
    } },

  { id: "aftertrace", ms: 900,
    slots: { residue: { on: true, source: false, historyMs: 700, diffusion: 0.14, ramp: "trace-edge" } },
    marks: [{ text: "aftertrace", x: 7, y: 62, kind: "human" }] },

  { id: "entry", slots: {},
    marks: [
      { text: "aftertrace", x: 7, y: 62, kind: "human" },
      { text: "see what cameras keep.", x: 7, y: 68, kind: "human" },
    ] },
];

export const CUTS: Record<CutId, Scene[]> = { A: CUT_A, B: CUT_B, C: CUT_C };
export const CUT_NAMES: Record<CutId, string> = {
  A: "SILENCE", B: "NETWORK", C: "LOSS",
};

/** Every slot defaults to absent; scenes only declare what they use. */
export function slotState(scene: Scene, id: SlotId): SlotState {
  return scene.slots[id] ?? off;
}
