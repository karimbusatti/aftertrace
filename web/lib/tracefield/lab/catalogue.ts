import type { Compositor } from "../compositor";
import {
  MEDIA_RAMP, TRACE_RAMP, TRACE_RAMP_EDGE, MEDIA_RAMP_SHORT, type Ramp,
} from "../ramp";
import { MASS_RAMP, MASS_RAMP_HARD } from "./ramps";
import { PortraitSource } from "../sources/portrait";
import { MediaSource } from "../sources/media";
import { FrameReader } from "./reader";
import { DifferenceSource } from "./difference";
import { FlowSource } from "./flow";
import { BlobSource, BlobTracker } from "./blob";
import { FeatureFieldSource } from "./featurefield";
import { IdentitySource } from "./identity";
import { EchoSource } from "./echo";
import { PrintSource } from "./print";

/**
 * The shortlist, as code.
 *
 * One entry per STUDY, not per family — the point of the lab is to compare
 * three structurally different answers to the same question side by side over
 * time, and a family with one implementation has not been investigated.
 *
 * `concept` is the one-line statement the brief demands. An effect that cannot
 * finish the sentence "the machine keeps ___" does not belong in this file.
 */

export type LabSourceId = "cctv" | "portrait" | "subject";

export interface LabSource {
  id: LabSourceId;
  label: string;
  /** Path to the clip. */
  video: string;
  /** True when the clip is a single subject on a plain ground. */
  isolate: boolean;
  /**
   * Framing, shared by every study and by the hold-to-source overlay.
   *
   * A portrait must be `contain`. The stage is 390x844 and the clip is nearly
   * square, so the aspect mismatch is 2.3x and there is no middle ground:
   * `cover` crops to a strip 43% of the frame wide, straight through the
   * middle of a face. Every treatment then analyses a slab of cheek and
   * forehead with no background in shot at all — which breaks the background
   * model outright and makes correct effects look like noise.
   *
   * So the portrait sits as a centred band on black. That is not a compromise
   * being tolerated; a band of characters in a large empty field is the house
   * composition, and the alternative is a treatment judged on footage it can
   * never see the edges of.
   */
  fit: "cover" | "contain";
  zoom: number;
  fy: number;
  note: string;
}

export const LAB_SOURCES: LabSource[] = [
  { id: "cctv", label: "Street", video: "/lab/cctv.mp4", isolate: false,
    fit: "cover", zoom: 1, fy: 0.5,
    note: "Busy crossing, handheld, one near subject and about twenty passers-by." },
  { id: "portrait", label: "Portrait", video: "/lab/portrait.mp4", isolate: true,
    fit: "contain", zoom: 1.35, fy: 0.5,
    note: "Close-up, plain ground, slow turn." },
  { id: "subject", label: "Figure", video: "/lab/subject.mp4", isolate: true,
    fit: "contain", zoom: 1, fy: 0.5,
    note: "Synthetic walker. Occlusion, exit and re-entry are scripted here." },
];

/**
 * Where a study landed after the bench.
 *
 * S and A are the recommendation. B is kept, running and reachable — the brief
 * was explicit that nothing is deleted, and several B studies are the better
 * answer on footage this bench did not have (a locked-off camera above all).
 * ARCHIVE means the study is retained as code and is not recommended.
 */
export type Tier = "S" | "A" | "B" | "ARCHIVE";

export interface Study {
  key: string;
  tier: Tier;
  /** Family name, shown in the rail. */
  family: string;
  /** Study name within the family. */
  study: string;
  /** The one-line conceptual statement. */
  concept: string;
  /** What is structurally different about this study, for the bench. */
  structure: string;
  ramp: Ramp;
  gamma?: number;
  historyMs?: number;
  historyDiffusion?: number;
  historyFloor?: number;
  maxFps?: number;
  setup(c: Compositor, video: () => HTMLVideoElement | null, src: LabSource): void;
}

/** Shared reader + tracker per field, so the studies that need both agree. */
function rig(c: Compositor, video: () => HTMLVideoElement | null, src: LabSource) {
  const reader = new FrameReader("read", video, {
    fit: src.fit, zoom: src.zoom, fy: src.fy,
  });
  c.add(reader);
  return reader;
}

export const STUDIES: Study[] = [
  // ---------------------------------------------------------------- TRACE --
  {
    key: "trace",
    tier: "S",
    family: "TRACE",
    study: "persistence",
    concept: "The machine keeps what persists.",
    structure: "The approved treatment, unchanged. Appearance and evidence are separate channels; memory decays structurally rather than by dimming. This is the benchmark, not a candidate.",
    ramp: MEDIA_RAMP,
    historyMs: 900,
    historyDiffusion: 0.13,
    historyFloor: 0.1,
    setup(c, video, src) {
      // Two treatments, both approved, chosen the way the shipped compositions
      // choose them: a plain-ground subject gets the isolating portrait path,
      // a street gets the evidence path with a real floor. Running the
      // portrait path over a street would auto-level the whole crossing and
      // fill every cell, which is a misuse of the treatment, not a version of it.
      if (src.isolate) {
        c.add(new PortraitSource("trace", video, {
          polarity: "positive",
          gamma: 0.9,
          localContrast: 0.35,
          edgeBoost: 0,
          isolate: true,
          autoLevels: true,
          fillHoles: true,
          subjectFloor: 0.14,
          fit: src.fit, zoom: src.zoom, fy: src.fy,
        }));
      } else {
        c.add(new MediaSource("trace", video, {
          edgeBoost: 0.24,
          gamma: 1.45,
          floor: 0.15,
          fit: src.fit, zoom: src.zoom, fy: src.fy,
        }));
      }
    },
  },

  // ----------------------------------------------------------------- BLOB --
  {
    key: "blob-mass",
    tier: "S",
    family: "BLOB",
    study: "mass",
    concept: "The machine keeps a body as one thing.",
    structure: "A single continuous region per track. Density is foreground strength times how long the track has been held, so a body arrives faint and firms up as the machine commits to it.",
    ramp: MASS_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new BlobSource("blob", rd, { variant: "mass" }));
    },
  },
  {
    key: "blob-residue",
    tier: "B",
    family: "BLOB",
    study: "residue",
    concept: "The machine keeps the shape of where a body was.",
    structure: "The same mass, but it deposits into a slow-decaying residue field. Most of the image is what has already left. Re-entry writes over the record rather than replacing it.",
    ramp: MASS_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new BlobSource("blob", rd, { variant: "residue", residueDecay: 0.978 }));
    },
  },
  {
    key: "blob-fracture",
    tier: "B",
    family: "BLOB",
    study: "fracture",
    concept: "The machine keeps a body only as well as it can hold it.",
    structure: "Coherence is the variable. Cells are kept in proportion to earned confidence, so a new track arrives as fragments, consolidates as it survives, and disintegrates the frame it is occluded or split.",
    ramp: MASS_RAMP_HARD,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new BlobSource("blob", rd, { variant: "fracture" }));
    },
  },

  // ----------------------------------------------------------------- FLOW --
  {
    key: "flow-field",
    tier: "S",
    family: "FLOW",
    study: "field",
    concept: "The machine keeps only direction.",
    structure: "Instantaneous Lucas-Kanade vectors, no memory. Glyph is direction, weight is speed, and where the structure tensor is singular no direction is claimed at all.",
    ramp: TRACE_RAMP_EDGE,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new FlowSource("flow", rd, { variant: "field" }));
    },
  },
  {
    key: "flow-wake",
    tier: "B",
    family: "FLOW",
    study: "wake",
    concept: "The machine keeps where movement has been.",
    structure: "Vectors deposit ink backwards along themselves into a decaying accumulation. Live flow keeps its direction glyph; remembered flow keeps only weight — direction is the first thing forgotten.",
    ramp: TRACE_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new FlowSource("flow", rd, { variant: "wake", decay: 0.9, reach: 3.5 }));
    },
  },
  {
    key: "flow-drag",
    tier: "B",
    family: "FLOW",
    study: "drag",
    concept: "The machine keeps the image only where it moves.",
    structure: "Flow warps where the image is sampled rather than what is drawn on it. Static tone is gated to almost nothing and moving tone is dragged along its own path, so the body is legible purely as distortion.",
    ramp: MEDIA_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new FlowSource("flow", rd, { variant: "drag", staticKeep: 0.015, maxDrag: 6 }));
    },
  },

  // ----------------------------------------------------------- DIFFERENCE --
  {
    key: "diff-decay",
    tier: "B",
    family: "DIFFERENCE",
    study: "decay",
    concept: "The machine keeps only what changed.",
    structure: "One continuous energy field on the raw inter-frame difference. Change raises it, an authored curve lowers it. Architecture is never written, not dimmed.",
    ramp: TRACE_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new DifferenceSource("diff", rd, { variant: "decay", decay: 0.9 }));
    },
  },
  {
    key: "diff-strata",
    tier: "A",
    family: "DIFFERENCE",
    study: "strata",
    concept: "The machine keeps change, filed by how old it is.",
    structure: "Age is quantised into bands and each band writes a different glyph class, descending the evidence vocabulary from held to contact. The picture is a section through time, not a blur.",
    ramp: TRACE_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new DifferenceSource("diff", rd, { variant: "strata", keep: 0.16 }));
    },
  },
  {
    key: "diff-front",
    tier: "B",
    family: "DIFFERENCE",
    study: "front",
    concept: "The machine keeps only where change is arriving.",
    structure: "The derivative of change. A body moving steadily writes its leading boundary and stops writing its interior, so the figure becomes the edge it is pushing through the frame.",
    ramp: TRACE_RAMP_EDGE,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new DifferenceSource("diff", rd, { variant: "front", gain: 1.6, decay: 0.86 }));
    },
  },

  // -------------------------------------------------------------- FEATURE --
  {
    key: "feat-anchors",
    tier: "A",
    family: "FEATURE",
    study: "anchors",
    concept: "The machine keeps what it could hold on to.",
    structure: "Shi-Tomasi corners followed with Lucas-Kanade. Glyph and weight are set by measured survival, so a two-frame contact and a two-second anchor are different marks, not different opacities.",
    ramp: TRACE_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new FeatureFieldSource("feat", rd, { variant: "anchors", capacity: 300, minDistance: 2 }));
    },
  },
  {
    key: "feat-loss",
    tier: "B",
    family: "FEATURE",
    study: "loss",
    concept: "The machine keeps where it lost its grip.",
    structure: "Every dying track leaves a mark at the place it failed, weighted by how long it had survived. The image records failure as well as success, which no tracking visualisation normally shows.",
    ramp: TRACE_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new FeatureFieldSource("feat", rd, { variant: "loss", capacity: 300, minDistance: 2, residueDecay: 0.965 }));
    },
  },
  {
    key: "feat-span",
    tier: "B",
    family: "FEATURE",
    study: "span",
    concept: "The machine keeps the path, not the point.",
    structure: "Each track draws its own history, and the length it may draw is set by its measured age. Motion stretches evidence into line; composition comes from trajectories rather than from dots.",
    ramp: TRACE_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new FeatureFieldSource("feat", rd, { variant: "span", capacity: 190, minDistance: 3 }));
    },
  },

  // ------------------------------------------------------------- IDENTITY --
  {
    key: "id-numeral",
    tier: "S",
    family: "IDENTITY",
    study: "numeral",
    concept: "The machine keeps a number where a person was.",
    structure: "The body is woven from its own track id, repeating across each row of the mass. The identifier is not a label beside the person; it is what the person has been replaced by.",
    ramp: MASS_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      const tracker = new BlobTracker(rd);
      c.add(new BlobSource("blobsilent", rd, { variant: "mass", floor: 2 }, tracker));
      c.add(new IdentitySource("id", rd, tracker, { variant: "numeral" }));
    },
  },
  {
    key: "id-outlive",
    tier: "B",
    family: "IDENTITY",
    study: "outlive",
    concept: "The machine keeps the number after the body has gone.",
    structure: "Written identifiers persist in place with their own decay. Identifiers accumulate in the room; the people do not.",
    ramp: MASS_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      const tracker = new BlobTracker(rd);
      c.add(new BlobSource("blobsilent", rd, { variant: "mass", floor: 2 }, tracker));
      c.add(new IdentitySource("id", rd, tracker, { variant: "outlive" }));
    },
  },
  {
    key: "id-renumber",
    tier: "B",
    family: "IDENTITY",
    study: "renumber",
    concept: "The machine keeps changing its mind about who you are.",
    structure: "Every id a cell has carried is remembered. Where tracking is stable a cell shows one number; where it is not, the cell resolves to a question mark — the disagreement itself is what is kept.",
    ramp: MASS_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      const tracker = new BlobTracker(rd);
      c.add(new BlobSource("blobsilent", rd, { variant: "mass", floor: 2 }, tracker));
      c.add(new IdentitySource("id", rd, tracker, { variant: "renumber" }));
    },
  },

  // ----------------------------------------------------------------- ECHO --
  {
    key: "echo-slices",
    tier: "B",
    family: "ECHO",
    study: "slices",
    concept: "The machine keeps several moments at once.",
    structure: "Four genuinely different frames — now, a third of a second, a second and a half, four and a half seconds — composited together. Not opacity ghosts: each slice is a real pose in a different position.",
    ramp: MEDIA_RAMP_SHORT,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new EchoSource("echo", rd, { variant: "slices" }));
    },
  },
  {
    key: "echo-degrade",
    tier: "A",
    family: "ECHO",
    study: "degrade",
    concept: "The machine keeps less of a moment the older it is.",
    structure: "Age costs a category of information rather than an amount. The newest slice keeps photographic tone, the middle keeps only structure, the oldest keeps only mass.",
    ramp: MEDIA_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new EchoSource("echo", rd, { variant: "degrade" }));
    },
  },
  {
    key: "echo-comb",
    tier: "B",
    family: "ECHO",
    study: "comb",
    concept: "The machine keeps a different moment in every band of the frame.",
    structure: "The slices are interleaved spatially instead of stacked. One body is cut through time from top to bottom, so walking shears the figure apart along real temporal seams.",
    ramp: MEDIA_RAMP_SHORT,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new EchoSource("echo", rd, { variant: "comb", bands: 9 }));
    },
  },

  // ---------------------------------------------------------------- PRINT --
  {
    key: "print-screen",
    tier: "ARCHIVE",
    family: "PRINT",
    study: "screen",
    concept: "The machine keeps detail only where it is attending.",
    structure: "Screen frequency is driven by measured attention: one glyph per cell where motion is held, one per four cells at the margin, one per sixteen where nothing is happening.",
    ramp: MEDIA_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new PrintSource("print", rd, { variant: "screen" }));
    },
  },
  {
    key: "print-plate",
    tier: "ARCHIVE",
    family: "PRINT",
    study: "plate",
    concept: "The machine keeps detail where it has been attending for a while.",
    structure: "Resolution is earned over time and lost slowly, so reproduction quality becomes a record of attention rather than a reflex to it.",
    ramp: MEDIA_RAMP,
    setup(c, video, src) {
      const rd = rig(c, video, src);
      c.add(new PrintSource("print", rd, { variant: "plate" }));
    },
  },
];

export function studyAt(i: number): Study {
  const n = STUDIES.length;
  return STUDIES[((i % n) + n) % n];
}
