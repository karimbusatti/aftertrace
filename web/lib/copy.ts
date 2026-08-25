/*
  Product language.

  Two rules govern this file:

  1. Anything presented as a finding must be something Aftertrace actually
     measured. Aftertrace tracks generic corner features with optical flow and,
     for some effects, detects that a face is present. It does not recognise
     faces, identify people, match identities, or analyse gait.

  2. Broader surveillance context is legitimate and interesting, but it must be
     clearly separated from our own output so the two are never confused.
*/

// ---------------------------------------------------------------------------
// WHAT THIS RUN ACTUALLY MEASURED
// ---------------------------------------------------------------------------

export const methodology = {
  title: "Method",
  summary:
    "Aftertrace detects high-contrast corner features and follows them between frames with Lucas–Kanade optical flow, validated in both directions. Persistence is how long those features survive.",
  measures: [
    "How long individual image features can be followed before they are lost.",
    "How many features the clip supports at once.",
    "Whether a face is present in frame, when an effect requests face detection.",
  ],
  doesNotMeasure: [
    "Who anyone is. No identity matching, no face recognition, no database.",
    "Gait, body shape, age, gender or emotion.",
    "Whether a real surveillance system could identify you.",
  ],
  caveat:
    "Persistence is an experimental in-house measure, not a standard. It is sensitive to resolution and compression by roughly ±5 points, so treat it as a coarse band rather than an exact figure.",
};

/**
 * Bands for the persistence score.
 *
 * Descriptive, never causal. Earlier wording attributed results to "occlusion
 * or changing light" — neither of which this pipeline measures, and the panel
 * says so a few lines further down. Describing what happened is honest;
 * explaining why it happened would be invention.
 */
export function getPersistenceBand(score: number): {
  label: string;
  reading: string;
} {
  if (score >= 66) {
    return {
      label: "High persistence",
      reading:
        "Features in this clip stayed followable for long stretches. Once the tracker found something, it tended to keep it.",
    };
  }
  if (score >= 33) {
    return {
      label: "Moderate persistence",
      reading:
        "Features held for a while, then broke. The tracker kept re-acquiring rather than holding one thing throughout.",
    };
  }
  return {
    label: "Low persistence",
    reading:
      "Features were lost almost as fast as they were found. Very little survived from one moment to the next.",
  };
}

/** Factual descriptions of each displayed statistic. Shown on demand. */
export const statDefinitions: Record<string, string> = {
  persistence:
    "Experimental 0–100 measure combining median feature lifetime, mean feature lifetime and feature density. Computed from the source clip with fixed settings, independent of the effect you chose.",
  features:
    "Total number of distinct corner features the tracker followed across the clip. Not people, not objects — corners.",
  longest:
    "The longest a single feature survived before the tracker lost it.",
  median:
    "The median feature lifetime. Half of all features lasted longer than this, half shorter.",
  faces:
    "The highest number of faces visible in any single frame. This is a peak simultaneous count, not a count of unique people, and no identity is computed.",
  frames: "Frames read and rendered.",
};

// ---------------------------------------------------------------------------
// BROADER CONTEXT — explicitly not our findings
// ---------------------------------------------------------------------------

export interface ContextNote {
  text: string;
  source: string;
}

/**
 * Shown while a clip renders, and framed in the UI as external context.
 * Each carries a source so it can be checked. These describe what the field
 * can do — not what this tool did.
 */
export const contextNotes: ContextNote[] = [
  {
    text: "Face recognition error rates vary sharply across demographic groups, with the highest false-match rates measured for West and East African and East Asian faces.",
    source: "NIST FRVT Part 3: Demographic Effects, 2019",
  },
  {
    text: "Optical flow, the technique running in this tool, is one of the oldest building blocks of motion analysis — published in 1981 and still in use.",
    source: "Lucas & Kanade, IJCAI 1981",
  },
  {
    text: "The EU AI Act designates untargeted scraping of facial images to build recognition databases as a prohibited practice.",
    source: "Regulation (EU) 2024/1689, Article 5",
  },
  {
    text: "A face template derived from an image is biometric data under GDPR, and carries special-category protection.",
    source: "GDPR Article 9",
  },
  {
    text: "Gait can function as a biometric identifier at distances where a face is unreadable, though accuracy drops sharply with clothing and surface changes.",
    source: "Reviewed in Nixon & Carter, Proc. IEEE 2006",
  },
  {
    text: "Automatic number plate readers log time and location for every passing vehicle, not only those under suspicion.",
    source: "US GAO-t-GGD-98-27 and successor audits",
  },
  {
    text: "Deleting a photo from a service does not reliably remove copies already taken by caches, backups or third-party scrapers.",
    source: "Widely documented; see FTC guidance on data deletion",
  },
  {
    text: "Live facial recognition deployments have been challenged in court in several jurisdictions on privacy and equality grounds.",
    source: "R (Bridges) v South Wales Police, EWCA Civ 1058, 2020",
  },
];

// ---------------------------------------------------------------------------
// REDUCING WHAT CAMERAS CAN TAKE
// ---------------------------------------------------------------------------

export interface TipItem {
  text: string;
  impact: "high" | "medium" | "low";
}

export interface TipSection {
  id: string;
  title: string;
  intro: string;
  tips: TipItem[];
}

export const tipsSections: TipSection[] = [
  {
    id: "devices",
    title: "Devices",
    intro: "The camera you carry records more than any camera you pass.",
    tips: [
      { text: "Audit camera, microphone and location permissions. Revoke anything that does not strictly need them.", impact: "high" },
      { text: "Set location to “while using”, never “always”.", impact: "high" },
      { text: "Turn off photo cloud sync, or move to end-to-end encrypted storage.", impact: "medium" },
      { text: "Strip EXIF before sharing. Photos carry GPS coordinates, device identifiers and timestamps.", impact: "medium" },
      { text: "Cover the front camera when idle.", impact: "low" },
    ],
  },
  {
    id: "public",
    title: "Public space",
    intro: "Automated systems reward predictability. Interrupt it.",
    tips: [
      { text: "Brimmed hats and bulky frames break the facial geometry many detectors rely on.", impact: "high" },
      { text: "Vary routes and timing. Pattern-of-life analysis links you across cameras through routine.", impact: "high" },
      { text: "A clean frontal frame is the easiest input to work with. Avoid giving one.", impact: "medium" },
      { text: "Pay cash where it matters. Payment records tie a face to a name.", impact: "low" },
    ],
  },
  {
    id: "digital",
    title: "Digital trail",
    intro: "Public images of your face are training data for somebody.",
    tips: [
      { text: "Lock down or remove public face photos. Reverse image search links profiles quickly.", impact: "high" },
      { text: "Use a different photo, handle and email per service. Linkability is what makes you findable.", impact: "high" },
      { text: "Remove geotags and check-ins. They reconstruct movement after the fact.", impact: "medium" },
      { text: "Submit removal requests to data brokers and face-search services. Many honour them.", impact: "medium" },
    ],
  },
  {
    id: "model",
    title: "Threat model",
    intro: "You cannot opt out of everything. Spend effort where it counts.",
    tips: [
      { text: "Most surveillance is automated logging, not a person watching. The permanent record is the risk.", impact: "high" },
      { text: "A face template cannot be reissued like a password.", impact: "high" },
      { text: "Voice is biometric too. Assume always-on microphones can fingerprint how you speak.", impact: "medium" },
      { text: "The goal is not invisibility. It is raising the cost of tracking.", impact: "low" },
    ],
  },
];

export const miscCopy = {
  tipsSheetTitle: "Reducing what cameras take",
};
