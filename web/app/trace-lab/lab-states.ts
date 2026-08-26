/** Shared between the server-rendered index and the client lab chrome. */
export const LAB_STATES = [
  { id: "01", slug: "empty", name: "Empty" },
  { id: "02", slug: "pointer", name: "Pointer" },
  { id: "03", slug: "human-full", name: "Human · full field" },
  { id: "04", slug: "human-sparse", name: "Human · sparse" },
  { id: "05", slug: "human-turning", name: "Human · turning" },
  { id: "06", slug: "memory", name: "Temporal memory" },
  { id: "07", slug: "lost", name: "Track lost" },
  { id: "08", slug: "reacquired", name: "Track reacquired" },
  { id: "09", slug: "composition", name: "Multi-block temporal" },
  { id: "10", slug: "wordmark", name: "Aftertrace word target" },
  // Photographic human — real footage, appearance and evidence as separate
  // channels. 04 above is retained deliberately: it is the rejected
  // edge-weighted treatment, kept as the degraded/lost end of the range.
  { id: "11", slug: "sweep", name: "Parameter sweep" },
  { id: "12", slug: "human-photographic", name: "Human · photographic" },
  { id: "13", slug: "human-transition", name: "Human · transition" },
  { id: "14", slug: "human-hero", name: "Human · acceptance" },
];
