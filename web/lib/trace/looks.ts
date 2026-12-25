/** The eight, in order. The number is the shader's: see `see()` in stage.ts. */
export const LOOKS: { name: string; line: string }[] = [
  { name: "trace", line: "what stays when you move." },
  { name: "blob", line: "a body as a map." },
  { name: "flow", line: "only which way you go." },
  { name: "strata", line: "every row, another moment." },
  { name: "feature", line: "what it can hold on to." },
  { name: "identity", line: "a number where a person was." },
  { name: "echo", line: "seven moments at once." },
  { name: "solid", line: "two seconds, one object." },
];

/**
 * What a camera has to get right to follow somebody, one after another, and
 * what makes each of them fail. Every number here was either measured on the
 * people on this page or comes from the source beside it.
 */
export interface Chapter { id: string; name: string; line: string; act: string; lost: string; how: string; undo: string }
export const CHAPTERS: Chapter[] = [
  { id: "found", name: "it finds you", line: "anything shaped like a person gets a box.", act: "stand in a crowd", lost: "it finds a crowd", how: "bodies that overlap run together. it can no longer tell where you stop.", undo: "stand alone" },
  { id: "held", name: "it holds on", line: "it grips whatever stands out: a check, a logo, a bag. every number is seconds held.", act: "wear something plain", lost: "it slips", how: "plain, dark clothes leave it little more than your head and your outline.", undo: "wear the check" },
  { id: "numbered", name: "it numbers you", line: "from one camera to the next, it mostly knows you by your clothes.", act: "change your coat", lost: "you are somebody new", how: "one system matched 99.8% of people in the same clothes, and 41.8% once they had changed.", undo: "change back" },
  { id: "face", name: "it wants a face", line: "we hung a camera above this scan. it found the face from 35 of 72 sides.", act: "look down", lost: "it mostly misses", how: "chin down, 2 of 72. a camera at eye level still finds you.", undo: "look up" },
  { id: "walk", name: "it knows your walk", line: "the outline of a step can be enough. no face, from behind, from far away.", act: "wear a long coat", lost: "it loses your legs", how: "in the usual test a coat took one system from 95% right to 70%. a walk is the hardest thing to hide.", undo: "take it off" },
  { id: "kept", name: "it remembers", line: "you leave. what it saw of you can stay.", act: "ask for it back", lost: "it owes you an answer", how: "a letter is on your clipboard. in europe whoever runs the camera has a month to answer, and owes you a copy.", undo: "let it keep you" },
];
/** Which of the 37 sides from the front to the back a face was found from, and where in our picture of that side: head level, and chin down. Measured on pictures in colour of the same scan, from the same camera 40 degrees above it, with MediaPipe's full-range face finder at its usual setting. Each was shown to it nine times, cropped a little differently, and counts if it said yes to most. */
export const FACES = {
  level: new Map<number, number[]>([[0, [0.42, 0.318, 0.172, 0.172]], [1, [0.412, 0.317, 0.173, 0.173]], [2, [0.403, 0.317, 0.174, 0.174]], [3, [0.397, 0.32, 0.165, 0.165]], [4, [0.389, 0.321, 0.165, 0.165]], [5, [0.386, 0.32, 0.163, 0.163]], [6, [0.38, 0.314, 0.165, 0.165]], [7, [0.378, 0.318, 0.153, 0.153]], [8, [0.372, 0.317, 0.148, 0.148]], [9, [0.369, 0.318, 0.153, 0.153]], [10, [0.368, 0.319, 0.146, 0.146]], [11, [0.369, 0.318, 0.14, 0.14]], [12, [0.368, 0.317, 0.128, 0.128]], [13, [0.368, 0.324, 0.126, 0.126]], [14, [0.371, 0.328, 0.13, 0.13]], [15, [0.378, 0.328, 0.135, 0.135]], [16, [0.375, 0.317, 0.142, 0.142]], [17, [0.37, 0.309, 0.148, 0.148]]]),
  down: new Map<number, number[]>([[10, [0.312, 0.345, 0.162, 0.162]]]),
};
/** What helped, what it did, and where that comes from. Without a link it was measured on this page: points held for a second or longer, over one whole turn, on a wide screen; and the sides in FACES. */
export const HELPS: { what: string; did: string; name: string; url?: string }[] = [
  { what: "a crowd", did: "it cannot tell where you stop", name: "CrowdHuman, 2018", url: "https://arxiv.org/abs/1805.00123" },
  { what: "plain, dark clothes", did: "31 points held instead of 60", name: "measured here" },
  { what: "another coat", did: "41.8% matched instead of 99.8%", name: "PCB on the PRCC test, table 1", url: "https://arxiv.org/abs/2308.14113" },
  { what: "chin down, camera above", did: "a face from 2 sides of 72 instead of 35", name: "measured here" },
  { what: "a long coat", did: "70% right instead of 95%", name: "GaitSet, 2019", url: "https://arxiv.org/abs/1811.06186" },
  { what: "a letter", did: "a copy, within a month", name: "GDPR, articles 12 and 15", url: "https://gdpr-info.eu/art-15-gdpr/" },
];
export const LETTER = `Subject: request for camera footage of me (GDPR, article 15)

Hello,

On [date], between [time] and [time], I was at [place]. Your camera may have recorded me. I was wearing [clothes].

Under article 15 of the GDPR, please send me a copy of the footage that shows me, and tell me why you record, how long you keep it, and who else has received it.

Please do not delete it while you handle this request. Article 12 gives you one month to answer.

[name]
[how to reach me]
`;
