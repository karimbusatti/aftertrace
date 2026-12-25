"use client";

/**
 * How easy whoever is in the picture is to follow, and what to try next.
 *
 * A rough guess out of three things that are really measured here: whether
 * there is the outline of somebody, whether there is a face, and how many
 * points on them have been held for a second or longer.
 */
import { useEffect, useState, type MutableRefObject } from "react";
import css from "./trace.module.css";

export interface Read { score: number; outline: boolean; face: boolean | null; held: number; gone: number; best: number }
/** Out of a hundred: an outline is a quarter of it, a face a third, and what it can hold on to is the rest. */
export const rate = (outline: boolean, face: boolean | null, held: number): number => (outline ? ((25 + (face ? 35 : 0) + 40 * Math.min(1, held / 45)) * 100) / (face === null ? 65 : 100) : 0);
/** Nothing left but an outline. */
export const LOOSE = 8;

export function Reading({ tell, clip }: { tell: MutableRefObject<(r: Read) => void>; clip: boolean }) {
  const [r, set] = useState<Read | null>(null);
  useEffect(() => {
    let was = ""; tell.current = (n) => { const now = JSON.stringify(n); if (now !== was) { was = now; set(n); } };
    return () => { tell.current = () => {}; };
  }, [tell]);
  if (!r) return null;
  const lost = r.outline && r.gone >= 1;
  const say = !r.outline ? (clip ? "nobody there." : "nobody there. leaving always works.")
    : lost ? `it lost ${clip ? "them" : "you"}. ${r.gone} s so far${r.best > r.gone ? `, ${r.best} s is the best yet` : ""}.`
    : r.score >= 70 ? (clip ? "basically a walking qr code." : "you're basically a walking qr code.")
    : r.score >= 40 ? (clip ? "gently glowing on radar." : "you're gently glowing on radar.")
    : clip ? "this clip is pretty kind to whoever is in it." : "this camera is being pretty kind to you.";
  const next = clip || !r.outline ? "" : r.face ? "it has your face. look down, turn away, or cover it."
    : r.held >= LOOSE ? "it has hold of your clothes. keep moving, or wear something plainer."
    : "it only has your outline. that is as little as it gets.";
  return (
    <>
      <p className={css.nth}>how easy {clip ? "they are" : "you are"} to follow, a rough guess</p>
      <h2>{r.score}<small> of 100</small></h2>
      <p className={css.lead}>{say}</p>
      <dl className={css.has}>
        <div><dt>outline</dt><dd>{r.outline ? "found" : "nothing"}</dd></div>
        {r.face !== null && <div><dt>face</dt><dd>{r.outline && r.face ? "found" : "nothing"}</dd></div>}
        <div><dt>points held</dt><dd>{r.outline ? r.held : 0}</dd></div>
      </dl>
      <p role="status">{next}</p>
    </>
  );
}
