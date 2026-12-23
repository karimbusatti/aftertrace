"use client";

import { useEffect, useRef, useState } from "react";
import type { Take } from "@/lib/trace/recorder";
import css from "./trace.module.css";

/** What was recorded. It exists only in this tab until it is saved. */
export function Result({ take, name, touch, again, close }: { take: Take; name: string; touch: boolean; again: () => void; close: () => void }): JSX.Element {
  const first = useRef<HTMLButtonElement>(null), [told, setTold] = useState("");
  useEffect(() => { first.current?.focus({ preventScroll: true }); }, []);
  const file = () => new File([take.blob], `aftertrace-${name}.${take.ext}`, { type: take.blob.type });
  const save = async () => {
    const f = file();
    // On a phone the share sheet is the only way into the photo library.
    if (touch && navigator.canShare?.({ files: [f] })) {
      try { await navigator.share({ files: [f] }); return; } catch (e) { if ((e as Error).name === "AbortError") return; }
    }
    const a = document.createElement("a"); a.href = take.url; a.download = f.name; document.body.appendChild(a); a.click(); a.remove();
    setTold(`saved as ${f.name}`);
  };
  return (
    <div className={css.result} role="dialog" aria-modal="true" aria-label="your recording">
      <video src={take.url} autoPlay loop muted playsInline />
      <div className={css.say}>
        <p>{name}, {Math.max(1, Math.round(take.seconds))} seconds. it is only in this tab until you save it.</p>
        <div className={css.acts}>
          <button ref={first} className={css.main} onClick={() => void save()}>{touch ? "save or share" : "save the video"}</button>
          <button className={css.quiet} onClick={again}>again</button>
          <button className={css.quiet} onClick={close}>throw it away</button>
        </div>
        <p role="status">{told}</p>
      </div>
    </div>
  );
}
