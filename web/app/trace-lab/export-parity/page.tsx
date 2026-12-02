"use client";

import { useCallback, useState } from "react";
import { effectById } from "@/lib/registry";
import { exportTracefield } from "@/lib/tracefield/export/encode";

/**
 * EXPORT PARITY BENCH.
 *
 * The claim under test is "no second export look", and it has two links.
 *
 *   1. The canvas renderer draws the same field as the DOM renderer. Measured
 *      at /trace-lab/parity: eleven cases, mean absolute difference 0.0000.
 *   2. The file contains what the canvas drew. Measured here: the composited
 *      frame is kept on its way to the encoder, and the same frame is pulled
 *      back out of the finished mp4 and compared to it.
 *
 * Together those two say the encoded video is the live effect. Neither on its
 * own would.
 *
 * Lab route. Nothing in the product imports it.
 */
export default function ExportParity() {
  const [state, setState] = useState("idle");
  const [out, setOut] = useState<{ frames: number[]; pngs: string[]; srcs: string[]; mp4: string } | null>(null);

  const run = useCallback(async () => {
    const q = new URLSearchParams(window.location.search);
    const id = q.get("e") || "trace";
    const clip = q.get("clip") || "/lab/cctv.mp4";
    const at = (q.get("at") || "30,90,180").split(",").map(Number);
    const e = effectById(id);
    if (!e || e.preview.kind !== "tracefield") { setState(`no field for ${id}`); return; }

    const pngs: string[] = [];
    const srcs: string[] = [];
    setState("rendering");
    const res = await exportTracefield({
      layers: e.preview.layers,
      videoUrl: clip,
      cssWidth: Number(q.get("w") || 390),
      cssHeight: Number(q.get("h") || 844),
      scale: Number(q.get("scale") || 2),
      fps: 24,
      seconds: 30,
      alter: Number(q.get("alter") ?? (e.alter?.value ?? 0)),
      warmupFrames: q.get("warmup") ? Number(q.get("warmup")) : undefined,
      background: "#000000",
      bitrate: q.get("bitrate") ? Number(q.get("bitrate")) : undefined,
      onFrame: (n, canvas) => { if (at.includes(n)) pngs.push(canvas.toDataURL("image/png")); },
      // Captured BEFORE the field reads it: if two runs disagree here, the
      // seek is at fault; if only the field disagrees, the engine is.
      onSource: (n, video) => {
        if (!at.includes(n) || q.get("src") !== "1") return;
        const c = document.createElement("canvas");
        c.width = 160; c.height = 160;
        c.getContext("2d")!.drawImage(video, 0, 0, 160, 160);
        srcs.push(c.toDataURL("image/png"));
      },
      onProgress: (f, t) => setState(`frame ${f}/${t}`),
    });

    const buf = await res.blob.arrayBuffer();
    let bin = "";
    const bytes = new Uint8Array(buf);
    for (let i = 0; i < bytes.length; i += 8192) {
      bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
    }
    setOut({ frames: at, pngs, srcs, mp4: btoa(bin) });
    setState(`done ${res.width}x${res.height} ${res.frames}f ${res.ms}ms ${res.verified ? "verified" : "UNVERIFIED"}`);
  }, []);

  return (
    <main style={{ background: "#000", color: "#f0f0ec", minHeight: "100dvh", padding: 24, font: '12px ui-monospace, monospace' }}>
      <button id="run" onClick={run} style={{ font: "inherit", color: "#000", background: "#f0f0ec", border: 0, padding: "8px 14px" }}>
        run
      </button>
      <p id="state">{state}</p>
      <textarea id="payload" readOnly value={out ? JSON.stringify(out) : ""} style={{ width: 1, height: 1, opacity: 0 }} />
    </main>
  );
}
