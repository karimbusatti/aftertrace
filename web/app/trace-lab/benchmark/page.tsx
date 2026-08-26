"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Compositor } from "@/lib/tracefield/compositor";
import { MediaSource, NoiseSource, TRACE_RAMP_EDGE } from "@/lib/tracefield";
import { LabFrame, createLabVideo, destroyLabVideo } from "../lab-ui";

/**
 * Renderer benchmark.
 *
 * Runs SinglePre and Row against identical fields and identical sources, so
 * the only variable is how characters reach the document. Both are driven by
 * the same media so the field churns realistically — a static field would
 * flatter the Row renderer, which skips unchanged rows.
 *
 * Results are reported, not assumed. Exposed on window for Playwright.
 */

interface Result {
  renderer: string;
  density: string;
  cells: number;
  cols: number;
  rows: number;
  fps: number;
  frameMs: number;
  writesPerFrame: number;
  frames: number;
}

const RUN_MS = 4000;

export default function Benchmark() {
  const hostRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [results, setResults] = useState<Result[]>([]);
  const [running, setRunning] = useState(false);
  const [note, setNote] = useState("Idle");
  // Read the viewport after mount. Reading `window` during render made the
  // server emit a placeholder and the client emit real numbers, which React
  // reported as a hydration mismatch and then threw away the whole root.
  const [viewport, setViewport] = useState("");
  useEffect(() => setViewport(`${window.innerWidth}x${window.innerHeight}`), []);

  useEffect(() => {
    videoRef.current = createLabVideo("/lab/subject.mp4");
    return () => { destroyLabVideo(videoRef.current); videoRef.current = null; };
  }, []);

  const runOne = useCallback(
    (kind: "single-pre" | "row", dense: boolean): Promise<Result> =>
      new Promise((resolve) => {
        const host = hostRef.current!;
        host.textContent = "";

        const comp = new Compositor(host, {
          renderer: kind, ramp: TRACE_RAMP_EDGE, historyMs: 900,
          grid: { maxCells: 12000 },
        });
        // Density is the variable that decides the renderer. Sparse leaves
        // most rows unchanged; dense rewrites every row every frame.
        comp.add(new MediaSource("subject", () => videoRef.current, {
          floor: dense ? 0 : 0.28,
          gamma: dense ? 1.0 : 1.6,
          edgeBoost: dense ? 0.25 : 0.5,
          gain: 1.2, fit: "contain",
        }));
        comp.add(new NoiseSource("n", { density: 0.004, rate: 6 }));
        comp.start();

        // Discard the first 600ms so JIT warmup and first paint do not land
        // in the measurement.
        setTimeout(() => {
          const f0 = comp.stats.frames;
          const t0 = performance.now();
          let writeAcc = 0, samples = 0;
          const poll = setInterval(() => { writeAcc += comp.stats.writes; samples++; }, 50);

          setTimeout(() => {
            clearInterval(poll);
            const elapsed = (performance.now() - t0) / 1000;
            const frames = comp.stats.frames - f0;
            const grid = comp.getGrid();
            const res: Result = {
              renderer: kind,
              density: dense ? "dense" : "sparse",
              cells: comp.stats.cells,
              cols: grid.cols,
              rows: grid.rows,
              fps: +(frames / elapsed).toFixed(1),
              frameMs: +comp.stats.frameMs.toFixed(3),
              writesPerFrame: +(writeAcc / Math.max(1, samples)).toFixed(1),
              frames,
            };
            comp.destroy();
            host.textContent = "";
            resolve(res);
          }, RUN_MS);
        }, 600);
      }),
    []
  );

  const runAll = useCallback(async () => {
    setRunning(true);
    setResults([]);
    const out: Result[] = [];
    for (const dense of [false, true]) {
      for (const kind of ["single-pre", "row"] as const) {
        setNote(`Running ${kind} · ${dense ? "dense" : "sparse"}…`);
        const r = await runOne(kind, dense);
        out.push(r);
        setResults([...out]);
      }
    }
    setNote("Complete");
    setRunning(false);
    (window as unknown as { __bench: Result[] }).__bench = out;
  }, [runOne]);

  useEffect(() => {
    (window as unknown as { __runBench: () => Promise<void> }).__runBench = runAll;
  }, [runAll]);

  return (
    <LabFrame
      state="Renderer benchmark"
      note="Identical field, identical sources, media-driven so the field genuinely churns. First 600ms discarded."
    >
      <div className="flex flex-wrap items-center gap-3 px-5 py-3">
        <button onClick={runAll} disabled={running} className="btn btn-solid">
          {running ? "Running…" : "Run benchmark"}
        </button>
        <span className="font-mono text-[10px] tracking-[0.14em] text-grey-2">
          {note}{viewport ? ` · viewport ${viewport}` : ""}
        </span>
      </div>

      {results.length > 0 && (
        <table className="mx-5 mb-4 w-[calc(100%-2.5rem)] border-collapse font-mono text-[11px]">
          <thead>
            <tr className="text-left text-grey-3">
              {["renderer", "density", "grid", "cells", "fps", "ms/frame", "dom writes/frame"].map((h) => (
                <th key={h} className="border-b border-line py-2 pr-4 font-normal">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {results.map((r) => (
              <tr key={r.renderer + r.density}>
                <td className="border-b border-line-faint py-2 pr-4">{r.renderer}</td>
                <td className="border-b border-line-faint py-2 pr-4 text-grey-1">{r.density}</td>
                <td className="border-b border-line-faint py-2 pr-4 text-grey-1">{r.cols}×{r.rows}</td>
                <td className="border-b border-line-faint py-2 pr-4 text-grey-1">{r.cells}</td>
                <td className="border-b border-line-faint py-2 pr-4">{r.fps}</td>
                <td className="border-b border-line-faint py-2 pr-4">{r.frameMs}</td>
                <td className="border-b border-line-faint py-2 pr-4 text-grey-1">{r.writesPerFrame}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <div ref={hostRef} className="mx-5 mb-8" style={{ height: "58vh" }} />
    </LabFrame>
  );
}
