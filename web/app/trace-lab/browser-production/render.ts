import { exportTracefield, canEncode } from "@/lib/tracefield/export/encode";
import { FRAMING } from "@/lib/framing";
import type { EffectDefinition } from "@/lib/registry";

/**
 * MAKE VIDEO.
 *
 * One contract, two implementations. A trace field is encoded in the browser
 * from deterministically rendered frames; a server effect is rendered by the
 * pipeline that has always rendered it. The visitor is never told which, and
 * never needs to be: both produce a file and both report real state while they
 * work.
 *
 * Nothing here estimates. Every number that reaches the screen came from a
 * frame counter — the encoder's for one path, the pipeline's for the other.
 */

export interface RenderProgress {
  /**
   * What is actually happening, in the machine's own words.
   *
   * The server's own vocabulary, passed through untouched — including
   * `analysing_audio`, which is a real pass and not a euphemism for waiting.
   */
  phase: string;
  frame?: number;
  totalFrames?: number;
}

export interface RenderOutcome {
  blob: Blob;
  url: string;
  /** For the filename, and for Inspect to ask the backend about. */
  jobId?: string;
  width?: number;
  height?: number;
  frames?: number;
  ms: number;
  /** Bench only: every frame was confirmed. See `ExportResult.verified`. */
  verified?: boolean;
  /** Which path produced it. Bench only; never shown to a visitor. */
  via: "canvas" | "server";
}

export interface RenderRequest {
  effect: EffectDefinition;
  alter: number;
  /** The clip, as bytes, for the server path. */
  source: () => Promise<Blob | null>;
  /** The clip, as a URL, for the deterministic client path. */
  sourceUrl: string;
  apiBase: string;
  /** The browsing box in CSS pixels, and how many device pixels per one. */
  cssWidth: number;
  cssHeight: number;
  scale: number;
  /** The glyph multiplier the field was browsed at. */
  cellScale?: number;
  maxCells?: number;
  /** Flip left-right, as a front camera's preview is shown. */
  mirror?: boolean;
  fps: number;
  seconds: number;
  onProgress?: (p: RenderProgress) => void;
  signal?: AbortSignal;
}

export function canRenderInBrowser(effect: EffectDefinition): boolean {
  return effect.export.kind === "tracefield-canvas" && canEncode();
}

export async function makeVideo(req: RenderRequest): Promise<RenderOutcome> {
  const t0 = performance.now();
  const { effect } = req;

  if (effect.export.kind === "tracefield-canvas") {
    if (!canEncode()) {
      throw new Error("this browser cannot encode video yet");
    }
    if (effect.preview.kind !== "tracefield") {
      throw new Error("this effect has no field to encode");
    }
    req.onProgress?.({ phase: "preparing" });
    const out = await exportTracefield({
      layers: effect.preview.layers,
      videoUrl: req.sourceUrl,
      cssWidth: req.cssWidth,
      cssHeight: req.cssHeight,
      scale: req.scale,
      cellScale: req.cellScale,
      maxCells: req.maxCells,
      mirror: req.mirror,
      fps: req.fps,
      seconds: req.seconds,
      alter: req.alter,
      background: "#000000",
      signal: req.signal,
      onProgress: (frame, totalFrames, phase) =>
        req.onProgress?.({ phase, frame, totalFrames }),
    });
    req.onProgress?.({ phase: "done", frame: out.frames, totalFrames: out.frames });
    return {
      blob: out.blob,
      url: URL.createObjectURL(out.blob),
      width: out.width,
      height: out.height,
      frames: out.frames,
      ms: Math.round(performance.now() - t0),
      verified: out.verified,
      via: "canvas",
    };
  }

  if (effect.export.kind !== "server") {
    throw new Error("this effect cannot be exported");
  }

  req.onProgress?.({ phase: "preparing" });
  const blob = await req.source();
  if (!blob) throw new Error("the clip is not available");

  const form = new FormData();
  form.append("file", blob, "source.mp4");
  form.append("preset", effect.export.presetId);
  // The framing the visitor chose, so the file is the picture they saw.
  form.append("crop_aspect", String(req.cssWidth / req.cssHeight));
  form.append("crop_zoom", String(FRAMING.zoom));
  form.append("crop_fy", String(FRAMING.fy));
  // The same size the preview was rendered at, for the same reason: these
  // effects have pixel-sized features and a bigger file would be a different
  // grain, not a sharper one. There is no second export look.
  form.append("out_edge", String(Math.round(req.cssHeight)));
  // The one authored quantity. The browser sends a multiplier; what it means
  // for this preset is decided server-side, in ALTER_KEY.
  form.append("alter", String(req.alter));
  // No length cap: a proxy must never be handed back as a result.

  const submit = await fetch(`${req.apiBase}/process`, { method: "POST", body: form, signal: req.signal });
  if (!submit.ok) throw new Error("the render could not be started");
  const { job_id: jobId } = (await submit.json()) as { job_id: string };

  for (;;) {
    if (req.signal?.aborted) throw new Error("aborted");
    const res = await fetch(`${req.apiBase}/progress/${jobId}`);
    if (!res.ok) throw new Error("lost contact with the render");
    const p = (await res.json()) as {
      phase: string; status: string; frame?: number; total_frames?: number;
    };
    if (p.status === "error") throw new Error("the render failed");
    req.onProgress?.({ phase: p.phase, frame: p.frame, totalFrames: p.total_frames });
    if (p.phase === "done") break;
    await new Promise((r) => setTimeout(r, 200));
  }

  const file = await fetch(`${req.apiBase}/download/${jobId}`);
  if (!file.ok) throw new Error("the render finished but could not be fetched");
  const outBlob = await file.blob();
  return {
    blob: outBlob,
    url: URL.createObjectURL(outBlob),
    jobId,
    ms: Math.round(performance.now() - t0),
    via: "server",
  };
}

/**
 * A filename someone would keep.
 *
 * The effect's own name and a short token, because two exports of the same
 * effect on the same day should not overwrite each other in a downloads
 * folder. The job id is never used: it is the machine's bookkeeping.
 */
export function exportFilename(effect: EffectDefinition): string {
  const token = Math.random().toString(36).slice(2, 7);
  return `aftertrace-${effect.id}-${token}.mp4`;
}
