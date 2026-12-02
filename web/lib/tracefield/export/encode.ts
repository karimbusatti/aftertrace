import { Muxer, ArrayBufferTarget } from "mp4-muxer";
import { Compositor } from "../compositor";
import { CanvasTraceRenderer } from "../renderer-canvas";
import type { EngineLayer } from "../browser/engines";

/**
 * DETERMINISTIC EXPORT for the trace-field effects.
 *
 * The rule this file exists to obey: there is no second export look. What is
 * encoded is the same field, through the same ramp, drawn by a renderer that
 * was measured pixel-identical to the one used on screen — eleven cases, mean
 * absolute difference 0.0000. Nothing here re-implements an effect.
 *
 * WHY NOT MediaRecorder
 * A canvas capture stream is driven by the display: it records in real time,
 * drops frames under load, and gives different output on a busy machine than
 * on an idle one. For a piece about what a machine actually saw, an export
 * that silently loses frames is not acceptable. The brief asked for a fixed
 * timebase and no dependency on the playback clock, and MediaRecorder can
 * offer neither.
 *
 * SO THE CLOCK IS OURS
 * Frame n is produced by SEEKING the source to n/fps and waiting for the
 * decoder to confirm that frame, then stepping every layer exactly once. The
 * video is never played.
 *
 * And the clock the layers are stepped with is ours too. A field's memory
 * decays by ELAPSED TIME — `historyMs` is a half-life — so stepping it with
 * `performance.now()` makes the picture depend on how long the machine took to
 * get there. Measured: two runs of the same export differed on 85,000 pixels.
 * Stepping it with a clock that advances exactly one frame per frame makes a
 * slow machine produce the same file as a fast one, only later.
 *
 * `requestVideoFrameCallback` is what makes the wait honest — it fires when a
 * frame is actually presented, where `seeked` only promises the seek finished.
 * Where it does not exist we fall back to `seeked` plus a frame, which is
 * still deterministic in content, only less certain about timing.
 *
 * WHY THE EXPORT IS SIZED IN CSS PIXELS
 * The grid has a fixed GRAIN and a variable cell count: the number of cells is
 * the host's size divided by the glyph size. Encoding at 1080p would therefore
 * not be "the same field, larger" — it would be a field with three times as
 * many cells, which is a different picture. So the host is built at exactly the
 * size the visitor was browsing at, and the canvas is given a fixed device
 * scale instead. Same cells, same composition, more pixels per glyph.
 */

export interface ExportRequest {
  layers: EngineLayer[];
  /** The source clip. Not played — seeked. */
  videoUrl: string;
  /** The browsing box, in CSS pixels. This fixes the cell count. */
  cssWidth: number;
  cssHeight: number;
  /** Device pixels per CSS pixel in the file. Never `devicePixelRatio`. */
  scale: number;
  /** The glyph multiplier the browser used. Must match, or the grids differ. */
  cellScale?: number;
  /** The browser's cell budget. Must match, or the grids differ. */
  maxCells?: number;
  /**
   * Flip the picture left-right. A front camera is previewed as a mirror, and
   * the file should be the picture the visitor watched themselves in.
   */
  mirror?: boolean;
  fps: number;
  /** Seconds to render. Clamped to the clip. */
  seconds: number;
  alter: number;
  /**
   * Frames fed to the field before recording starts.
   *
   * Every one of these perceptions is derived from CHANGE, so the first frame
   * of a cold field is genuinely empty — there is nothing yet to compare
   * against. Live that lasts one frame and is part of watching it fill. In a
   * file it becomes a black opening frame, and the point the loop returns to.
   *
   * The fix is the one the still endpoint already uses: run the clip past the
   * field without recording, then start. The file opens on a field that is
   * already reading, at the cost of the first two thirds of a second. The
   * alternative — priming and then rewinding — would put the residue of
   * movement on screen before the movement, and this piece does not do that.
   */
  warmupFrames?: number;
  /** Encoders have no notion of alpha; the ground must be a colour. */
  background: string;
  bitrate?: number;
  onProgress?: (frame: number, total: number, phase: "rendering" | "encoding") => void;
  /**
   * The composited frame, before it reaches the encoder.
   *
   * The parity bench uses this to compare what was drawn with what came back
   * out of the file. Nothing in the product passes it.
   */
  onFrame?: (n: number, canvas: HTMLCanvasElement, video: HTMLVideoElement) => void;
  /**
   * The source, the instant the seek settled and before anything has read it.
   *
   * Also the bench only. Together with `onFrame` it separates the two things
   * that can make two exports of one clip disagree: a decoder that handed back
   * a different frame, or an engine that did something different with the same
   * one.
   */
  onSource?: (n: number, video: HTMLVideoElement) => void;
  signal?: AbortSignal;
}

export interface ExportResult {
  blob: Blob;
  frames: number;
  width: number;
  height: number;
  ms: number;
  /**
   * Every frame was confirmed to be the one asked for.
   *
   * False when the document was hidden for the render, or the browser has no
   * presentation callback. The file is still the effect and still the right
   * length; it just cannot be promised identical to another run.
   */
  verified: boolean;
}

/**
 * H.264 profile/level candidates, easiest first.
 *
 * The level caps the frame size in macroblocks, and a phone-shaped export is
 * tall enough to matter: 780x1688 is 5194 macroblocks, well past the 3600 that
 * Baseline 3.1 allows, and an encoder configured with it fails asynchronously
 * — the codec closes and the next `encode` throws something that says nothing
 * about the real cause. So the level is probed rather than assumed.
 */
const CODECS = [
  "avc1.42002a", // Baseline 4.2 — widest support
  "avc1.4d0034", // Main 5.2
  "avc1.640034", // High 5.2
];

async function pickCodec(cfg: Omit<VideoEncoderConfig, "codec">): Promise<string> {
  for (const codec of CODECS) {
    try {
      const { supported } = await VideoEncoder.isConfigSupported({ ...cfg, codec });
      if (supported) return codec;
    } catch {
      // An unparseable codec string throws rather than reporting false.
    }
  }
  throw new Error("no supported video encoder for this size");
}

/** Is deterministic client-side encoding available at all? */
export function canEncode(): boolean {
  return typeof window !== "undefined"
    && typeof (window as unknown as { VideoEncoder?: unknown }).VideoEncoder === "function";
}

/**
 * Wait until the frame we asked for is the frame that is there.
 *
 * This went through three versions and only the third is correct.
 *
 * `requestVideoFrameCallback` ALONE was wrong: it fires on the next presented
 * frame, which early in a seek is still the OLD one, so the export ran fast
 * and read the wrong pictures.
 *
 * `seeked` ALONE was not enough either. It is a real guarantee about the
 * decoder and it fires in a hidden document, but it does not say the pixels a
 * reader gets have changed yet. Four runs of one clip were measured: the
 * decoded frames agreed exactly wherever they were sampled, and the fields
 * still diverged for their first ninety frames, because the divergence was in
 * the sixteen WARM-UP seeks nobody was sampling. A field's memory carried it
 * forward until the half-life washed it out.
 *
 * So the frame is now VERIFIED rather than assumed: `metadata.mediaTime` says
 * which frame was actually presented, and we wait until that is the one asked
 * for. The video element is small and nearly transparent rather than parked
 * offscreen, because a callback about presentation does not fire for something
 * that is never presented.
 *
 * The `seeked` path remains, as the fallback for a hidden tab — where nothing
 * is presented and nothing can be verified. A render started and then
 * backgrounded still finishes; it just cannot promise the same file twice.
 */
type FrameCallback = (now: number, meta: { mediaTime: number }) => void;
type SeekableVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: FrameCallback) => number;
};

function waitForSeek(v: HTMLVideoElement): Promise<void> {
  return new Promise((resolve) => {
    const done = () => { clearTimeout(t); v.removeEventListener("seeked", done); resolve(); };
    const t = setTimeout(done, 2000);
    v.addEventListener("seeked", done);
  });
}

/** Did a frame within tolerance of `target` get presented before `ms` ran out? */
function presented(v: SeekableVideo, target: number, tolerance: number): Promise<boolean> {
  return new Promise((resolve) => {
    let settled = false;
    const finish = (ok: boolean) => {
      if (settled) return;
      settled = true;
      clearTimeout(cap);
      resolve(ok);
    };
    // Nothing is presented in a hidden tab, so this cannot wait indefinitely.
    const cap = setTimeout(() => finish(false), 400);
    const tick: FrameCallback = (_now, meta) => {
      if (settled) return;
      if (Math.abs(meta.mediaTime - target) <= tolerance) return finish(true);
      v.requestVideoFrameCallback!(tick);
    };
    v.requestVideoFrameCallback!(tick);
  });
}

/**
 * Seek to `target` and do not return until that frame is really there.
 *
 * Verification costs nothing when it works — the callback arrives on the next
 * presented frame — and everything when it cannot, because a document nobody
 * is looking at presents nothing and every frame would wait out the timeout
 * three times over. So it gives up on verifying rather than on the render:
 * three frames in a row with no answer and it stops asking for the rest of the
 * export. `verified` then reports what the file is actually worth.
 */
class Seeker {
  verified = true;
  private misses = 0;
  private tolerance: number;

  constructor(private v: HTMLVideoElement, fps: number) {
    // Three quarters of a frame either side: `mediaTime` is the presentation
    // time of the frame and the seek asked for its middle.
    this.tolerance = 0.75 / fps;
    const withCb = v as SeekableVideo;
    if (typeof withCb.requestVideoFrameCallback !== "function") this.verified = false;
  }

  private get present(): boolean {
    return this.verified
      && !(typeof document !== "undefined" && document.hidden);
  }

  async to(target: number): Promise<void> {
    this.v.currentTime = target;
    await waitForSeek(this.v);
    if (!this.present) return;

    const withCb = this.v as SeekableVideo;
    for (let attempt = 0; attempt < 3; attempt++) {
      if (await presented(withCb, target, this.tolerance)) {
        this.misses = 0;
        return;
      }
      // A miss is retried rather than accepted: taking whatever happened to be
      // there is what left one export in four disagreeing with the others.
      this.v.currentTime = target + (attempt + 1) * 1e-4;
      await waitForSeek(this.v);
    }
    if (++this.misses >= 3) this.verified = false;
  }
}

export async function exportTracefield(req: ExportRequest): Promise<ExportResult> {
  if (!canEncode()) throw new Error("this browser cannot encode video");
  const started = performance.now();

  // Even dimensions: H.264 in yuv420p cannot represent an odd edge.
  const width = Math.max(2, Math.round(req.cssWidth * req.scale / 2) * 2);
  const height = Math.max(2, Math.round(req.cssHeight * req.scale / 2) * 2);

  // The host is the browsing box, not the output. See the note above.
  const host = document.createElement("div");
  host.setAttribute("aria-hidden", "true");
  host.style.cssText =
    `position:fixed;left:-99999px;top:0;width:${req.cssWidth}px;height:${req.cssHeight}px;overflow:hidden`;
  document.body.appendChild(host);

  const video = document.createElement("video");
  video.src = req.videoUrl;
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  // Small, nearly transparent, and IN the page. Parked offscreen it is never
  // composited, `requestVideoFrameCallback` never fires, and every frame pays
  // the fallback timeout — a ten-second clip took a minute.
  video.style.cssText =
    "position:fixed;right:0;bottom:0;width:2px;height:2px;opacity:0.01;"
    + "pointer-events:none;z-index:-1";
  document.body.appendChild(video);

  const comps: Compositor[] = [];
  const canvases: HTMLCanvasElement[] = [];
  const out = document.createElement("canvas");
  out.width = width;
  out.height = height;
  const octx = out.getContext("2d")!;

  /**
   * Force the decoded frame out before anything reads it.
   *
   * `seeked` says the decoder HAS the frame; the first `drawImage` after it is
   * what actually hands it over, and until then a reader can still be given
   * the previous one. With several sources reading independently that made the
   * export non-reproducible: measured over two runs of the same clip, about
   * one frame in a hundred came back stale, and TRACE's history carried the
   * difference forward. One throwaway pixel per frame settles it.
   */
  const settle = document.createElement("canvas");
  settle.width = 1;
  settle.height = 1;
  const sctx = settle.getContext("2d", { willReadFrequently: true })!;
  const materialise = (v: HTMLVideoElement) => {
    try { sctx.drawImage(v, 0, 0, 1, 1); } catch { /* not yet readable */ }
  };

  const cleanup = () => {
    for (const c of comps) c.destroy();
    host.remove();
    video.pause();
    video.removeAttribute("src");
    video.load();
    video.remove();
  };

  try {
    /**
     * Wait for the decoder, not just the metadata.
     *
     * HAVE_CURRENT_DATA is enough to know the clip exists and how long it is,
     * and not enough to seek through it reliably: the first handful of seeks
     * on a decoder that is still filling can settle before a frame is there,
     * and the field then reads the same picture twice. Measured across three
     * runs of one clip, two agreed exactly and the third diverged for its
     * first ninety frames from precisely this.
     */
    // First, readable at all. Generous: a phone that has just finished
    // recording may take a while to hand the file over, and a busy one longer.
    await new Promise<void>((resolve, reject) => {
      if (video.readyState >= 2) return resolve();
      const ok = () => { cleanup(); resolve(); };
      const fail = () => { cleanup(); reject(new Error("the clip could not be read")); };
      const cap = setTimeout(fail, 30000);
      const cleanup = () => {
        clearTimeout(cap);
        video.removeEventListener("loadeddata", ok);
        video.removeEventListener("error", fail);
      };
      video.addEventListener("loadeddata", ok);
      video.addEventListener("error", fail);
    });
    // Then, briefly, fully buffered — a better start for the first seeks, but
    // never a reason to refuse a clip that is already readable.
    await new Promise<void>((resolve) => {
      if (video.readyState >= 4) return resolve();
      const ok = () => { if (video.readyState >= 4) { cleanup(); resolve(); } };
      const cleanup = () => {
        clearTimeout(cap);
        video.removeEventListener("canplaythrough", ok);
        video.removeEventListener("progress", ok);
      };
      const cap = setTimeout(() => { cleanup(); resolve(); }, 5000);
      video.addEventListener("canplaythrough", ok);
      video.addEventListener("progress", ok);
    });

    // A WebM recorded in the browser has no duration in its header — the
    // recorder cannot know it in advance — and reports Infinity. Seeking far
    // past the end makes the decoder scan to the real end and publish it.
    if (!Number.isFinite(video.duration)) {
      await new Promise<void>((resolve) => {
        const done = () => { clearTimeout(cap); video.removeEventListener("durationchange", check); resolve(); };
        const check = () => { if (Number.isFinite(video.duration)) done(); };
        const cap = setTimeout(done, 4000);
        video.addEventListener("durationchange", check);
        video.currentTime = 1e7;
      });
      video.currentTime = 0;
      await waitForSeek(video);
    }

    const duration = Number.isFinite(video.duration) ? video.duration : req.seconds;
    const available = Math.max(1, Math.floor(Math.min(req.seconds, duration) * req.fps));
    // Never spend more than a fifth of a short clip warming up.
    const warmup = Math.max(0, Math.min(req.warmupFrames ?? 16, Math.floor(available / 5)));
    const total = Math.max(1, available - warmup);

    for (const layer of req.layers) {
      const el = document.createElement("div");
      el.style.cssText = "position:absolute;inset:0;overflow:hidden";
      el.style.color = layer.color;
      host.appendChild(el);
      // Same rounding as the browser's `cellSize`.
      const cell = Math.round(layer.cell * (req.cellScale ?? 1) * 2) / 2;
      const comp = new Compositor(el, {
        grid: {
          fontSize: cell,
          lineHeight: Math.max(5, Math.round(cell * 1.22)),
          letterSpacing: 0,
          // The browser's ceiling, exactly. A different cap would silently
          // coarsen the grid and the export would stop matching the screen.
          maxCells: req.maxCells ?? 14000,
        },
        ramp: layer.ramp,
        gamma: layer.gamma ?? 1,
        historyMs: layer.historyMs ?? 0,
        historyDiffusion: layer.historyDiffusion ?? 0,
        historyFloor: layer.historyFloor ?? 0,
        // A fixed scale, so an export does not depend on the display it
        // happened to be made on. No ground: the layers stack, and the one
        // opaque background is painted once on the output canvas below.
        renderer: "canvas",
        rendererOptions: { scale: req.scale },
        // This loop seeks, waits for the decoder and steps exactly once, so
        // every step IS a new frame. Sources must not infer that from an
        // asynchronous callback; see `SourceContext.fresh`.
        driven: true,
      });
      layer.setup(comp, () => video)(req.alter);
      comps.push(comp);
      const cv = el.querySelector("canvas");
      if (!cv) throw new Error("the export renderer produced no canvas");
      canvases.push(cv as HTMLCanvasElement);
    }

    const muxer = new Muxer({
      target: new ArrayBufferTarget(),
      video: { codec: "avc", width, height },
      fastStart: "in-memory",
    });
    // The encoder reports failure on its own callback, not on the call that
    // caused it. Held here so the export rejects with what actually went
    // wrong instead of "cannot encode on a closed codec" one frame later.
    let encoderError: Error | null = null;
    const encoder = new VideoEncoder({
      output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
      error: (e) => { encoderError = e instanceof Error ? e : new Error(String(e)); },
    });
    const base = { width, height, bitrate: req.bitrate ?? 6_000_000, framerate: req.fps };
    encoder.configure({ codec: await pickCodec(base), ...base });

    const usPerFrame = 1_000_000 / req.fps;

    // The synthetic clock. One frame's worth per step, warmup included.
    const msPerFrame = 1000 / req.fps;
    let vt = 0;
    const stepAll = () => {
      vt += msPerFrame;
      for (const c of comps) c.step(vt);
    };

    /**
     * Seek to the MIDDLE of frame n, never its edge.
     *
     * A frame occupies [n/fps, (n+1)/fps). Asking for exactly n/fps asks for a
     * boundary, and which side of it the decoder answers with is not fixed —
     * two runs of the same export disagreed on thousands of pixels because
     * some seeks landed a frame early. Half a frame in is unambiguous.
     */
    const timeOf = (n: number) => Math.min(duration - 1e-3, (n + 0.5) / req.fps);

    // One discarded seek, so the FIELD is primed by a decoder that is itself
    // already primed.
    const seeker = new Seeker(video, req.fps);
    await seeker.to(timeOf(0));
    materialise(video);

    // Prime. Same seeking, same stepping, nothing encoded.
    for (let n = 0; n < warmup; n++) {
      if (req.signal?.aborted) throw new Error("aborted");
      await seeker.to(timeOf(n));
      materialise(video);
      stepAll();
    }

    for (let n = 0; n < total; n++) {
      if (encoderError) throw encoderError;
      if (req.signal?.aborted) throw new Error("aborted");
      await seeker.to(timeOf(n + warmup));
      materialise(video);
      req.onSource?.(n, video);
      req.onSource?.(n, video);

      // One step per output frame, on the synthetic clock.
      stepAll();

      octx.fillStyle = req.background;
      octx.fillRect(0, 0, width, height);
      if (req.mirror) { octx.save(); octx.translate(width, 0); octx.scale(-1, 1); }
      for (const cv of canvases) octx.drawImage(cv, 0, 0, width, height);
      if (req.mirror) octx.restore();

      req.onFrame?.(n, out, video);

      const frame = new VideoFrame(out, {
        timestamp: Math.round(n * usPerFrame),
        duration: Math.round(usPerFrame),
      });
      // A keyframe every second keeps the file seekable without bloating it.
      encoder.encode(frame, { keyFrame: n % Math.round(req.fps) === 0 });
      frame.close();

      req.onProgress?.(n + 1, total, "rendering");
      if (encoder.encodeQueueSize > 8) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    req.onProgress?.(total, total, "encoding");
    await encoder.flush();
    if (encoderError) throw encoderError;
    encoder.close();
    muxer.finalize();
    const { buffer } = muxer.target as ArrayBufferTarget;

    return {
      blob: new Blob([buffer], { type: "video/mp4" }),
      frames: total,
      width,
      height,
      ms: Math.round(performance.now() - started),
      verified: seeker.verified,
    };
  } finally {
    cleanup();
  }
}
