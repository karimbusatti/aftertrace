import { ArrayBufferTarget, Muxer } from "mp4-muxer";

/**
 * THE RECORDER.
 *
 * It encodes the screen as it is drawn, so the video exists the moment the
 * recording stops. Where the browser can encode H.264 itself that is an MP4;
 * otherwise the canvas is recorded by MediaRecorder in whatever it offers.
 */

const LONG_EDGE = 1920;
const FPS = 30;
const RATE = 14_000_000;
/** High is smaller for the same look. Baseline is the one that always works. */
const CODECS = ["avc1.640033", "avc1.420033", "avc1.42002a", "avc1.420028"];

const within = <T,>(p: Promise<T>, ms: number): Promise<T> => Promise.race([p, new Promise<T>((_, no) => setTimeout(() => no(new Error("the encoder did not answer")), ms))]);

/**
 * Saying it can is not the same as doing it. Safari takes High, gives back four
 * frames, and on a longer video gives back nothing at all, so ask for eight.
 */
async function encodes(config: VideoEncoderConfig): Promise<boolean> {
  if (!(await VideoEncoder.isConfigSupported(config).then((r) => !!r.supported, () => false))) return false;
  let out = 0, bad = false; const e = new VideoEncoder({ output: () => { out++; }, error: () => { bad = true; } });
  try {
    const cv = document.createElement("canvas"), c = cv.getContext("2d")!; cv.width = config.width; cv.height = config.height;
    e.configure(config);
    for (let i = 0; i < 8; i++) { c.fillStyle = i % 2 ? "#fff" : "#000"; c.fillRect(i * 9, 0, 90, 90); const f = new VideoFrame(cv, { timestamp: (i * 1e6) / FPS }); e.encode(f, { keyFrame: i === 0 }); f.close(); }
    await within(e.flush(), 700); return out === 8 && !bad;
  } catch { return false; } finally { try { e.close(); } catch {} }
}
const settingsFor = (width: number, height: number, codec: string): VideoEncoderConfig => ({ codec, width, height, bitrate: RATE, framerate: FPS, latencyMode: "quality" });
const known = new Map<string, Promise<string | null>>();
/** The best setting this browser really encodes at this size. Asked once. */
function codecFor(width: number, height: number): Promise<string | null> {
  const key = `${width}x${height}`; let p = known.get(key);
  if (!p) known.set(key, (p = (async () => { if (typeof VideoEncoder !== "undefined") for (const c of CODECS) if (await encodes(settingsFor(width, height, c))) return c; return null; })()));
  return p;
}
const sizeOf = (src: HTMLCanvasElement): [number, number] => { const k = Math.min(1, LONG_EDGE / Math.max(src.width, src.height)); return [Math.round((src.width * k) / 2) * 2, Math.round((src.height * k) / 2) * 2]; };

export interface Take { blob: Blob; url: string; ext: string; seconds: number; width: number; height: number }

export class Recorder {
  private enc: VideoEncoder | null = null;
  private mux: Muxer<ArrayBufferTarget> | null = null;
  private media: MediaRecorder | null = null;
  private chunks: Blob[] = [];
  private cv = document.createElement("canvas");
  private c = this.cv.getContext("2d", { alpha: false })!;
  private t0 = 0; private lastT = -1; private n = 0;
  private failed: Error | null = null;

  constructor(private src: HTMLCanvasElement) {
    [this.cv.width, this.cv.height] = sizeOf(src);
  }

  /** Find out how to record while there is still time, so pressing it starts it. */
  static prepare(src: HTMLCanvasElement): void { void codecFor(...sizeOf(src)); }

  async start(): Promise<void> {
    const { width, height } = this.cv;
    const codec = await codecFor(width, height);
    if (codec) {
      this.mux = new Muxer({ target: new ArrayBufferTarget(), video: { codec: "avc", width, height }, fastStart: "in-memory", firstTimestampBehavior: "offset" });
      this.enc = new VideoEncoder({ output: (chunk, meta) => this.mux!.addVideoChunk(chunk, meta), error: (e) => { this.failed = e; } });
      this.enc.configure(settingsFor(width, height, codec));
    }
    if (!this.enc) {
      if (typeof MediaRecorder === "undefined") throw new Error("this browser cannot record video");
      const type = ["video/mp4", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t));
      this.media = new MediaRecorder(this.cv.captureStream(FPS), { mimeType: type, videoBitsPerSecond: RATE });
      this.media.ondataavailable = (e) => { if (e.data.size) this.chunks.push(e.data); };
      this.media.start(500);
    }
    this.t0 = performance.now();
  }

  /** Call straight after the canvas has been drawn. */
  frame(): void {
    const t = performance.now() - this.t0;
    if (t - this.lastT < 1000 / FPS - 4) return;
    this.lastT = t;
    this.c.drawImage(this.src, 0, 0, this.cv.width, this.cv.height);
    if (!this.enc || this.failed || this.enc.encodeQueueSize > 6) return;
    const f = new VideoFrame(this.cv, { timestamp: Math.round(t * 1000), duration: Math.round(1e6 / FPS) });
    this.enc.encode(f, { keyFrame: this.n++ % 45 === 0 });
    f.close();
  }

  async stop(): Promise<Take> {
    const seconds = (performance.now() - this.t0) / 1000;
    let blob: Blob;
    if (this.enc) {
      try { await within(this.enc.flush(), 10_000); } finally { try { this.enc.close(); } catch {} }
      if (this.failed) throw this.failed;
      this.mux!.finalize();
      blob = new Blob([this.mux!.target.buffer], { type: "video/mp4" });
    } else {
      const m = this.media!;
      await within(new Promise<void>((ok) => { m.onstop = () => ok(); m.stop(); }), 10_000);
      blob = new Blob(this.chunks, { type: m.mimeType });
    }
    if (!blob.size) throw new Error("the recording came out empty");
    return {
      blob, url: URL.createObjectURL(blob), seconds,
      ext: blob.type.includes("webm") ? "webm" : "mp4",
      width: this.cv.width, height: this.cv.height,
    };
  }

  cancel(): void {
    try { this.enc?.close(); } catch {}
    try { if (this.media?.state !== "inactive") this.media?.stop(); } catch {}
  }
}
