/**
 * The street, without asking the browser to play a video.
 *
 * A phone saving its battery refuses to start a video until it is touched. The
 * boxes had their own list to go by, so they went on following nobody. Here
 * every picture is decoded as it is wanted, on the page's own clock, and
 * `currentTime` is always the time of the picture that is really showing.
 *
 * It answers to the few things of a <video> that the rest of the site uses.
 */
export interface Film { currentTime: number; readonly paused: boolean; readonly readyState: number; readonly videoWidth: number; readonly videoHeight: number; play(): Promise<void>; pause(): void }
export interface Cut { fps: number; frames: number; codec: string; sizes: number[]; keys: number[] }

const AHEAD = 5;

export class Reel implements Film {
  readyState = 0; videoWidth = 0; videoHeight = 0; paused = true;
  /** What is showing now. */
  picture: VideoFrame | null = null;
  /** Called once if it cannot go on. */
  lost: () => void = () => {};
  private line: VideoFrame[] = []; private dec: VideoDecoder | null = null; private starts: number[] = [];
  /** Pictures are numbered on and on, round after round, so the end runs into the beginning. */
  private fed = 0; private from = 0; private now = 0; private showing = -1; private last = 0; private failed = 0;

  private constructor(private bytes: Uint8Array, private cut: Cut, private config: VideoDecoderConfig) { let at = 0; for (const n of cut.sizes) { this.starts.push(at); at += n; } }

  /** Resolves when there is a picture to show, and throws where that will not happen. */
  static async open(url: string, cut: Cut, at: number): Promise<Reel> {
    if (typeof VideoDecoder === "undefined") throw new Error("no decoder");
    const config: VideoDecoderConfig = { codec: cut.codec, optimizeForLatency: true };
    if (!(await VideoDecoder.isConfigSupported(config)).supported) throw new Error("not this kind");
    const r = await fetch(url); if (!r.ok) throw new Error("the street did not load");
    const reel = new Reel(new Uint8Array(await r.arrayBuffer()), cut, config);
    reel.currentTime = at;
    for (let i = 0; i < 160 && !reel.picture && reel.failed < 3; i++) { await new Promise((q) => setTimeout(q, 25)); reel.step(); }
    if (!reel.picture) { reel.close(); throw new Error("nothing came out"); }
    return reel;
  }

  get currentTime(): number { return (Math.max(0, this.showing) % this.cut.frames) / this.cut.fps; }
  set currentTime(t: number) { this.jump(Math.floor(t * this.cut.fps + 0.01) % this.cut.frames); }

  play(): Promise<void> { if (this.paused) { this.paused = false; this.last = performance.now(); } return Promise.resolve(); }
  pause(): void { this.paused = true; }

  /** Move the clock on, and show what belongs to it. */
  step(): void {
    const t = performance.now(), { fps } = this.cut;
    // Late pictures hold the clock up. They are never jumped over.
    if (!this.paused) this.now = Math.min(this.now + (Math.min(100, t - this.last) / 1000) * fps, Math.max(this.from, this.showing) + this.line.length + 0.99);
    this.last = t;
    while (this.line.length && this.number(this.line[0]) <= this.now) {
      this.picture?.close(); this.picture = this.line.shift()!; this.showing = this.number(this.picture);
      this.videoWidth = this.picture.displayWidth; this.videoHeight = this.picture.displayHeight; this.readyState = 4;
    }
    // A browser may take its decoder back from a page nobody is looking at.
    if (!this.dec || this.dec.state === "closed") { if (this.failed < 3) this.jump(Math.max(0, this.showing) % this.cut.frames); return; }
    this.feed();
  }

  close(): void {
    this.failed = 9; this.paused = true; this.readyState = 0;
    if (this.dec && this.dec.state !== "closed") this.dec.close(); this.dec = null;
    this.line.forEach((f) => f.close()); this.line = []; this.picture?.close(); this.picture = null;
  }

  private number(f: VideoFrame): number { return Math.round((f.timestamp * this.cut.fps) / 1e6); }

  private jump(frame: number): void {
    const { frames, keys } = this.cut, key = [...keys].reverse().find((k) => k <= frame) ?? 0;
    this.line.forEach((f) => f.close()); this.line = [];
    if (this.dec && this.dec.state !== "closed") this.dec.close();
    this.fed = (Math.floor(this.fed / frames) + 1) * frames + key; this.now = this.from = this.fed - key + frame;
    const from = this.from, dec: VideoDecoder = new VideoDecoder({
      output: (f) => { if (dec !== this.dec || this.number(f) < from) { f.close(); return; } this.failed = 0; this.line.push(f); },
      error: () => { if (dec !== this.dec) return; this.dec = null; if (++this.failed === 3) this.lost(); },
    });
    this.dec = dec; dec.configure(this.config); this.feed();
  }

  private feed(): void {
    const { frames, fps, sizes, keys } = this.cut, dec = this.dec!;
    while (dec.state === "configured" && this.fed <= Math.max(this.from, this.showing) + AHEAD) {
      const i = this.fed % frames;
      dec.decode(new EncodedVideoChunk({ type: keys.includes(i) ? "key" : "delta", timestamp: Math.round((this.fed * 1e6) / fps), duration: Math.round(1e6 / fps), data: this.bytes.subarray(this.starts[i], this.starts[i] + sizes[i]) }));
      this.fed++;
    }
  }
}

/** Start a video. A phone saving its battery only does that from inside a touch, so then it waits for one. */
export async function starts(v: HTMLVideoElement, ask: () => void, signal?: AbortSignal): Promise<void> {
  try { await v.play(); return; } catch (e) { if ((e as Error).name !== "NotAllowedError") throw e; }
  ask();
  await new Promise<void>((ok, no) => {
    // Safari counts the end of a touch, not the beginning.
    const kinds = ["touchend", "click", "keydown"], off = () => kinds.forEach((k) => removeEventListener(k, on));
    const on = () => { v.play().then(() => { off(); ok(); }, (e: Error) => { if (e.name !== "NotAllowedError") { off(); no(e); } }); };
    kinds.forEach((k) => addEventListener(k, on)); signal?.addEventListener("abort", off, { once: true });
  });
}
