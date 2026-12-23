/**
 * WHERE THE PERSON IS.
 *
 * Google's selfie segmentation, served from this site and run on the
 * visitor's own GPU. No frame is sent anywhere. It answers one question, per
 * pixel — person, or not — and knows nothing about who.
 */

const BASE = "/mp/selfie/";
const SIZE = 256;

interface Results { segmentationMask: CanvasImageSource }
interface Solution {
  setOptions(o: { modelSelection: 0 | 1; selfieMode?: boolean }): void;
  onResults(f: (r: Results) => void): void;
  initialize(): Promise<void>;
  send(i: { image: HTMLVideoElement }): Promise<void>;
  close(): Promise<void>;
}
declare global {
  interface Window { SelfieSegmentation?: new (o: { locateFile: (f: string) => string }) => Solution }
}

let script: Promise<void> | null = null;
function load(): Promise<void> {
  if (window.SelfieSegmentation) return Promise.resolve();
  script ??= new Promise<void>((ok, no) => {
    const s = document.createElement("script");
    s.src = `${BASE}selfie_segmentation.js`;
    s.onload = () => ok();
    s.onerror = () => { script = null; s.remove(); no(new Error("the person finder did not load")); };
    document.head.appendChild(s);
  });
  return script;
}

export class Segmenter {
  /** Red channel: how sure it is that this is a person. */
  readonly mask = document.createElement("canvas");
  /** Share of the frame that is somebody. */
  coverage = 0;
  ready = false;
  private c: CanvasRenderingContext2D;
  private probe = document.createElement("canvas");
  private pc: CanvasRenderingContext2D;
  private sol: Solution | null = null;
  private busy = false;
  private closed = false;
  private n = 0;
  private last = -1;

  constructor() {
    this.mask.width = this.mask.height = SIZE;
    this.c = this.mask.getContext("2d")!;
    this.c.fillStyle = "#000"; this.c.fillRect(0, 0, SIZE, SIZE);
    this.probe.width = this.probe.height = 24;
    this.pc = this.probe.getContext("2d", { willReadFrequently: true })!;
  }

  async start(): Promise<void> {
    await load();
    if (this.closed) return;
    const sol = new window.SelfieSegmentation!({ locateFile: (f) => BASE + f });
    sol.setOptions({ modelSelection: 0 });
    sol.onResults((r) => this.take(r));
    await sol.initialize();
    if (this.closed) { void sol.close(); return; }
    this.sol = sol;
    this.ready = true;
  }

  private take(r: Results): void {
    const c = this.c;
    // A little of the last answer is kept, which steadies the outline.
    c.globalCompositeOperation = "source-over";
    c.globalAlpha = this.n ? 0.72 : 1;
    c.fillStyle = "#000"; c.fillRect(0, 0, SIZE, SIZE);
    c.globalCompositeOperation = "lighter";
    c.drawImage(r.segmentationMask, 0, 0, SIZE, SIZE);
    c.globalCompositeOperation = "source-over";
    c.globalAlpha = 1;
    if (this.n++ % 4 === 0) {
      this.pc.drawImage(this.mask, 0, 0, 24, 24);
      const d = this.pc.getImageData(0, 0, 24, 24).data;
      let k = 0;
      for (let i = 0; i < d.length; i += 4) if (d[i] > 127) k++;
      this.coverage = k / 576;
    }
  }

  /** Offer a frame. Ignored while the last one is still being worked on. */
  push(v: HTMLVideoElement): void {
    if (!this.sol || this.busy || v.readyState < 2 || v.currentTime === this.last) return;
    this.last = v.currentTime;
    this.busy = true;
    this.sol.send({ image: v }).catch(() => {}).finally(() => { this.busy = false; });
  }

  close(): void {
    this.closed = true;
    const s = this.sol; this.sol = null; this.ready = false;
    if (s) void s.close().catch(() => {});
  }
}
