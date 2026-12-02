import type { EffectDefinition } from "./types";
import { FRAMING } from "@/lib/framing";

/**
 * PROGRESSIVE PREVIEW for effects with no browser renderer.
 *
 * Three of the provisional eight run in the Python pipeline and cannot draw a
 * frame in the browser. The visitor must still always be looking at their own
 * footage, so the screen improves in stages and is honest at every one:
 *
 *   SOURCE   immediately. Their own untreated clip, at the same crop the
 *            fields use. Never a checkerboard, never canned footage, never a
 *            card where the artwork goes.
 *   STILL    ~200ms. One frame of the ACTUAL effect on their ACTUAL clip,
 *            rendered by the same pipeline. This is what stops the gap reading
 *            as "the effect did nothing" — and it is a picture, not a spinner.
 *   PROXY    ~700ms. Short, low resolution, moving. Replaces the still.
 *
 * Each hand-over is a hard cut. Nothing dissolves, because a dissolve would
 * imply the machine was easing into an opinion rather than arriving at one.
 *
 * THREE ASSETS, THREE CACHES
 * still, proxy and the finished export are different things and are never
 * substituted for one another. In particular a proxy must never be handed to
 * anyone as a result: it is 360px of 2.5 seconds and the result is the whole
 * clip at full size.
 *
 * IDENTITY
 * Everything is keyed by source, effect and alter value. Changing the control
 * genuinely changes the render, so it genuinely invalidates both previews.
 */

export type PreviewPhase = "source" | "still" | "ready" | "failed";

export interface PreviewState {
  phase: PreviewPhase;
  /** A rendered frame, once there is one. Survives into the `ready` phase. */
  stillUrl?: string;
  /** The moving proxy, once there is one. */
  url?: string;
  /** Real counters from the pipeline. Never estimated, never invented. */
  frame?: number;
  totalFrames?: number;
  error?: string;
}

export interface ProxySettings {
  maxSeconds: number;
  warmupFrames: number;
  /** The browsing box's width / height. The server crops to it. */
  aspect: number;
  /**
   * The longest edge to render at — the size the browser will actually show.
   *
   * A target, not a ceiling. These effects have features measured in pixels, so
   * a still, a proxy and a finished file rendered at three different sizes
   * would be three different grains of the same effect. One size, throughout.
   */
  outEdge: number;
}

export const DEFAULT_PROXY: ProxySettings = {
  maxSeconds: 2.5,
  // Several effects are temporal — crystallize tracks corners between frames,
  // chromatic_ghost delays channels against each other. Frame zero would show
  // them in a state the visitor never sees again.
  warmupFrames: 10,
  // Overwritten by the browser with its real box. These defaults are only
  // what a caller gets for not saying.
  aspect: 390 / 844,
  outEdge: 844,
};

const IDLE: PreviewState = { phase: "source" };

/**
 * What to say when it did not work.
 *
 * The browser's own words for a network failure are "Failed to fetch", which
 * is true and means nothing to anyone. Everything the visitor is told here is
 * a plain statement of what the machine could not do.
 */
export function plainly(err: unknown): string {
  if (err instanceof TypeError) return "no answer from the renderer";
  return err instanceof Error ? err.message : "the reading failed";
}

function keyFor(effect: EffectDefinition, alter: number): string {
  return `${effect.id}|${alter}`;
}

export class PreviewStore {
  /**
   * The framing, on every request.
   *
   * A still, a proxy and a final render must all come back cut to the same
   * rectangle, or holding for the original — the one gesture the browser is
   * built around — would compare two different pictures.
   */
  private appendFraming(form: FormData, alter?: number): void {
    if (alter !== undefined) form.append("alter", String(alter));
    form.append("crop_aspect", String(this.proxy.aspect));
    form.append("crop_zoom", String(FRAMING.zoom));
    form.append("crop_fy", String(FRAMING.fy));
    form.append("out_edge", String(Math.round(this.proxy.outEdge)));
  }

  private stills = new Map<string, string>();
  private proxies = new Map<string, string>();
  private states = new Map<string, PreviewState>();
  private running = new Set<string>();
  private listeners = new Set<() => void>();
  /** Bench only: how long each stage took, most recent per effect. */
  readonly timings = new Map<string, { stillMs?: number; proxyMs?: number }>();

  constructor(
    private apiBase: string,
    private source: () => Promise<Blob | null>,
    private proxy: ProxySettings = DEFAULT_PROXY
  ) {}

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }
  private emit(): void {
    for (const fn of this.listeners) fn();
  }

  stateFor(effect: EffectDefinition, alter: number): PreviewState {
    if (effect.preview.kind !== "server") return IDLE;
    const key = keyFor(effect, alter);
    const stillUrl = this.stills.get(key);
    const url = this.proxies.get(key);
    if (url) return { phase: "ready", url, stillUrl };
    const live = this.states.get(key);
    if (stillUrl) return { phase: "still", stillUrl, frame: live?.frame, totalFrames: live?.totalFrames };
    return live ?? IDLE;
  }

  /**
   * What the visitor is looking at RIGHT NOW.
   *
   * Only one identity is ever worth rendering, and the browser can change it
   * faster than the server can answer — swiping through the rail, or dragging
   * a value across twenty steps. Every stage checks this before it starts, so
   * an overtaken request stops at the next boundary instead of racing to put a
   * picture on screen for a perception nobody is on any more.
   */
  private wanted = "";
  private inflight: AbortController | null = null;

  /** True while `key` is still the thing on screen. */
  private current(key: string): boolean {
    return this.wanted === key;
  }

  /**
   * Bring an effect up to date: a frame first, then a moving proxy.
   *
   * Safe to call on every focus change. Cached stages return immediately, a
   * stage already running for this exact identity is not started twice, and a
   * stage running for a stale one is abandoned.
   */
  async focus(effect: EffectDefinition, alter: number): Promise<void> {
    if (effect.preview.kind !== "server") return;
    const key = keyFor(effect, alter);
    this.wanted = key;
    if (this.running.has(key)) return;
    if (this.proxies.has(key)) return;

    // Whatever the last focus was still waiting on, it is not this.
    this.inflight?.abort();
    const ac = new AbortController();
    this.inflight = ac;

    this.running.add(key);
    try {
      const blob = await this.source();
      if (!blob) {
        this.states.set(key, { phase: "failed", error: "the clip is not ready" });
        this.emit();
        return;
      }
      const preset = effect.preview.presetId;

      if (!this.stills.has(key)) {
        const t0 = performance.now();
        try {
          const form = new FormData();
          form.append("file", blob, "source.mp4");
          form.append("preset", preset);
          form.append("warmup_frames", String(this.proxy.warmupFrames));
          this.appendFraming(form, alter);
          const res = await fetch(`${this.apiBase}/still`, { method: "POST", body: form, signal: ac.signal });
          if (res.ok) {
            this.stills.set(key, URL.createObjectURL(await res.blob()));
            this.timings.set(key, { ...this.timings.get(key), stillMs: +(performance.now() - t0).toFixed(0) });
            this.emit();
          }
        } catch {
          // A missing still is not a failure worth reporting: the source is
          // still on screen and the proxy is still coming.
        }
      }

      // A still is cheap enough to finish; a proxy is not. If the visitor has
      // moved on, stop here — the still is cached either way.
      if (!this.current(key)) return;

      const t1 = performance.now();
      const form = new FormData();
      form.append("file", blob, "source.mp4");
      form.append("preset", preset);
      form.append("max_seconds", String(this.proxy.maxSeconds));
      this.appendFraming(form, alter);

      const submit = await fetch(`${this.apiBase}/process`, { method: "POST", body: form, signal: ac.signal });
      if (!submit.ok) throw new Error("the render could not be started");
      const { job_id: job } = (await submit.json()) as { job_id: string };

      const t0 = Date.now();
      for (;;) {
        if (Date.now() - t0 > 120_000) throw new Error("the render took too long");
        const res = await fetch(`${this.apiBase}/progress/${job}`);
        if (!res.ok) throw new Error("lost contact with the render");
        const p = (await res.json()) as {
          phase: string; status: string; frame?: number; total_frames?: number;
        };
        if (p.status === "error") throw new Error("the render failed");
        if (!this.current(key)) {
          // Overtaken. Give the server its disk back and leave quietly; the
          // partial state is discarded so no readout survives for a value the
          // visitor has already moved past.
          void fetch(`${this.apiBase}/cleanup/${job}`, { method: "DELETE" }).catch(() => {});
          this.states.delete(key);
          return;
        }
        const held = this.states.get(key) ?? {};
        this.states.set(key, { ...held, phase: "source", frame: p.frame, totalFrames: p.total_frames });
        this.emit();
        if (p.phase === "done") break;
        await new Promise((r) => setTimeout(r, 180));
      }

      const file = await fetch(`${this.apiBase}/download/${job}`);
      if (!file.ok) throw new Error("the render finished but could not be fetched");
      this.proxies.set(key, URL.createObjectURL(await file.blob()));
      this.states.delete(key);
      this.timings.set(key, { ...this.timings.get(key), proxyMs: +(performance.now() - t1).toFixed(0) });
      // The server copy has done its job; the proxy now lives in the browser.
      void fetch(`${this.apiBase}/cleanup/${job}`, { method: "DELETE" }).catch(() => {});
    } catch (err) {
      // An abandoned request is not a failure and must not be shown as one.
      if (ac.signal.aborted || !this.current(key)) return;
      // Keep whatever has already arrived; only the missing stage failed.
      this.states.set(key, {
        phase: this.stills.has(key) ? "still" : "failed",
        error: plainly(err),
      });
    } finally {
      this.running.delete(key);
      this.emit();
    }
  }

  timingFor(effect: EffectDefinition, alter: number) {
    return this.timings.get(keyFor(effect, alter));
  }

  get busy(): boolean {
    return this.running.size > 0;
  }
  get cached(): { stills: number; proxies: number } {
    return { stills: this.stills.size, proxies: this.proxies.size };
  }

  dispose(): void {
    for (const u of this.stills.values()) URL.revokeObjectURL(u);
    for (const u of this.proxies.values()) URL.revokeObjectURL(u);
    this.stills.clear();
    this.proxies.clear();
    this.states.clear();
    this.running.clear();
    this.listeners.clear();
  }
}
