import type { EffectDefinition } from "./types";

/**
 * PROGRESSIVE PREVIEW for effects with no browser renderer.
 *
 * Three of the provisional eight run in the Python pipeline and cannot draw a
 * frame in the browser at all. The visitor must still always be looking at
 * their own footage, so the answer is neither to hide those effects nor to
 * block on rendering them: it is to improve what is on screen in stages, and
 * to be honest at every stage about which one it is.
 *
 *   SOURCE     immediately, and always. The untreated frame from their own
 *              clip. Never a checkerboard, never canned footage, never a card.
 *   RENDERING  a proxy has been asked for. The clip keeps playing untreated
 *              while it is made, and the only thing that changes is one line
 *              of monospace OUTSIDE the image reporting the real frame count.
 *   READY      the proxy arrives and replaces the source on a HARD CUT.
 *
 * ONE AT A TIME
 * A proxy is requested only for the effect the visitor is actually looking at.
 * Rendering all of them on upload would be three renders nobody asked for, and
 * on a phone that is three renders of contention for one decoder.
 *
 * ON SWIPING AWAY
 * The backend has no cancel route, so an in-flight render is left to finish
 * and its result is cached rather than abandoned. That is the cheaper of the
 * two mistakes: the work is already paid for, and coming back to that effect
 * is then instant. Adding cancellation would need a route that does not exist,
 * and is worth doing only if proxies start costing real money.
 *
 * CACHE KEY
 * upload, effect, alter value, and proxy settings. Changing the alter control
 * genuinely changes the render, so it genuinely invalidates the proxy.
 */

export type PreviewPhase = "source" | "rendering" | "ready" | "failed";

export interface PreviewState {
  phase: PreviewPhase;
  /** Object URL of the proxy, once there is one. */
  url?: string;
  /** Real counters from the pipeline. Never estimated, never invented. */
  frame?: number;
  totalFrames?: number;
  /** Why it failed, in the user's language. */
  error?: string;
}

export interface ProxySettings {
  maxEdge: number;
  maxSeconds: number;
}

export const DEFAULT_PROXY: ProxySettings = { maxEdge: 360, maxSeconds: 2.5 };

const IDLE: PreviewState = { phase: "source" };

function keyFor(effect: EffectDefinition, alter: number, p: ProxySettings): string {
  return `${effect.id}|${alter}|${p.maxEdge}x${p.maxSeconds}`;
}

export class PreviewStore {
  private cache = new Map<string, string>();
  private states = new Map<string, PreviewState>();
  private inFlight: string | null = null;
  private listeners = new Set<() => void>();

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
    const key = keyFor(effect, alter, this.proxy);
    const url = this.cache.get(key);
    if (url) return { phase: "ready", url };
    return this.states.get(key) ?? IDLE;
  }

  /**
   * Ask for a proxy of the effect currently being looked at.
   *
   * Safe to call on every focus change: a cached result returns immediately,
   * and a render already running for another effect is left alone rather than
   * queued behind this one.
   */
  async focus(effect: EffectDefinition, alter: number): Promise<void> {
    if (effect.preview.kind !== "server") return;
    const key = keyFor(effect, alter, this.proxy);
    if (this.cache.has(key)) return;
    if (this.inFlight) return;

    // Awaited, not read. The upload may still be arriving when the first
    // perception is focused, and a synchronous read would find nothing, bail,
    // and never be asked again — the screen would sit on the untreated source
    // for ever with no error to explain it.
    this.inFlight = key;
    this.states.set(key, { phase: "rendering" });
    this.emit();
    const blob = await this.source();
    if (!blob) {
      this.states.set(key, { phase: "failed", error: "the clip is not available yet" });
      this.inFlight = null;
      this.emit();
      return;
    }
    this.states.set(key, { phase: "rendering" });
    this.emit();

    try {
      const form = new FormData();
      form.append("file", blob, "source.mp4");
      form.append("preset", effect.preview.presetId);
      form.append("max_edge", String(this.proxy.maxEdge));
      form.append("max_seconds", String(this.proxy.maxSeconds));

      const submit = await fetch(`${this.apiBase}/process`, { method: "POST", body: form });
      if (!submit.ok) throw new Error(`the render could not be started (${submit.status})`);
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
        this.states.set(key, {
          phase: "rendering", frame: p.frame, totalFrames: p.total_frames,
        });
        this.emit();
        if (p.phase === "done") break;
        await new Promise((r) => setTimeout(r, 200));
      }

      const file = await fetch(`${this.apiBase}/download/${job}`);
      if (!file.ok) throw new Error("the render finished but could not be fetched");
      const url = URL.createObjectURL(await file.blob());
      this.cache.set(key, url);
      this.states.delete(key);
      // The server copy has done its job; the proxy now lives in the browser.
      void fetch(`${this.apiBase}/cleanup/${job}`, { method: "DELETE" }).catch(() => {});
    } catch (err) {
      this.states.set(key, {
        phase: "failed",
        error: err instanceof Error ? err.message : "the render failed",
      });
    } finally {
      this.inFlight = null;
      this.emit();
    }
  }

  /** Whether a render is running, for the bench readout only. */
  get busy(): boolean {
    return this.inFlight !== null;
  }

  get cached(): number {
    return this.cache.size;
  }

  dispose(): void {
    for (const url of this.cache.values()) URL.revokeObjectURL(url);
    this.cache.clear();
    this.states.clear();
    this.listeners.clear();
  }
}
