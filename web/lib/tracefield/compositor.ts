import { Field, decayForHalfLife } from "./field";
import { DEFAULT_GRID, measureGrid, type GridMetrics, type GridOptions } from "./grid";
import { createRenderer, type Renderer } from "./renderer";
import { TRACE_RAMP, type Ramp } from "./ramp";
import type { Source, SourceContext } from "./sources/types";

/**
 * Owns the frame loop, the buffers and the render target.
 *
 * One instance per field. It allocates on construction and on resize, and
 * never inside the loop. React is not involved in a frame: the component
 * creates a Compositor, hands it a host element, and the compositor writes
 * characters into that element directly until it is destroyed.
 */

export interface CompositorOptions {
  grid?: Partial<GridOptions>;
  ramp?: Ramp;
  gamma?: number;
  /** Memory half-life in ms. 0 disables history entirely. */
  historyMs?: number;
  /**
   * 0..1 per frame. How fast unobserved memory loses fine detail, separately
   * from how fast it loses brightness. See `Field.diffuse`.
   */
  historyDiffusion?: number;
  /**
   * 0..1. Persistence below this is cut to nothing, and lone survivors with
   * fewer than two strong neighbours go too. Used to stop a fading trace from
   * fading as a rectangle. See `Field.erode`.
   */
  historyFloor?: number;
  renderer?: import("./renderer").RendererKind;
  rendererOptions?: import("./renderer").RendererOptions;
  /** Every step is a new decoded frame; see `SourceContext.fresh`. */
  driven?: boolean;
  /** Cap the loop. 0 runs at display rate. */
  maxFps?: number;
}

export class Compositor {
  private host: HTMLElement;
  private gridOpts: GridOptions;
  private grid: GridMetrics;
  private field: Field;
  private renderer: Renderer;
  private rendererOptions?: import("./renderer").RendererOptions;
  private driven = false;
  private sources: Source[] = [];

  private raf = 0;
  private running = false;
  private lastT = 0;
  private startT = 0;
  private accum = 0;

  ramp: Ramp;
  gamma: number;
  historyMs: number;
  historyDiffusion: number;
  historyFloor: number;
  maxFps: number;

  /** Rolling stats for the benchmark page. */
  readonly stats = { fps: 0, frameMs: 0, writes: 0, cells: 0, frames: 0 };
  private fpsWindow = 0;
  private fpsCount = 0;

  constructor(host: HTMLElement, opts: CompositorOptions = {}) {
    this.host = host;
    this.gridOpts = { ...DEFAULT_GRID, ...opts.grid };
    this.ramp = opts.ramp ?? TRACE_RAMP;
    this.gamma = opts.gamma ?? 1;
    this.historyMs = opts.historyMs ?? 0;
    this.historyDiffusion = opts.historyDiffusion ?? 0;
    this.historyFloor = opts.historyFloor ?? 0;
    this.maxFps = opts.maxFps ?? 0;

    const r = host.getBoundingClientRect();
    this.grid = measureGrid(r.width || 1, r.height || 1, this.gridOpts);
    this.field = new Field(this.grid.cols, this.grid.rows);
    this.stats.cells = this.field.size;

    this.driven = opts.driven === true;
    this.rendererOptions = opts.rendererOptions;
    this.renderer = createRenderer(opts.renderer ?? "row", this.rendererOptions);
    this.renderer.mount(host, this.grid);
  }

  add(source: Source): this {
    this.sources.push(source);
    return this;
  }

  remove(id: string): void {
    const i = this.sources.findIndex((s) => s.id === id);
    if (i >= 0) {
      this.sources[i].dispose?.();
      this.sources.splice(i, 1);
    }
  }

  get(id: string): Source | undefined {
    return this.sources.find((s) => s.id === id);
  }

  getGrid(): GridMetrics {
    return this.grid;
  }

  /** The element the field draws into — sources that listen for input need it. */
  getHost(): HTMLElement {
    return this.host;
  }

  getField(): Field {
    return this.field;
  }

  setRenderer(kind: import("./renderer").RendererKind): void {
    this.renderer.destroy();
    this.renderer = createRenderer(kind, this.rendererOptions);
    this.renderer.mount(this.host, this.grid);
    this.stats.frames = 0;
  }

  resize(): void {
    const r = this.host.getBoundingClientRect();
    const next = measureGrid(r.width || 1, r.height || 1, this.gridOpts);
    if (next.cols === this.grid.cols && next.rows === this.grid.rows) return;
    this.grid = next;
    this.field = new Field(next.cols, next.rows);
    this.stats.cells = this.field.size;
    this.renderer.resize(next);
  }

  /** Advance and draw one frame. Public so the lab can step deterministically. */
  step(nowMs: number): void {
    const dt = this.lastT ? Math.min(0.1, (nowMs - this.lastT) / 1000) : 0.016;
    this.lastT = nowMs;

    const t0 = performance.now();
    const ctx: SourceContext = {
      grid: this.grid,
      time: (nowMs - this.startT) / 1000,
      dt,
      fresh: this.driven || undefined,
    };

    this.field.beginFrame();
    for (const s of this.sources) {
      if (s.enabled !== false) s.write(this.field, ctx);
    }

    // With history disabled the current frame IS the output, so copy it
    // across rather than branching in the renderer's hot loop.
    if (this.historyMs > 0) {
      this.field.commit(
        decayForHalfLife(this.historyMs, dt * 1000),
        this.historyDiffusion,
        this.historyFloor
      );
    } else {
      this.field.history.set(this.field.current);
    }

    this.renderer.render(this.field, this.ramp, this.gamma);

    const frameMs = performance.now() - t0;
    this.stats.frameMs = this.stats.frameMs * 0.9 + frameMs * 0.1;
    this.stats.writes = this.renderer.writes;
    this.stats.frames++;

    this.fpsCount++;
    this.fpsWindow += dt;
    if (this.fpsWindow >= 0.5) {
      this.stats.fps = this.fpsCount / this.fpsWindow;
      this.fpsWindow = 0;
      this.fpsCount = 0;
    }
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.startT = performance.now();
    this.lastT = 0;
    this.accum = 0;

    const frameBudget = this.maxFps > 0 ? 1000 / this.maxFps : 0;
    // The cap needs its own clock.
    //
    // This previously accumulated against `lastT`, which is written only by
    // step(). step() runs only once the accumulator passes the budget, and the
    // accumulator advanced only when step() had run — so with any maxFps set,
    // `now - (this.lastT || now)` was always zero and the field rendered
    // nothing at all, permanently. Nothing in the app passed maxFps, so the
    // deadlock sat here unnoticed until a composition asked for 30fps.
    let prevFrame = 0;

    const loop = (now: number) => {
      if (!this.running) return;
      this.raf = requestAnimationFrame(loop);

      // Never burn frames on a hidden tab.
      if (typeof document !== "undefined" && document.hidden) return;

      if (frameBudget > 0) {
        this.accum += prevFrame ? now - prevFrame : frameBudget;
        prevFrame = now;
        if (this.accum < frameBudget) return;
        this.accum = 0;
      }
      this.step(now);
    };
    this.raf = requestAnimationFrame(loop);
  }

  stop(): void {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
  }

  destroy(): void {
    this.stop();
    for (const s of this.sources) s.dispose?.();
    this.sources = [];
    this.renderer.destroy();
  }
}
