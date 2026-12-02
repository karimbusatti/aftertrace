import { Field, NO_OVERRIDE } from "./field";
import type { GridMetrics } from "./grid";
import { buildLookup, type Ramp } from "./ramp";

/**
 * Two interchangeable text renderers, benchmarked against each other at
 * /trace-lab/benchmark. Both take the same field and produce the same glyphs;
 * they differ only in how they get characters into the document.
 *
 * Neither renderer touches React. The frame loop owns the DOM inside the host
 * element, and React owns only the host itself.
 */

export interface Renderer {
  readonly id: string;
  mount(host: HTMLElement, grid: GridMetrics): void;
  resize(grid: GridMetrics): void;
  render(field: Field, ramp: Ramp, gamma?: number): void;
  destroy(): void;
  /** Cheap counter: draw calls performed last frame. */
  readonly writes: number;
}

/**
 * Apply exactly the style the grid was measured with.
 *
 * Every value here must match `measureCellWidth`, or columns drift.
 */
function applyTextStyle(el: HTMLElement, grid: GridMetrics) {
  el.style.whiteSpace = "pre";
  el.style.fontFamily = grid.fontFamily;
  el.style.fontSize = `${grid.fontSize}px`;
  el.style.letterSpacing = `${grid.letterSpacing}px`;
  el.style.lineHeight = `${grid.cellH}px`;
  el.style.fontVariantLigatures = "none";
  el.style.fontKerning = "none";
  el.style.margin = "0";
  el.style.userSelect = "none";
  el.style.tabSize = "1";
}

/**
 * A — one preformatted node, one textContent write per frame.
 *
 * Simplest possible model: build the whole field as a single string with
 * newlines and hand it to the browser once.
 */
export class SinglePreRenderer implements Renderer {
  readonly id = "single-pre";
  writes = 0;

  private node: HTMLPreElement | null = null;
  private rowBuf: string[] = [];
  private cells: string[] = [];
  private lookup: string[] = [];
  private lookupKey = "";

  mount(host: HTMLElement, grid: GridMetrics): void {
    const pre = document.createElement("pre");
    applyTextStyle(pre, grid);
    pre.setAttribute("aria-hidden", "true");
    host.appendChild(pre);
    this.node = pre;
    this.resize(grid);
  }

  resize(grid: GridMetrics): void {
    if (this.node) applyTextStyle(this.node, grid);
    this.rowBuf = new Array(grid.rows).fill("");
    this.cells = new Array(grid.cols).fill(" ");
  }

  render(field: Field, ramp: Ramp, gamma = 1): void {
    if (!this.node) return;
    const key = `${ramp.id}|${gamma}`;
    if (key !== this.lookupKey) {
      this.lookup = buildLookup(ramp, gamma);
      this.lookupKey = key;
    }

    const { cols, rows, history, override } = field;
    const lookup = this.lookup;
    const cells = this.cells;
    const rowBuf = this.rowBuf;

    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const i = off + c;
        const ov = override[i];
        cells[c] = ov === NO_OVERRIDE
          ? lookup[(history[i] * 255) | 0]
          : String.fromCharCode(ov);
      }
      rowBuf[r] = cells.join("");
    }

    this.node.textContent = rowBuf.join("\n");
    this.writes = 1;
  }

  destroy(): void {
    this.node?.remove();
    this.node = null;
  }
}

/**
 * B — one stable child per row, updated only when that row changed.
 *
 * The child tree is built once and never rebuilt. Each frame we compare the
 * new row string with the last one written and skip untouched rows, which for
 * a sparse field is most of them.
 */
export class RowRenderer implements Renderer {
  readonly id = "row";
  writes = 0;

  private host: HTMLElement | null = null;
  private rows: Text[] = [];
  private prev: string[] = [];
  private cells: string[] = [];
  private lookup: string[] = [];
  private lookupKey = "";

  mount(host: HTMLElement, grid: GridMetrics): void {
    this.host = host;
    this.resize(grid);
  }

  resize(grid: GridMetrics): void {
    const host = this.host;
    if (!host) return;
    host.textContent = "";

    const wrap = document.createElement("div");
    applyTextStyle(wrap, grid);
    wrap.setAttribute("aria-hidden", "true");

    this.rows = [];
    this.prev = new Array(grid.rows).fill(" ");
    this.cells = new Array(grid.cols).fill(" ");

    for (let r = 0; r < grid.rows; r++) {
      const line = document.createElement("div");
      line.style.height = `${grid.cellH}px`;
      const text = document.createTextNode("");
      line.appendChild(text);
      wrap.appendChild(line);
      this.rows.push(text);
    }
    host.appendChild(wrap);
  }

  render(field: Field, ramp: Ramp, gamma = 1): void {
    if (!this.host) return;
    const key = `${ramp.id}|${gamma}`;
    if (key !== this.lookupKey) {
      this.lookup = buildLookup(ramp, gamma);
      this.lookupKey = key;
    }

    const { cols, rows, history, override } = field;
    const lookup = this.lookup;
    const cells = this.cells;
    let writes = 0;

    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const i = off + c;
        const ov = override[i];
        cells[c] = ov === NO_OVERRIDE
          ? lookup[(history[i] * 255) | 0]
          : String.fromCharCode(ov);
      }
      const line = cells.join("");
      if (line !== this.prev[r]) {
        this.rows[r].nodeValue = line;
        this.prev[r] = line;
        writes++;
      }
    }
    this.writes = writes;
  }

  destroy(): void {
    if (this.host) this.host.textContent = "";
    this.host = null;
    this.rows = [];
  }
}

export type RendererKind = "single-pre" | "row" | "canvas";

/**
 * What a renderer needs beyond the grid.
 *
 * Only the canvas renderer reads these, and only an export sets them: on
 * screen the device's own pixel ratio is the right answer, and the ground is
 * whatever the page is. An encoded file can afford neither.
 */
export interface RendererOptions {
  /** Fixed device scale. Omitted, the canvas follows `devicePixelRatio`. */
  scale?: number;
  /** Opaque ground. Omitted, the canvas keeps its transparent one. */
  background?: string;
}

export function createRenderer(kind: RendererKind, opts?: RendererOptions): Renderer {
  if (kind === "canvas") {
    // Imported lazily so the DOM renderers stay free of a canvas dependency
    // and nothing that only draws text pulls the export path into its bundle.
    const { CanvasTraceRenderer } = require("./renderer-canvas") as typeof import("./renderer-canvas");
    return new CanvasTraceRenderer(opts?.scale, opts?.background);
  }
  return kind === "row" ? new RowRenderer() : new SinglePreRenderer();
}
