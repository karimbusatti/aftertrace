import { Field, NO_OVERRIDE } from "./field";
import type { GridMetrics } from "./grid";
import { buildLookup, type Ramp } from "./ramp";
import type { Renderer } from "./renderer";

/**
 * A third renderer: the same field, drawn to a canvas.
 *
 * This exists because the trace-field perceptions could not produce a file.
 * They render characters into the DOM, which is the right medium for a live
 * interface and cannot be encoded. Rather than reimplement five effects a
 * second time — which would give us two versions of every measurement to keep
 * in agreement — this consumes exactly the same `Field`, `Ramp` and
 * `GridMetrics` the DOM renderer does, and only changes where the glyphs land.
 *
 *   same source, same field, same ramp, same timing, different output backend.
 *
 * MATCHING THE DOM IS THE WHOLE JOB
 * ---------------------------------
 * Three things have to agree or the two renderers drift apart:
 *
 * FONT. `ctx.font` cannot take a CSS custom property, and the grid's family is
 * `var(--font-mono), …`. The variable is resolved once against a real element
 * so the canvas asks for the same face the measurement was taken in — the ramp
 * was measured in IBM Plex Mono and a substituted face would shear it.
 *
 * ADVANCE. The DOM lays glyphs out under `white-space: pre` with letter-spacing
 * added after each character, and `cellW` was measured with that spacing
 * included. So a character's left edge is exactly `col * cellW`. Drawing glyph
 * by glyph at that x reproduces it and sidesteps `ctx.letterSpacing`, which is
 * not available everywhere and would be a second thing to keep in agreement.
 *
 * BASELINE. A DOM line box of height `cellH` centres the font's content box
 * inside itself — half-leading above and below — and the baseline sits one
 * ascent below the top of that content box. The same offset is computed here
 * from the font's own metrics rather than guessed.
 *
 * WHAT STILL DIFFERS, AND ALWAYS WILL
 * -----------------------------------
 * Text antialiasing. The browser may use subpixel antialiasing for DOM text on
 * an opaque background; canvas text is greyscale-antialiased. At these sizes
 * that is a fraction of a pixel of colour fringing on glyph edges, invisible in
 * a monochrome field and gone entirely once a frame is encoded. It is measured
 * rather than assumed — see /trace-lab/parity.
 */
export class CanvasTraceRenderer implements Renderer {
  readonly id = "canvas";
  writes = 0;

  private host: HTMLElement | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private grid: GridMetrics | null = null;

  private lookup: string[] = [];
  private lookupKey = "";
  private baseline = 0;
  private cells: string[] = [];
  private font = "";
  private colour = "#f0f0ec";
  private dpr = 1;

  /**
   * Device pixel ratio to render at.
   *
   * Left open because export wants a fixed, deterministic scale rather than
   * whatever display the encode happens to run on.
   */
  constructor(private scale?: number, private background?: string) {}

  mount(host: HTMLElement, grid: GridMetrics): void {
    this.host = host;
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    canvas.style.display = "block";
    host.appendChild(canvas);
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.resize(grid);
  }

  /** Resolve `var(--font-mono), …` into something ctx.font will accept. */
  private resolveFont(grid: GridMetrics): void {
    const host = this.host;
    if (!host) return;
    const probe = document.createElement("span");
    probe.style.cssText = `position:absolute;visibility:hidden;font-family:${grid.fontFamily}`;
    host.appendChild(probe);
    const family = getComputedStyle(probe).fontFamily || "monospace";
    probe.remove();
    this.font = `${grid.fontSize * this.dpr}px ${family}`;
    // The DOM renderer inherits the host's colour; so does this.
    this.colour = getComputedStyle(host).color || "#f0f0ec";
  }

  resize(grid: GridMetrics): void {
    const { canvas, ctx } = this;
    if (!canvas || !ctx) return;
    this.grid = grid;
    this.dpr = this.scale ?? (typeof devicePixelRatio === "number" ? devicePixelRatio : 1);

    // The backing store is rounded UP TO AN EVEN number of device pixels.
    //
    // This is not superstition, it is the measured difference between exact
    // parity and none. The grid's width is `cols` times a fractional advance,
    // so it is rarely a whole number of device pixels. Across eleven test
    // cases the two renderers agreed to the pixel — MAD 0.000, correlation
    // 1.0000 — in every case where the backing width came out even (778), and
    // differed by 8 to 22 percent of ink, growing left to right, in every case
    // where it came out odd (853, 2159). An odd-width layer cannot be
    // composited onto the device grid without resampling, and resampling a
    // field of hairline glyphs is exactly the thing that shows.
    //
    // Half a device pixel of unused canvas is the entire cost.
    const w = Math.max(2, Math.ceil(grid.width * this.dpr / 2) * 2);
    const h = Math.max(2, Math.ceil(grid.height * this.dpr / 2) * 2);
    canvas.width = w;
    canvas.height = h;
    canvas.style.width = `${w / this.dpr}px`;
    canvas.style.height = `${h / this.dpr}px`;

    this.resolveFont(grid);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.font = this.font;
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    this.baseline = this.measureBaseline(grid);
    this.cells = new Array(grid.cols).fill(" ");
    // Letter-spacing is part of the measured advance, so the canvas shaper
    // must apply it too when the grid uses any.
    const withSpacing = ctx as CanvasRenderingContext2D & { letterSpacing?: string };
    if ("letterSpacing" in withSpacing) withSpacing.letterSpacing = `${grid.letterSpacing * this.dpr}px`;
  }

  /**
   * Where the DOM puts the baseline, measured rather than derived.
   *
   * The first version computed half-leading plus an ascent from the canvas
   * font metrics. That is the right formula and it still landed half a CSS
   * pixel out at some cell sizes, because the browser's line box uses the
   * font's own vertical metrics and rounds them its own way. Measuring beats
   * modelling: a zero-height inline element aligned to the baseline reports
   * exactly where the browser has put it, in a line box built with the same
   * font, size and line-height the field uses.
   */
  private measureBaseline(grid: GridMetrics): number {
    const host = this.host;
    if (!host) return grid.cellH * 0.75;
    const line = document.createElement("div");
    line.style.cssText = [
      "position:absolute", "visibility:hidden", "white-space:pre",
      `font-family:${grid.fontFamily}`,
      `font-size:${grid.fontSize}px`,
      `line-height:${grid.cellH}px`,
      `letter-spacing:${grid.letterSpacing}px`,
      "font-variant-ligatures:none", "font-kerning:none", "margin:0", "padding:0",
    ].join(";");
    const marker = document.createElement("span");
    marker.style.cssText =
      "display:inline-block;width:0;height:0;vertical-align:baseline";
    line.append(document.createTextNode("0"), marker);
    host.appendChild(line);
    const top = line.getBoundingClientRect().top;
    const baseline = marker.getBoundingClientRect().top - top;
    line.remove();
    return Number.isFinite(baseline) && baseline > 0 ? baseline : grid.cellH * 0.75;
  }

  render(field: Field, ramp: Ramp, gamma = 1): void {
    const { ctx, grid } = this;
    if (!ctx || !grid) return;

    const key = `${ramp.id}|${gamma}`;
    if (key !== this.lookupKey) {
      this.lookup = buildLookup(ramp, gamma);
      this.lookupKey = key;
    }

    // Preview leaves the ground transparent so a stack of layers can show
    // through. Export must be given a colour: an encoder has no notion of
    // alpha and would otherwise be handed undefined pixels.
    const W = grid.width * this.dpr;
    const H = grid.height * this.dpr;
    if (this.background) {
      ctx.fillStyle = this.background;
      ctx.fillRect(0, 0, W, H);
    } else {
      ctx.clearRect(0, 0, W, H);
    }
    ctx.font = this.font;
    ctx.fillStyle = this.colour;

    const { cols, rows, history, override } = field;
    const { cellH } = grid;
    const lookup = this.lookup;
    const base = this.baseline;
    const cells = this.cells;
    let drawn = 0;

    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      let last = -1;
      for (let c = 0; c < cols; c++) {
        const i = off + c;
        const ov = override[i];
        const ch = ov === NO_OVERRIDE
          ? lookup[(history[i] * 255) | 0]
          : String.fromCharCode(ov);
        cells[c] = ch;
        if (ch !== " " && ch !== "\u00a0") last = c;
      }
      if (last < 0) continue;   // an empty row costs nothing
      // ONE fillText PER ROW, not per glyph.
      //
      // Drawing glyph by glyph at `col * cellW` looked right and was not: the
      // browser accumulates each character's advance in its own precision,
      // while a multiplication accumulates the rounding in `cellW` instead.
      // Under about 72 columns the two agreed to the pixel; at 79 and at the
      // 255 of an export they drifted, which showed up as a soft difference
      // across the whole frame that no offset could remove. Handing the canvas
      // the same run of text the DOM lays out makes the same shaper do the
      // same accumulation — and it is an order of magnitude fewer draw calls.
      ctx.fillText(cells.slice(0, last + 1).join(""), 0, (r * cellH + base) * this.dpr);
      drawn++;
    }
    this.writes = drawn;
  }

  /** The canvas itself, for capture. */
  getCanvas(): HTMLCanvasElement | null {
    return this.canvas;
  }

  destroy(): void {
    this.canvas?.remove();
    this.canvas = null;
    this.ctx = null;
    this.host = null;
    this.grid = null;
  }
}
