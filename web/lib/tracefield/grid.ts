/**
 * The grid: a fixed physical grain, a variable number of cells.
 *
 * The cell size never scales with the viewport. A phone and a large display
 * show characters at the same physical size; the phone simply holds fewer of
 * them. Scaling the grain down would produce sub-pixel mush and destroy the
 * one quality this medium has — that every mark is a legible character.
 *
 * Cell WIDTH is measured from the actual font rather than assumed. A monospace
 * advance is not a clean fraction of the font size, it varies by family, and
 * letter-spacing adds to it. Guessing puts the last column a few pixels out and
 * the whole field shears. We measure once per (font, size, spacing) and cache.
 */

export interface GridMetrics {
  cols: number;
  rows: number;
  /** Measured advance width of one character, in CSS px. */
  cellW: number;
  /** Line box height, in CSS px. */
  cellH: number;
  /** Pixel size of the grid as laid out. */
  width: number;
  height: number;
  /**
   * The text style the measurement was taken with.
   *
   * The renderer MUST apply these. Measuring with one font and rendering with
   * another puts every column out by the difference — the field rendered in
   * the inherited sans body font while cellW had been measured in mono, and
   * the grid sheared.
   */
  fontFamily: string;
  fontSize: number;
  letterSpacing: number;
}

export interface GridOptions {
  fontFamily: string;
  fontSize: number;
  lineHeight: number;
  letterSpacing: number;
  /** Upper bound on cols*rows. Beyond this we stop adding cells. */
  maxCells: number;
}

/**
 * Chosen after visual and performance testing — see /trace-lab/benchmark.
 * ~9.1 x 17 gives a cell close to 1:1.87, dense enough to describe a body and
 * open enough that individual glyphs stay readable.
 */
export const DEFAULT_GRID: GridOptions = {
  fontFamily: "var(--font-mono), ui-monospace, monospace",
  fontSize: 13,
  lineHeight: 17,
  letterSpacing: 0.5,
  maxCells: 12000,
};

export const MOBILE_MAX_CELLS = 3000;

const advanceCache = new Map<string, number>();

/**
 * Measure one character's advance for a given text style.
 *
 * Uses a 100-character run so rounding error is divided by 100 rather than
 * being carried whole into every column.
 */
export function measureCellWidth(opts: GridOptions): number {
  const key = `${opts.fontFamily}|${opts.fontSize}|${opts.letterSpacing}`;
  const cached = advanceCache.get(key);
  if (cached !== undefined) return cached;

  if (typeof document === "undefined") return opts.fontSize * 0.6;

  const probe = document.createElement("span");
  probe.style.cssText = [
    "position:absolute",
    "visibility:hidden",
    "white-space:pre",
    "pointer-events:none",
    `font-family:${opts.fontFamily}`,
    `font-size:${opts.fontSize}px`,
    `letter-spacing:${opts.letterSpacing}px`,
  ].join(";");
  probe.textContent = "0".repeat(100);
  document.body.appendChild(probe);
  const w = probe.getBoundingClientRect().width / 100;
  probe.remove();

  // A zero here means the font has not loaded yet; fall back rather than
  // caching a broken value that would persist for the session.
  if (!w || !isFinite(w)) return opts.fontSize * 0.6;

  advanceCache.set(key, w);
  return w;
}

/** Drop cached advances — call when webfonts finish loading. */
export function invalidateGridCache(): void {
  advanceCache.clear();
}

export function measureGrid(
  width: number,
  height: number,
  opts: GridOptions = DEFAULT_GRID
): GridMetrics {
  const cellW = measureCellWidth(opts);
  const cellH = opts.lineHeight;

  let cols = Math.max(1, Math.floor(width / cellW));
  let rows = Math.max(1, Math.floor(height / cellH));

  // Respect the cell budget by trimming rows first: losing height reads as
  // cropping the field, whereas losing columns leaves a visible gutter.
  if (cols * rows > opts.maxCells) {
    rows = Math.max(1, Math.floor(opts.maxCells / cols));
  }

  return {
    cols, rows, cellW, cellH,
    width: cols * cellW,
    height: rows * cellH,
    fontFamily: opts.fontFamily,
    fontSize: opts.fontSize,
    letterSpacing: opts.letterSpacing,
  };
}

/** Grid cell under a viewport point, or null if outside. */
export function cellAt(
  grid: GridMetrics,
  x: number,
  y: number
): { col: number; row: number } | null {
  const col = Math.floor(x / grid.cellW);
  const row = Math.floor(y / grid.cellH);
  if (col < 0 || row < 0 || col >= grid.cols || row >= grid.rows) return null;
  return { col, row };
}
