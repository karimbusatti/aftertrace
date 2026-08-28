/**
 * tracefield — ported from the Aftertrace codebase (lib/tracefield) to a plain
 * browser ES module. Types stripped; behaviour, tuning and comments preserved
 * where they carry the reasoning.
 *
 * Intensity is not brightness. Intensity is EVIDENCE — how strongly, and for
 * how long, the machine held something at that cell.
 */

export const BLANK = " ";
export const NO_OVERRIDE = -1;

/* ---------------------------------------------------------------- ramps ---- */

export const TRACE_RAMP = {
  id: "trace",
  glyphs: [BLANK, "·", ".", ":", ";", "-", "|", "/", "\\", "+", "<", ">", "[", "]", "0"],
};
export const TRACE_RAMP_SHORT = {
  id: "trace-short",
  glyphs: [BLANK, "·", ":", "-", "|", "+", ">", "[", "0"],
};
export const TRACE_RAMP_EDGE = {
  id: "trace-edge",
  glyphs: [BLANK, "·", ".", ":", "-", "|", "/", "\\", "+", "[", "]"],
};
/** Measured for even ink coverage in IBM Plex Mono. Photographic tone. */
export const MEDIA_RAMP = {
  id: "media",
  glyphs: [BLANK, ".", "'", ":", ";", "!", "|", ">", "v", "?",
    "n", "1", "V", "P", "E", "D", "R", "M", "W"],
};
export const MEDIA_RAMP_SHORT = {
  id: "media-short",
  glyphs: [BLANK, ".", ":", ";", "|", "v", "i", "1", "9", "K", "8", "W"],
};
/** Residue: only the faintest marks survive. */
export const RESIDUE_RAMP = {
  id: "residue",
  glyphs: [BLANK, "·", "·", ".", ".", ":", ";", "'"],
};

export const RAMPS = {
  media: MEDIA_RAMP,
  "media-short": MEDIA_RAMP_SHORT,
  trace: TRACE_RAMP,
  "trace-short": TRACE_RAMP_SHORT,
  "trace-edge": TRACE_RAMP_EDGE,
  residue: RESIDUE_RAMP,
};

export function buildLookup(ramp, gamma = 1) {
  const table = new Array(256);
  const last = ramp.glyphs.length - 1;
  for (let i = 0; i < 256; i++) {
    const v = gamma === 1 ? i / 255 : Math.pow(i / 255, gamma);
    table[i] = ramp.glyphs[Math.min(last, Math.round(v * last))];
  }
  return table;
}

/* ----------------------------------------------------------------- grid ---- */

export const DEFAULT_GRID = {
  fontFamily: '"IBM Plex Mono", ui-monospace, monospace',
  fontSize: 13,
  lineHeight: 17,
  letterSpacing: 0,
  maxCells: 7000,
};

const advanceCache = new Map();

export function measureCellWidth(opts) {
  const key = `${opts.fontFamily}|${opts.fontSize}|${opts.letterSpacing}`;
  const cached = advanceCache.get(key);
  if (cached !== undefined) return cached;
  const probe = document.createElement("span");
  probe.style.cssText = [
    "position:absolute", "visibility:hidden", "white-space:pre", "pointer-events:none",
    `font-family:${opts.fontFamily}`, `font-size:${opts.fontSize}px`,
    `letter-spacing:${opts.letterSpacing}px`,
  ].join(";");
  probe.textContent = "0".repeat(100);
  document.body.appendChild(probe);
  const w = probe.getBoundingClientRect().width / 100;
  probe.remove();
  if (!w || !isFinite(w)) return opts.fontSize * 0.6;
  advanceCache.set(key, w);
  return w;
}

export function invalidateGridCache() { advanceCache.clear(); }

export function measureGrid(width, height, opts = DEFAULT_GRID) {
  const cellW = measureCellWidth(opts);
  const cellH = opts.lineHeight;
  let cols = Math.max(1, Math.floor(width / cellW));
  let rows = Math.max(1, Math.floor(height / cellH));
  if (cols * rows > opts.maxCells) rows = Math.max(1, Math.floor(opts.maxCells / cols));
  return {
    cols, rows, cellW, cellH,
    width: cols * cellW, height: rows * cellH,
    fontFamily: opts.fontFamily, fontSize: opts.fontSize, letterSpacing: opts.letterSpacing,
  };
}

/* ---------------------------------------------------------------- field ---- */

export class Field {
  constructor(cols, rows) {
    this.cols = cols; this.rows = rows;
    this.size = cols * rows;
    this.current = new Float32Array(this.size);
    this.history = new Float32Array(this.size);
    this.override = new Int16Array(this.size).fill(NO_OVERRIDE);
    this.appearance = new Float32Array(this.size);
    this.mask = new Float32Array(this.size);
    this.scratch = new Float32Array(this.size);
  }
  beginFrame() {
    this.current.fill(0); this.appearance.fill(0);
    this.mask.fill(0); this.override.fill(NO_OVERRIDE);
  }
  clearHistory() { this.history.fill(0); }
  max(col, row, value) {
    if (col < 0 || row < 0 || col >= this.cols || row >= this.rows) return;
    const i = row * this.cols + col;
    if (value > this.current[i]) this.current[i] = value > 1 ? 1 : value;
  }
  setOverride(col, row, char) {
    if (col < 0 || row < 0 || col >= this.cols || row >= this.rows) return;
    this.override[row * this.cols + col] = char.charCodeAt(0);
  }
  /**
   * history = max(current, history * decay) — time is the only thing that removes.
   *
   * `cutoff` is what makes removal actually complete. Exponential decay only
   * approaches zero, so without it every cell a subject has ever crossed keeps
   * a faint mark forever: on a moving source the field fills with the union of
   * every frame in the window and reads as a solid slab rather than a trace.
   * Below the cutoff the machine has forgotten, so the cell is cleared.
   */
  commit(decayPerFrame, diffusion = 0, cutoff = 0.06) {
    const { current, history, size } = this;
    for (let i = 0; i < size; i++) {
      const faded = history[i] * decayPerFrame;
      const cur = current[i];
      const v = cur > faded ? cur : faded;
      history[i] = v < cutoff ? 0 : v;
    }
    if (diffusion > 0) this.diffuse(diffusion);
  }
  /** Memory loses its detail before it loses its mass. Observation stays crisp. */
  diffuse(amount) {
    const { history, current, scratch, cols, rows } = this;
    scratch.set(history);
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const i = off + c;
        const h = scratch[i];
        if (h <= 0.0005) continue;
        const l = c > 0 ? scratch[i - 1] : h;
        const rt = c < cols - 1 ? scratch[i + 1] : h;
        const u = r > 0 ? scratch[i - cols] : h;
        const d = r < rows - 1 ? scratch[i + cols] : h;
        const mean = (l + rt + u + d) * 0.25;
        const w = amount * (1 - current[i]);
        history[i] = h + (mean - h) * (w > 0 ? w : 0);
      }
    }
  }
}

export function decayForHalfLife(halfLifeMs, frameMs) {
  if (halfLifeMs <= 0) return 0;
  return Math.pow(0.5, frameMs / halfLifeMs);
}

/* ------------------------------------------------------------- renderer ---- */

function applyTextStyle(el, grid) {
  el.style.whiteSpace = "pre";
  el.style.fontFamily = grid.fontFamily;
  el.style.fontSize = grid.fontSize + "px";
  el.style.letterSpacing = grid.letterSpacing + "px";
  el.style.lineHeight = grid.cellH + "px";
  el.style.fontVariantLigatures = "none";
  el.style.fontKerning = "none";
  el.style.margin = "0";
  el.style.userSelect = "none";
  el.style.tabSize = "1";
}

/** One stable child per row; untouched rows are skipped. */
export class RowRenderer {
  constructor() { this.host = null; this.rows = []; this.prev = []; this.cells = []; this.lookup = []; this.lookupKey = ""; this.writes = 0; }
  mount(host, grid) { this.host = host; this.resize(grid); }
  resize(grid) {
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
      line.style.height = grid.cellH + "px";
      const text = document.createTextNode("");
      line.appendChild(text);
      wrap.appendChild(line);
      this.rows.push(text);
    }
    host.appendChild(wrap);
  }
  render(field, ramp, gamma = 1) {
    if (!this.host) return;
    const key = ramp.id + "|" + gamma;
    if (key !== this.lookupKey) { this.lookup = buildLookup(ramp, gamma); this.lookupKey = key; }
    const { cols, rows, history, override } = field;
    const lookup = this.lookup, cells = this.cells;
    let writes = 0;
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const i = off + c;
        const ov = override[i];
        cells[c] = ov === NO_OVERRIDE ? lookup[(history[i] * 255) | 0] : String.fromCharCode(ov);
      }
      const line = cells.join("");
      if (line !== this.prev[r]) { this.rows[r].nodeValue = line; this.prev[r] = line; writes++; }
    }
    this.writes = writes;
  }
  destroy() { if (this.host) this.host.textContent = ""; this.host = null; this.rows = []; }
}

/* -------------------------------------------------------------- helpers ---- */

function isReady(src) {
  if (src instanceof HTMLVideoElement) return src.readyState >= 2 && src.videoWidth > 0;
  if (src instanceof HTMLImageElement) return src.complete && src.naturalWidth > 0;
  return true;
}
function sizeOf(src) {
  if (src instanceof HTMLVideoElement) return { w: src.videoWidth, h: src.videoHeight };
  if (src instanceof HTMLImageElement) return { w: src.naturalWidth, h: src.naturalHeight };
  return { w: src.width, h: src.height };
}
/**
 * Aspect-correct placement. Cells are ~1:1.9, so the drawing surface is
 * anisotropic — correcting here is what stops every figure coming out squat.
 * `zoom` scales the drawn image about a normalised focus point, which is how
 * a composition crops into a frame rather than always showing it centred.
 */
function place(cols, rows, sw, sh, cellAspect, fit, zoom, fx, fy) {
  const srcAspect = sw / sh;
  const dstAspect = (cols * cellAspect) / rows;
  const fill = fit === "cover";
  let dw, dh;
  if ((srcAspect > dstAspect) === fill) { dh = rows; dw = (rows * srcAspect) / cellAspect; }
  else { dw = cols; dh = (cols * cellAspect) / srcAspect; }
  dw *= zoom; dh *= zoom;
  const dx = (cols - dw) * fx;
  const dy = (rows - dh) * fy;
  return { dx, dy, dw, dh };
}

/* --------------------------------------------------------- media source ---- */

/**
 * Turn a moving image into evidence. `floor` discards rather than dims — that
 * is what empties the background instead of filling it with faint marks, and
 * it is the difference between a composition and an ASCII converter.
 */
export class MediaSource {
  constructor(id, src, opts = {}) {
    this.id = id; this.enabled = true; this.provider = src;
    this.o = {
      edgeBoost: opts.edgeBoost ?? 0.35, gamma: opts.gamma ?? 1.35,
      floor: opts.floor ?? 0.16, gain: opts.gain ?? 1, invert: opts.invert ?? false,
      fit: opts.fit ?? "cover", zoom: opts.zoom ?? 1, fx: opts.fx ?? 0.5, fy: opts.fy ?? 0.5,
    };
    this.canvas = null; this.ctx = null; this.lum = new Float32Array(0); this.w = 0; this.h = 0;
  }
  configure(o) { Object.assign(this.o, o); }
  resolve() { const s = typeof this.provider === "function" ? this.provider() : this.provider; return s ?? null; }
  ensure(cols, rows) {
    if (this.canvas && this.w === cols && this.h === rows) return true;
    this.canvas = this.canvas ?? document.createElement("canvas");
    this.canvas.width = cols; this.canvas.height = rows;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    if (!this.ctx) return false;
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = "high";
    this.lum = new Float32Array(cols * rows);
    this.w = cols; this.h = rows;
    return true;
  }
  write(field, ctx) {
    if (!this.enabled) return;
    const src = this.resolve();
    if (!src || !isReady(src)) return;
    const { cols, rows } = field;
    if (!this.ensure(cols, rows) || !this.ctx) return;
    const { w: sw, h: sh } = sizeOf(src);
    if (!sw || !sh) return;
    const cellAspect = ctx.grid.cellW / ctx.grid.cellH;
    const { dx, dy, dw, dh } = place(cols, rows, sw, sh, cellAspect, this.o.fit, this.o.zoom, this.o.fx, this.o.fy);
    this.ctx.clearRect(0, 0, cols, rows);
    try { this.ctx.drawImage(src, dx, dy, dw, dh); } catch { return; }
    const data = this.ctx.getImageData(0, 0, cols, rows).data;
    const lum = this.lum, inv = this.o.invert;
    for (let i = 0, p = 0; i < lum.length; i++, p += 4) {
      const v = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
      lum[i] = inv ? 1 - v / 255 : v / 255;
    }
    const { edgeBoost, gamma, floor, gain } = this.o;
    const toneWeight = 1 - edgeBoost;
    for (let r = 0; r < rows; r++) {
      const rowOff = r * cols;
      for (let c = 0; c < cols; c++) {
        const i = rowOff + c;
        const tone = lum[i];
        let value = tone * toneWeight;
        if (edgeBoost > 0) {
          const l = c > 0 ? lum[i - 1] : tone;
          const rr = c < cols - 1 ? lum[i + 1] : tone;
          const u = r > 0 ? lum[i - cols] : tone;
          const d = r < rows - 1 ? lum[i + cols] : tone;
          const gx = rr - l, gy = d - u;
          value += Math.min(1, Math.sqrt(gx * gx + gy * gy) * 2.2) * edgeBoost;
        }
        value = Math.pow(Math.min(1, value), gamma) * gain;
        if (value < floor) continue;
        field.max(c, r, Math.min(1, value));
      }
    }
  }
  dispose() { this.canvas = null; this.ctx = null; this.lum = new Float32Array(0); this.w = this.h = 0; }
}

/* ------------------------------------------------------ portrait source ---- */

const HIST_BINS = 64;

/**
 * A person, preserved. Appearance (photographic tone) and mask (subject vs
 * ground) are computed separately, so isolation never costs facial mid-tone.
 * Glyphs are white on black, so ink is LIGHT: tone = L, not 1 - L.
 * Assumes a controlled plain backdrop; the ground is modelled per row from the
 * margins of the DRAWN image.
 */
export class PortraitSource {
  constructor(id, src, opts = {}) {
    this.id = id; this.enabled = true; this.provider = src;
    this.o = {
      polarity: opts.polarity ?? "positive", gamma: opts.gamma ?? 0.9,
      localContrast: opts.localContrast ?? 0.35, contrastRadius: opts.contrastRadius ?? 3,
      edgeBoost: opts.edgeBoost ?? 0, isolate: opts.isolate ?? true,
      autoLevels: opts.autoLevels ?? true, maskThreshold: opts.maskThreshold ?? 0.05,
      maskSoftness: opts.maskSoftness ?? 0.08, fillHoles: opts.fillHoles ?? true,
      subjectFloor: opts.subjectFloor ?? 0.1, gain: opts.gain ?? 1,
      fit: opts.fit ?? "contain", zoom: opts.zoom ?? 1, fx: opts.fx ?? 0.5, fy: opts.fy ?? 0.5,
    };
    this.canvas = null; this.ctx = null;
    this.lum = this.sat = this.blur = this.blurTmp = this.tone = this.maskBuf = this.bgRow = new Float32Array(0);
    this.inside = new Uint8Array(0);
    this.hist = new Int32Array(HIST_BINS);
    this.w = 0; this.h = 0;
  }
  configure(o) { Object.assign(this.o, o); }
  resolve() { const s = typeof this.provider === "function" ? this.provider() : this.provider; return s ?? null; }
  ensure(cols, rows) {
    if (this.canvas && this.w === cols && this.h === rows) return true;
    this.canvas = this.canvas ?? document.createElement("canvas");
    this.canvas.width = cols; this.canvas.height = rows;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    if (!this.ctx) return false;
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = "high";
    const n = cols * rows;
    this.lum = new Float32Array(n); this.sat = new Float32Array(n);
    this.inside = new Uint8Array(n); this.blur = new Float32Array(n);
    this.blurTmp = new Float32Array(n); this.tone = new Float32Array(n);
    this.maskBuf = new Float32Array(n); this.bgRow = new Float32Array(rows);
    this.w = cols; this.h = rows;
    return true;
  }
  boxBlur(cols, rows, R) {
    const { lum, blur, blurTmp } = this;
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const c0 = c - R < 0 ? 0 : c - R, c1 = c + R > cols - 1 ? cols - 1 : c + R;
        let s = 0;
        for (let cc = c0; cc <= c1; cc++) s += lum[off + cc];
        blurTmp[off + c] = s / (c1 - c0 + 1);
      }
    }
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) {
        const r0 = r - R < 0 ? 0 : r - R, r1 = r + R > rows - 1 ? rows - 1 : r + R;
        let s = 0;
        for (let rr = r0; rr <= r1; rr++) s += blurTmp[rr * cols + c];
        blur[r * cols + c] = s / (r1 - r0 + 1);
      }
    }
  }
  write(field, ctx) {
    if (!this.enabled) return;
    const src = this.resolve();
    if (!src || !isReady(src)) return;
    const { cols, rows } = field;
    if (!this.ensure(cols, rows) || !this.ctx) return;
    const { w: sw, h: sh } = sizeOf(src);
    if (!sw || !sh) return;

    const cellAspect = ctx.grid.cellW / ctx.grid.cellH;
    const { dx, dy, dw, dh } = place(cols, rows, sw, sh, cellAspect, this.o.fit, this.o.zoom, this.o.fx, this.o.fy);
    this.ctx.clearRect(0, 0, cols, rows);
    try { this.ctx.drawImage(src, dx, dy, dw, dh); } catch { return; }

    const x0 = Math.max(0, Math.ceil(dx)), x1 = Math.min(cols, Math.floor(dx + dw));
    const y0 = Math.max(0, Math.ceil(dy)), y1 = Math.min(rows, Math.floor(dy + dh));
    if (x1 - x0 < 2 || y1 - y0 < 2) return;

    const data = this.ctx.getImageData(0, 0, cols, rows).data;
    const { lum, sat, inside, blur, tone, maskBuf, bgRow, hist } = this;

    lum.fill(0); inside.fill(0);
    for (let r = y0; r < y1; r++) {
      const off = r * cols;
      for (let c = x0; c < x1; c++) {
        const i = off + c, p = i * 4;
        if (data[p + 3] < 8) continue;
        const R = data[p] / 255, G = data[p + 1] / 255, B = data[p + 2] / 255;
        lum[i] = 0.2126 * R + 0.7152 * G + 0.0722 * B;
        const mx = R > G ? (R > B ? R : B) : G > B ? G : B;
        const mn = R < G ? (R < B ? R : B) : G < B ? G : B;
        sat[i] = mx > 0 ? (mx - mn) / mx : 0;
        inside[i] = 1;
      }
    }

    const span = x1 - x0;
    const margin = Math.max(2, Math.floor(span * 0.06));
    const tmp = [];
    let lastGround = 0.5;
    for (let r = 0; r < rows; r++) {
      if (r < y0 || r >= y1) { bgRow[r] = lastGround; continue; }
      tmp.length = 0;
      const off = r * cols;
      for (let c = x0; c < x0 + margin && c < x1; c++) if (inside[off + c]) tmp.push(lum[off + c]);
      for (let c = Math.max(x0, x1 - margin); c < x1; c++) if (inside[off + c]) tmp.push(lum[off + c]);
      if (tmp.length === 0) { bgRow[r] = lastGround; continue; }
      tmp.sort((a, b) => a - b);
      lastGround = tmp[tmp.length >> 1];
      bgRow[r] = lastGround;
    }
    // Shoulders reach the frame sides; rows whose margins disagree with the
    // frame median are contaminated and take the median instead.
    tmp.length = 0;
    for (let r = y0; r < y1; r++) tmp.push(bgRow[r]);
    tmp.sort((a, b) => a - b);
    const globalGround = tmp[tmp.length >> 1] ?? 0.5;
    for (let r = y0; r < y1; r++) if (Math.abs(bgRow[r] - globalGround) > 0.16) bgRow[r] = globalGround;
    for (let r = y0; r < y1; r++) if (r < y0 + 1 || r >= y1 - 1) bgRow[r] = globalGround;

    const { polarity, gamma, localContrast, contrastRadius, edgeBoost, isolate,
      autoLevels, maskThreshold, maskSoftness, fillHoles, subjectFloor, gain } = this.o;

    if (localContrast > 0) this.boxBlur(cols, rows, Math.max(1, contrastRadius | 0));
    const positive = polarity === "positive";

    maskBuf.fill(0); tone.fill(0);
    for (let r = y0; r < y1; r++) {
      const off = r * cols, ground = bgRow[r];
      for (let c = x0; c < x1; c++) {
        const i = off + c;
        if (!inside[i]) continue;
        const L = lum[i];
        const d = Math.max(Math.abs(L - ground), sat[i] * 0.8);
        const m = (d - maskThreshold) / Math.max(1e-4, maskSoftness);
        maskBuf[i] = m < 0 ? 0 : m > 1 ? 1 : m;
        let t = positive ? L : 1 - L;
        if (localContrast > 0) {
          const detail = L - blur[i];
          t += (positive ? detail : -detail) * localContrast * 2.2;
        }
        if (edgeBoost > 0) {
          const l = c > x0 ? lum[i - 1] : L;
          const rr = c < x1 - 1 ? lum[i + 1] : L;
          const u = r > y0 ? lum[i - cols] : L;
          const dn = r < y1 - 1 ? lum[i + cols] : L;
          const gx = rr - l, gy = dn - u;
          t += Math.min(1, Math.sqrt(gx * gx + gy * gy) * 1.8) * edgeBoost;
        }
        tone[i] = t < 0 ? 0 : t > 1 ? 1 : t;
      }
    }

    if (isolate && fillHoles) {
      for (let r = y0; r < y1; r++) {
        const off = r * cols;
        let first = -1, last = -1;
        for (let c = x0; c < x1; c++) {
          if (maskBuf[off + c] > 0.55) { if (first < 0) first = c; last = c; }
        }
        if (first < 0 || last - first < 2) continue;
        for (let c = first; c <= last; c++) if (maskBuf[off + c] < 0.9) maskBuf[off + c] = 0.9;
      }
    }

    let lo = 0, hi = 1;
    if (autoLevels) {
      hist.fill(0);
      let n = 0;
      for (let r = y0; r < y1; r++) {
        const off = r * cols;
        for (let c = x0; c < x1; c++) {
          const i = off + c;
          if (!inside[i]) continue;
          if (isolate && maskBuf[i] <= 0.5) continue;
          hist[Math.min(HIST_BINS - 1, (tone[i] * HIST_BINS) | 0)]++;
          n++;
        }
      }
      if (n > 32) {
        const loCount = n * 0.02, hiCount = n * 0.98;
        let acc = 0, loBin = 0, hiBin = HIST_BINS - 1;
        for (let b = 0; b < HIST_BINS; b++) { acc += hist[b]; if (acc >= loCount) { loBin = b; break; } }
        acc = 0;
        for (let b = 0; b < HIST_BINS; b++) { acc += hist[b]; if (acc >= hiCount) { hiBin = b; break; } }
        lo = loBin / HIST_BINS; hi = (hiBin + 1) / HIST_BINS;
        if (hi - lo < 0.08) { lo = 0; hi = 1; }
      }
    }
    const invRange = 1 / Math.max(1e-4, hi - lo);

    for (let r = y0; r < y1; r++) {
      const off = r * cols;
      for (let c = x0; c < x1; c++) {
        const i = off + c;
        if (!inside[i]) continue;
        const m = maskBuf[i];
        if (isolate && m <= 0) continue;
        let t = (tone[i] - lo) * invRange;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        t = Math.pow(t, gamma) * gain;
        if (isolate) { t = subjectFloor + t * (1 - subjectFloor); t *= m; }
        if (t <= 0.002) continue;
        const v = t > 1 ? 1 : t;
        field.appearance[i] = v;
        field.mask[i] = m;
        if (v > field.current[i]) field.current[i] = v;
      }
    }
  }
  dispose() {
    this.canvas = null; this.ctx = null;
    this.lum = this.sat = this.blur = this.blurTmp = this.tone = this.maskBuf = this.bgRow = new Float32Array(0);
    this.inside = new Uint8Array(0); this.w = this.h = 0;
  }
}

/* ---------------------------------------------------------- text source ---- */

/**
 * Words written into the same material as the imagery, as glyph overrides —
 * not floating above it in the DOM.
 */
export class TextSource {
  constructor(id, opts = {}) {
    this.id = id; this.enabled = true;
    this.o = { text: opts.text ?? "", col: opts.col ?? 0, row: opts.row ?? 0, align: opts.align ?? "left" };
  }
  configure(o) { Object.assign(this.o, o); }
  write(field) {
    if (!this.enabled) return;
    const { text, row, align } = this.o;
    let col = this.o.col;
    if (col < 0) col = field.cols + col;
    if (align === "right") col -= text.length;
    const r = row < 0 ? field.rows + row : row;
    for (let i = 0; i < text.length; i++) {
      if (text[i] === " ") continue;
      field.setOverride(col + i, r, text[i]);
    }
  }
  dispose() {}
}

/* ----------------------------------------------------------- compositor ---- */

export class Compositor {
  constructor(host, opts = {}) {
    this.host = host;
    this.gridOpts = { ...DEFAULT_GRID, ...(opts.grid || {}) };
    this.ramp = opts.ramp ?? TRACE_RAMP;
    this.gamma = opts.gamma ?? 1;
    this.historyMs = opts.historyMs ?? 0;
    this.historyDiffusion = opts.historyDiffusion ?? 0;
    this.historyCutoff = opts.historyCutoff ?? 0.06;
    this.maxFps = opts.maxFps ?? 30;
    this.sources = [];
    this.raf = 0; this.running = false; this.lastT = 0; this.startT = 0; this.budgetT = 0;
    const r = host.getBoundingClientRect();
    this.grid = measureGrid(r.width || 1, r.height || 1, this.gridOpts);
    this.field = new Field(this.grid.cols, this.grid.rows);
    this.renderer = new RowRenderer();
    this.renderer.mount(host, this.grid);
  }
  add(source) { this.sources.push(source); return this; }
  get(id) { return this.sources.find((s) => s.id === id); }
  getGrid() { return this.grid; }
  getField() { return this.field; }
  clearHistory() { this.field.clearHistory(); }
  step(nowMs) {
    const dt = this.lastT ? Math.min(0.1, (nowMs - this.lastT) / 1000) : 0.016;
    this.lastT = nowMs;
    const ctx = { grid: this.grid, time: (nowMs - this.startT) / 1000, dt };
    this.field.beginFrame();
    for (const s of this.sources) if (s.enabled !== false) s.write(this.field, ctx);
    if (this.historyMs > 0) {
      this.field.commit(decayForHalfLife(this.historyMs, dt * 1000), this.historyDiffusion, this.historyCutoff);
    } else {
      this.field.history.set(this.field.current);
    }
    this.renderer.render(this.field, this.ramp, this.gamma);
  }
  start() {
    if (this.running) return;
    this.running = true;
    this.startT = performance.now();
    this.lastT = 0;
    this.budgetT = 0;
    const budget = this.maxFps > 0 ? 1000 / this.maxFps : 0;

    // Paint one frame synchronously. requestAnimationFrame does not fire at
    // all in a hidden or inactive iframe, and without this the field would sit
    // blank until the tab took focus — a design has to be visible the moment
    // it is mounted.
    this.step(performance.now());
    this.stepped = performance.now();

    const loop = (now) => {
      if (!this.running) return;
      this.raf = requestAnimationFrame(loop);
      if (budget > 0) {
        // Gate on wall clock, not on lastT: lastT only advances inside step(),
        // so accumulating against it never reaches the budget and stalls.
        if (this.budgetT && now - this.budgetT < budget) return;
        this.budgetT = now;
      }
      this.stepped = now;
      this.step(now);
    };
    this.raf = requestAnimationFrame(loop);

    // Fallback clock for a starved rAF. Throttled hard by the browser in a
    // background tab, which is fine: it only has to keep the field from
    // looking broken, not keep it smooth.
    this.fallback = setInterval(() => {
      if (!this.running) return;
      const now = performance.now();
      if (now - this.stepped < Math.max(140, budget * 3)) return;
      this.stepped = now;
      this.step(now);
    }, Math.max(80, budget || 33));
  }
  stop() {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    if (this.fallback) clearInterval(this.fallback);
    this.fallback = 0;
  }
  destroy() {
    this.stop();
    for (const s of this.sources) s.dispose && s.dispose();
    this.sources = [];
    this.renderer.destroy();
  }
}
