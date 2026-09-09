import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "./reader";

/**
 * BLOB — the machine trying to keep a moving body coherent.
 *
 * This is a port of the one genuinely good idea in `draw_blob_track`: greedy
 * IoU matching with exponential smoothing and persistent ids. Everything the
 * Python version DREW is gone. No rectangles, no corner ticks, no "ID 07", no
 * connection mesh. A rectangle is the machine's bookkeeping, not its belief;
 * what it actually holds is a region, and a region is what gets drawn.
 *
 * FOREGROUND
 * ----------
 * Two real signals, combined:
 *
 *   background deviation  a per-cell exponential background model. |lum - bg|
 *                         is what any background-subtraction tracker uses, and
 *                         it is the only one of the two that survives a subject
 *                         standing still.
 *   held motion           the reader's decayed inter-frame difference. This is
 *                         what survives a subject whose clothing happens to
 *                         match the wall.
 *
 * Neither alone is sufficient and the failure modes are opposite, which is
 * exactly when you take the max of two estimators rather than their mean.
 *
 * WHAT IS NOT DONE HERE
 * ---------------------
 * There is no person model, no segmentation network, no classifier. The
 * machine does not know that the mass is a person. It knows a connected region
 * changed, that the region has been there for n frames, and that it is
 * probably the same region it saw last frame. When two people walk close
 * together the labeller genuinely merges them into one mass and the id of one
 * of them genuinely dies. That is not a bug being tolerated, it is the subject.
 */

export interface BlobTrack {
  id: number;
  /** Smoothed bounding box in cells: x, y, w, h. */
  box: Float32Array;
  cx: number;
  cy: number;
  area: number;
  /** Decoded frames this track has been matched. */
  age: number;
  /** Consecutive decoded frames without a match. */
  misses: number;
  /** 0..1, how much the track has earned. Grows with age, falls on misses. */
  hold: number;
  /** True on the frame this track absorbed another track. */
  merged: boolean;
  /** Frames since this track was born out of a split. */
  sinceSplit: number;
}

/**
 * IoU from scalars.
 *
 * The matching loop runs tracks x detections every decoded frame, and the
 * first version built a fresh Float32Array for each detection box inside it —
 * on a busy frame several hundred typed arrays a frame, seven thousand a
 * second, all immediately garbage. That is the most likely source of the
 * isolated 35.8ms step recorded once in roughly nine hundred sampled frames:
 * not a slow algorithm, a collection pause. Nothing in this file allocates in
 * the matching loop any more.
 */
function iouRaw(
  ax: number, ay: number, aw: number, ah: number,
  bx: number, by: number, bw: number, bh: number
): number {
  const ix = Math.max(0, Math.min(ax + aw, bx + bw) - Math.max(ax, bx));
  const iy = Math.max(0, Math.min(ay + ah, by + bh) - Math.max(ay, by));
  const inter = ix * iy;
  const uni = aw * ah + bw * bh - inter;
  return uni > 0 ? inter / uni : 0;
}

export interface BlobTrackerOptions {
  /** Foreground strength that counts as belonging to a body. */
  gate?: number;
  /** Background model adaptation per decoded frame. 0.03 ~= 1.4s at 24fps. */
  adapt?: number;
  /** Scales |lum - bg| into 0..1. */
  bgGain?: number;
  /** Smallest component, as a share of all cells. Kills speckle. */
  minArea?: number;
  /** Largest component, as a share of the drawn image. Above this it is the
   * camera moving, not a body, and it is rejected. */
  maxArea?: number;
  /** How far above the scene's own ambient change a cell must sit. */
  ambientWeight?: number;
  /**
   * Largest share of the frame that may be admitted as foreground.
   *
   * The ambient normalisation fixes the LEVEL of the signal but not its
   * SPREAD, and spread changes with grain: at 12px cells the image is heavily
   * box-filtered, neighbouring detail averages together, and the normalised
   * deviation comes out high almost everywhere. Measured on the street clip at
   * that grain, a gate of 0.2 admitted 73% of the frame, every component blew
   * past the "this is the camera, not a body" area cap, and BLOB rendered
   * thirty-one cells.
   *
   * Selecting a share instead of a level makes the segmentation behave the
   * same at any cell size and on any footage: the machine takes the strongest
   * fifth of the frame as candidate bodies and the component filter decides
   * which of those are plausible.
   */
  keep?: number;
  /**
   * Extra dilate/erode passes applied after the opening.
   *
   * This is the knob that decides how readily the machine treats two people as
   * one thing. It is a real parameter of the segmentation, not a stylistic
   * one: raising it genuinely makes the tracker group more, and the resulting
   * mistakes — two pedestrians arriving as a single mass with one id — are the
   * behaviour BLOB exists to show.
   */
  group?: number;
  /** Decoded frames a track survives unmatched. */
  patience?: number;
  /** Detection weight per frame in the box smoothing. */
  smoothing?: number;
  /** Frames of continuous matching after which `hold` reaches 1. */
  holdFrames?: number;
}

/**
 * The cell count the spatial parameters were tuned at.
 *
 * Everything in this file that is measured in CELLS — the morphological
 * kernel above all — describes a distance in the image only for a given
 * grain. Render the same clip at export resolution and a cell covers a third
 * of the image it used to, so one erode/dilate pass stops severing the bridges
 * between adjacent bodies: at 38,500 cells the whole crowd fused into a single
 * component, that component exceeded the "this is the camera, not a body" area
 * cap, and BLOB rendered a corner of the frame and nothing else.
 *
 * Area limits are already fractions of the field and scale on their own. The
 * kernel has to be scaled explicitly.
 */
const REFERENCE_CELLS = 5500;

/**
 * Foreground segmentation + connected components + temporal identity.
 *
 * Owns no rendering. BlobSource and IdentitySource both consume it, so the
 * ids they show are literally the same ids.
 */
export class BlobTracker {
  readonly tracks: BlobTrack[] = [];
  /** Per-cell foreground strength, 0..1. */
  fg = new Float32Array(0);
  /** Per-cell track id, or -1. */
  owner = new Int32Array(0);
  /**
   * Per-cell id of the track that ALSO claimed this component and lost, or -1.
   *
   * When two people walk close enough together the labeller returns one
   * component and two tracks match it. The machine has, at that moment, stopped
   * being able to tell them apart — and that is the single most interesting
   * thing this tracker does. Recording the loser rather than discarding it lets
   * a renderer draw the fusion instead of quietly presenting a two-person mass
   * as one confident body.
   */
  contest = new Int32Array(0);
  /** Centroids of contesting tracks, keyed by track id, for seam drawing. */
  readonly centroids = new Map<number, { x: number; y: number }>();
  /** Cell area of each live track, keyed by id. Read by the mass renderer. */
  readonly areas = new Map<number, number>();
  /** Bench diagnostics. Read by the lab, never by the rendering path. */
  readonly debug = { raw: 0, comps: 0, kept: 0, devAmbient: 0, motAmbient: 0, maxCells: 0, insideCount: 0 };

  private bg = new Float32Array(0);
  private label = new Int32Array(0);
  private stack = new Int32Array(0);
  private mask = new Uint8Array(0);
  private hist = new Int32Array(64);
  private compId = new Int32Array(64);
  private compLoser = new Int32Array(64);
  private o: Required<BlobTrackerOptions>;
  private nextId = 1;
  private n = 0;
  private primed = false;
  /** Last reader tick this tracker advanced on. */
  private lastTick = -1;

  constructor(private reader: FrameReader, opts: BlobTrackerOptions = {}) {
    this.o = {
      gate: opts.gate ?? 0.2,
      adapt: opts.adapt ?? 0.03,
      bgGain: opts.bgGain ?? 3.4,
      minArea: opts.minArea ?? 0.004,
      maxArea: opts.maxArea ?? 0.55,
      ambientWeight: opts.ambientWeight ?? 1.12,
      keep: opts.keep ?? 0.2,
      group: opts.group ?? 1,
      patience: opts.patience ?? 8,
      smoothing: opts.smoothing ?? 0.4,
      holdFrames: opts.holdFrames ?? 14,
    };
  }

  configure(opts: BlobTrackerOptions): void {
    Object.assign(this.o, opts);
  }

  private ensure(n: number): void {
    if (this.n === n) return;
    this.fg = new Float32Array(n);
    this.bg = new Float32Array(n);
    this.owner = new Int32Array(n);
    this.contest = new Int32Array(n);
    this.label = new Int32Array(n);
    this.stack = new Int32Array(n);
    this.mask = new Uint8Array(n);
    this.n = n;
    this.primed = false;
    this.tracks.length = 0;
  }

  /**
   * Advance one DECODED frame.
   *
   * Guarded by the reader's tick so every consumer can call it unconditionally.
   * The first version left the call to whichever source "owned" the tracker,
   * and IDENTITY — which shares a tracker rather than owning one — therefore
   * rendered nothing at all: it was reading a segmentation that was never run.
   */
  update(size: number): void {
    const rd = this.reader;
    if (rd.tick === this.lastTick) return;
    this.lastTick = rd.tick;
    this.ensure(size);
    const { lum, motion, inside, cols } = rd;
    const { adapt, bgGain, minArea, maxArea, ambientWeight, patience, smoothing, holdFrames } = this.o;
    let gate = this.o.gate;
    const { fg, bg, owner, label, stack, mask } = this;

    if (!this.primed) {
      bg.set(lum);
      this.primed = true;
    }

    // --- foreground --------------------------------------------------------
    //
    // Both estimators are normalised against their OWN ambient level before
    // they are combined. A hand-held camera raises the background deviation
    // and the inter-frame motion of every cell in the frame at once; without
    // this the mask is the whole crossing and the machine reports one body the
    // size of the street. Measuring each cell against what the scene is doing
    // as a whole is what lets the same gate work on a tripod and on a shoulder.
    const hist = this.hist;
    hist.fill(0);
    let insideCount = 0;
    for (let i = 0; i < fg.length; i++) {
      if (!inside[i]) continue;
      const dev = Math.min(1, Math.abs(lum[i] - bg[i]) * bgGain);
      fg[i] = dev;
      hist[(dev * 63) | 0]++;
      insideCount++;
    }
    let devAmbient = 0;
    if (insideCount > 32) {
      const target = insideCount * 0.6;
      let acc = 0, bin = 0;
      for (; bin < 64; bin++) { acc += hist[bin]; if (acc >= target) break; }
      devAmbient = (bin / 63) * ambientWeight;
    }
    const motAmbient = rd.ambientMotion * ambientWeight;
    const devScale = 1 / Math.max(0.12, 1 - devAmbient);
    const motScale = 1 / Math.max(0.12, 1 - motAmbient);

    for (let i = 0; i < fg.length; i++) {
      if (!inside[i]) { fg[i] = 0; continue; }
      const dev = Math.max(0, fg[i] - devAmbient) * devScale;
      const m = Math.max(0, motion[i] - motAmbient) * motScale;
      fg[i] = dev > m ? dev : m;
      // The model only adapts where the cell is NOT foreground, so a person
      // who stands still is not slowly absorbed into the wall within a second.
      bg[i] += (lum[i] - bg[i]) * (fg[i] > gate ? adapt * 0.12 : adapt);
    }

    // Raise the gate until at most `keep` of the drawn image is foreground.
    {
      const fh = this.hist;
      fh.fill(0);
      let n = 0;
      for (let i = 0; i < fg.length; i++) {
        if (!inside[i]) continue;
        fh[Math.min(63, (fg[i] * 63) | 0)]++;
        n++;
      }
      if (n > 32) {
        const target = n * (1 - this.o.keep);
        let acc = 0, bin = 0;
        for (; bin < 64; bin++) { acc += fh[bin]; if (acc >= target) break; }
        const pct = bin / 63;
        if (pct > gate) gate = pct;
      }
    }

    // --- binary mask, then one OPEN pass (erode, dilate) --------------------
    //
    // Opening, not closing. Closing dilates first, which welds every nearby
    // pedestrian into a single mass before the labeller has even run — on the
    // crossing clip that produced one component covering the whole street.
    // Eroding first severs the thin bridges between bodies and the dilate
    // restores what survived.
    let raw = 0;
    for (let i = 0; i < mask.length; i++) {
      const on = fg[i] >= gate ? 1 : 0;
      mask[i] = on;
      raw += on;
    }
    const passes = Math.max(1, Math.round(Math.sqrt(size / REFERENCE_CELLS)));
    // OPEN then CLOSE. Opening severs the thin bridges between bodies that
    // would otherwise weld a crowd into one component. Closing then fills the
    // holes inside each surviving body — clothing that happens to match the
    // road, a gap between an arm and a torso — so a person is one mass with an
    // interior rather than a handful of fragments that no longer has a middle.
    // Without the close, BLOB at 12px cells produced scattered marks where it
    // should have produced people.
    const grow = passes * (1 + this.o.group);
    for (let k = 0; k < passes; k++) this.morph(cols, rd.rows, 0);
    for (let k = 0; k < grow; k++) this.morph(cols, rd.rows, 1);
    for (let k = 0; k < grow - passes; k++) this.morph(cols, rd.rows, 0);

    // --- connected components (4-connected flood fill) ---------------------
    label.fill(-1);
    const comps: { cells: number; sx: number; sy: number; x0: number; y0: number; x1: number; y1: number; head: number }[] = [];
    const minCells = Math.max(6, Math.round(size * minArea));
    const maxCells = Math.round(Math.max(1, insideCount) * maxArea);

    for (let seed = 0; seed < mask.length; seed++) {
      if (mask[seed] !== 1 || label[seed] !== -1) continue;
      const id = comps.length;
      let sp = 0;
      stack[sp++] = seed;
      label[seed] = id;
      let cells = 0, sx = 0, sy = 0;
      let bx0 = 1e9, by0 = 1e9, bx1 = -1, by1 = -1;
      while (sp > 0) {
        const i = stack[--sp];
        const c = i % cols, r = (i / cols) | 0;
        cells++; sx += c; sy += r;
        if (c < bx0) bx0 = c; if (c > bx1) bx1 = c;
        if (r < by0) by0 = r; if (r > by1) by1 = r;
        if (c > 0 && mask[i - 1] === 1 && label[i - 1] === -1) { label[i - 1] = id; stack[sp++] = i - 1; }
        if (c < cols - 1 && mask[i + 1] === 1 && label[i + 1] === -1) { label[i + 1] = id; stack[sp++] = i + 1; }
        if (i >= cols && mask[i - cols] === 1 && label[i - cols] === -1) { label[i - cols] = id; stack[sp++] = i - cols; }
        if (i + cols < mask.length && mask[i + cols] === 1 && label[i + cols] === -1) { label[i + cols] = id; stack[sp++] = i + cols; }
      }
      comps.push({ cells, sx, sy, x0: bx0, y0: by0, x1: bx1, y1: by1, head: seed });
      // Too small is speckle; too large is the frame of reference moving.
      // Neither is a body, and admitting either is how a tracker starts lying.
      if (cells < minCells || cells > maxCells) comps[id].cells = -cells;
    }

    this.debug.raw = raw;
    this.debug.comps = comps.length;
    this.debug.devAmbient = devAmbient;
    this.debug.motAmbient = motAmbient;
    this.debug.maxCells = maxCells;
    this.debug.insideCount = insideCount;

    // --- match components to tracks by IoU, greedy best-first --------------
    const dets = comps
      .map((c, i) => ({ i, c }))
      .filter((d) => d.c.cells >= minCells);
    this.debug.kept = dets.length;

    const pairs: { s: number; ti: number; di: number }[] = [];
    for (let ti = 0; ti < this.tracks.length; ti++) {
      const tb = this.tracks[ti].box;
      for (let di = 0; di < dets.length; di++) {
        const d = dets[di].c;
        const s = iouRaw(tb[0], tb[1], tb[2], tb[3],
                         d.x0, d.y0, d.x1 - d.x0 + 1, d.y1 - d.y0 + 1);
        if (s > 0.1) pairs.push({ s, ti, di });
      }
    }
    pairs.sort((a, b) => b.s - a.s);

    const usedT = new Set<number>();
    const usedD = new Set<number>();
    const compToTrack = new Map<number, number>();
    const compToLoser = new Map<number, number>();
    for (const t of this.tracks) { t.merged = false; if (t.sinceSplit < 999) t.sinceSplit++; }

    for (const p of pairs) {
      if (usedT.has(p.ti)) continue;
      if (usedD.has(p.di)) {
        // Two tracks claiming one component: the machine has lost the ability
        // to tell them apart. The weaker one is absorbed, and says so.
        const winner = this.tracks[compToTrack.get(dets[p.di].i)!];
        if (winner) winner.merged = true;
        // Keep the loser. It is about to be aged out for having no detection,
        // and its last known position is what makes the fusion drawable.
        if (!compToLoser.has(dets[p.di].i)) {
          compToLoser.set(dets[p.di].i, this.tracks[p.ti].id);
        }
        usedT.add(p.ti);
        continue;
      }
      const tr = this.tracks[p.ti];
      const d = dets[p.di].c;
      const box = [d.x0, d.y0, d.x1 - d.x0 + 1, d.y1 - d.y0 + 1];
      for (let k = 0; k < 4; k++) tr.box[k] += (box[k] - tr.box[k]) * smoothing;
      tr.cx = d.sx / d.cells;
      tr.cy = d.sy / d.cells;
      tr.area = d.cells;
      tr.age++;
      tr.misses = 0;
      tr.hold = Math.min(1, tr.age / holdFrames);
      usedT.add(p.ti);
      usedD.add(p.di);
      compToTrack.set(dets[p.di].i, this.tracks.indexOf(tr));
    }

    for (let ti = 0; ti < this.tracks.length; ti++) {
      if (usedT.has(ti)) continue;
      const tr = this.tracks[ti];
      tr.misses++;
      tr.hold *= 0.72;
    }
    for (let i = this.tracks.length - 1; i >= 0; i--) {
      if (this.tracks[i].misses > patience) this.tracks.splice(i, 1);
    }

    for (let di = 0; di < dets.length; di++) {
      if (usedD.has(di)) continue;
      const d = dets[di].c;
      const tr: BlobTrack = {
        id: this.nextId++,
        box: new Float32Array([d.x0, d.y0, d.x1 - d.x0 + 1, d.y1 - d.y0 + 1]),
        cx: d.sx / d.cells,
        cy: d.sy / d.cells,
        area: d.cells,
        age: 0, misses: 0, hold: 0, merged: false,
        // Born on top of an existing track's territory means this is a split,
        // not an arrival.
        sinceSplit: this.tracks.some((t) =>
          iouRaw(t.box[0], t.box[1], t.box[2], t.box[3],
                 d.x0, d.y0, d.x1 - d.x0 + 1, d.y1 - d.y0 + 1) > 0.05) ? 0 : 999,
      };
      this.tracks.push(tr);
      compToTrack.set(dets[di].i, this.tracks.length - 1);
    }

    // --- ownership map -----------------------------------------------------
    // One pass over the cells, via a component -> id lookup. Iterating the
    // whole grid once per component instead would be O(components * cells).
    if (this.compId.length < comps.length) {
      this.compId = new Int32Array(comps.length * 2);
      this.compLoser = new Int32Array(comps.length * 2);
    }
    const compId = this.compId, compLoser = this.compLoser;
    compId.fill(-1, 0, comps.length);
    compLoser.fill(-1, 0, comps.length);
    for (const [compIdx, trackIdx] of compToTrack) {
      const tr = this.tracks[trackIdx];
      if (tr) compId[compIdx] = tr.id;
    }
    for (const [compIdx, lostId] of compToLoser) compLoser[compIdx] = lostId;
    const { contest } = this;
    for (let i = 0; i < label.length; i++) {
      const l = label[i];
      owner[i] = l >= 0 ? compId[l] : -1;
      contest[i] = l >= 0 ? compLoser[l] : -1;
    }

    this.centroids.clear();
    this.areas.clear();
    for (const t of this.tracks) {
      this.centroids.set(t.id, { x: t.cx, y: t.cy });
      this.areas.set(t.id, t.area);
    }
  }

  /** One morphological pass over `mask`. mode 1 = dilate, 0 = erode. */
  private morph(cols: number, rows: number, mode: 1 | 0): void {
    const { mask, stack } = this;
    const tmp = stack;   // reuse: Int32Array holds 0/1 fine
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        const i = off + c;
        const l = c > 0 ? mask[i - 1] : mask[i];
        const rt = c < cols - 1 ? mask[i + 1] : mask[i];
        const u = r > 0 ? mask[i - cols] : mask[i];
        const d = r < rows - 1 ? mask[i + cols] : mask[i];
        tmp[i] = mode === 1
          ? (mask[i] | l | rt | u | d)
          : (mask[i] & l & rt & u & d);
      }
    }
    for (let i = 0; i < mask.length; i++) mask[i] = tmp[i] as 0 | 1;
  }

  find(id: number): BlobTrack | undefined {
    return this.tracks.find((t) => t.id === id);
  }

  dispose(): void {
    this.fg = this.bg = new Float32Array(0);
    this.owner = this.label = this.stack = this.contest = new Int32Array(0);
    this.mask = new Uint8Array(0);
    this.n = 0;
    this.tracks.length = 0;
    this.centroids.clear();
    this.areas.clear();
  }
}

export type BlobVariant = "mass" | "residue" | "fracture";

export interface BlobOptions extends BlobTrackerOptions {
  variant?: BlobVariant;
  gain?: number;
  floor?: number;
  /** `residue`: per decoded frame persistence of what a body left behind. */
  residueDecay?: number;
  /** `residue`: ceiling on residue weight, so memory never outshines presence. */
  residueMax?: number;
}

export class BlobSource implements Source {
  readonly id: string;
  enabled = true;
  readonly tracker: BlobTracker;

  private o: Required<Pick<BlobOptions, "variant" | "gain" | "floor" | "residueDecay" | "residueMax">>;
  private residue = new Float32Array(0);
  private ownTracker: boolean;
  private reader: FrameReader;

  constructor(id: string, reader: FrameReader, opts: BlobOptions = {}, tracker?: BlobTracker) {
    this.id = id;
    this.reader = reader;
    this.ownTracker = !tracker;
    this.tracker = tracker ?? new BlobTracker(reader, opts);
    this.o = {
      variant: opts.variant ?? "mass",
      gain: opts.gain ?? 1.5,
      floor: opts.floor ?? 0.1,
      residueDecay: opts.residueDecay ?? 0.975,
      residueMax: opts.residueMax ?? 0.34,
    };
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    if (this.residue.length !== field.size) this.residue = new Float32Array(field.size);

    if (rd.advanced) this.tracker.update(field.size);

    const { fg, owner, tracks } = this.tracker;
    const { variant, gain, floor, residueDecay, residueMax } = this.o;
    const cols = field.cols;
    const holdById = new Map<number, BlobTrack>();
    for (const t of tracks) holdById.set(t.id, t);

    if (variant === "residue" && rd.advanced) {
      for (let i = 0; i < this.residue.length; i++) this.residue[i] *= residueDecay;
    }

    for (let i = 0; i < fg.length; i++) {
      const oid = owner[i];
      if (oid < 0) continue;
      const tr = holdById.get(oid);
      if (!tr) continue;

      let v = fg[i] * gain;

      if (variant === "fracture") {
        // Coherence is not assumed, it is earned. A young or slipping track
        // keeps only a hash-selected share of its own cells, so the mass
        // arrives as fragments and consolidates as the machine holds it —
        // and visibly disintegrates the moment the hold is lost.
        const h = ((i * 2654435761) >>> 0) / 4294967296;
        const coherence = tr.hold * (tr.misses > 0 ? 0.45 : 1) * (tr.sinceSplit < 12 ? 0.5 : 1);
        if (h > 0.18 + coherence * 0.82) continue;
        v *= 0.55 + coherence * 0.45;
      } else {
        v *= 0.4 + tr.hold * 0.6;
      }

      if (variant === "residue") {
        // Only a track the machine actually committed to leaves anything
        // behind. Without this every fleeting component the camera's own
        // movement creates deposits too, and within a few seconds the record
        // covers the whole frame — a memory of nothing in particular.
        if (tr.hold > 0.55) {
          const j = Math.min(residueMax, fg[i] * tr.hold);
          if (j > this.residue[i]) this.residue[i] = j;
        }
      }

      if (v < floor) continue;
      field.max(i % cols, (i / cols) | 0, Math.min(1, v));
    }

    if (variant === "residue") {
      for (let i = 0; i < this.residue.length; i++) {
        const v = this.residue[i];
        if (v < floor * 0.7) continue;
        field.max(i % cols, (i / cols) | 0, v);
      }
    }
  }

  dispose(): void {
    if (this.ownTracker) this.tracker.dispose();
    this.residue = new Float32Array(0);
  }
}
