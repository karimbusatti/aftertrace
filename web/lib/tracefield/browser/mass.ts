import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "../lab/reader";
import { BlobTracker } from "../lab/blob";

/**
 * BLOB, rebuilt as a body rather than a silhouette made of characters.
 *
 * The lab study was correct and thin: it filled every tracked cell with a
 * ramp and produced another ASCII person. What a tracker actually holds is a
 * REGION with an inside and an edge, and what makes it uncomfortable to look
 * at is that the region is confidently wrong as often as it is right.
 *
 * Three things carry that here, none of which is a glyph choice:
 *
 * DEPTH, NOT TONE
 * Each cell is scored by how far it sits from the outside of its own mass,
 * found by counting erosion passes. The interior is drawn on one layer, the
 * rind on another, and the two are stacked at different greys. A mass then has
 * volume instead of an outline — it reads as something occupying space rather
 * than as a shape cut out of the frame.
 *
 * GRAIN
 * Coarse cells. At 15-18px a mark stops being a letter you could read and
 * becomes a slab, which is the whole point: this effect should feel bodily.
 *
 * THE SEAM
 * When two people walk close enough together the labeller returns one
 * component and two tracks claim it. The machine has stopped being able to
 * tell them apart. Rather than present that as one confident body, the cells
 * along the boundary between the two claimants — where the distance to each
 * centroid is nearly equal — are cut out. The mass tears open along the line
 * of the machine's mistake, and closes again when the people separate.
 *
 * Nothing about the seam is invented: it is the perpendicular bisector of two
 * centroids the tracker genuinely holds, drawn only where the tracker genuinely
 * merged them.
 */

/** Centroid separation, in cells, at which the tear is its nominal width. */
const SEAM_REF = 9;

export type MassLayer = "core" | "rind";

export interface MassOptions {
  layer?: MassLayer;
  /** Erosion passes that define the interior. Higher = thinner core. */
  depth?: number;
  /** Half-width of the tear, in cells, at the reference separation. */
  seam?: number;
  /**
   * Component area, as a share of the field, below which a mass is drawn solid.
   *
   * A distant pedestrian is four or five cells of mass. Erode that and there is
   * no interior left, so the far half of a crossing came out as rind only — a
   * scatter of light marks while the near half read as bodies. Something small
   * is not something hollow; the machine holds a distant body as one small
   * solid thing, and it should be drawn as one.
   */
  solidBelow?: number;
  /** Weight given to a track that has not yet earned confidence. */
  birth?: number;
  gain?: number;
  floor?: number;
}

export class MassSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private tracker: BlobTracker;
  private o: Required<MassOptions>;

  /** Erosion depth per cell: 0 outside, 1 at the rind, higher further in. */
  private depthMap = new Int16Array(0);
  private a = new Uint8Array(0);
  private holdById = new Map<number, number>();
  private b = new Uint8Array(0);
  private n = 0;
  private lastTick = -1;

  constructor(id: string, reader: FrameReader, tracker: BlobTracker, opts: MassOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.tracker = tracker;
    this.o = {
      layer: opts.layer ?? "core",
      depth: opts.depth ?? 2,
      seam: opts.seam ?? 1.1,
      solidBelow: opts.solidBelow ?? 0.012,
      birth: opts.birth ?? 0.45,
      gain: opts.gain ?? 1,
      floor: opts.floor ?? 0.05,
    };
  }

  configure(opts: MassOptions): void {
    Object.assign(this.o, opts);
  }

  private ensure(n: number): void {
    if (this.n === n) return;
    this.depthMap = new Int16Array(n);
    this.a = new Uint8Array(n);
    this.b = new Uint8Array(n);
    this.n = n;
  }

  /**
   * Distance from the outside, counted in erosion passes.
   *
   * A real distance transform is not needed and would cost more: four or five
   * passes is the entire useful range at this grain, because a body is only
   * ten cells across.
   */
  private measureDepth(cols: number, rows: number): void {
    const { owner } = this.tracker;
    const { depthMap, a, b } = this;
    depthMap.fill(0);
    for (let i = 0; i < owner.length; i++) a[i] = owner[i] >= 0 ? 1 : 0;

    let src = a, dst = b;
    for (let pass = 1; pass <= 6; pass++) {
      let any = false;
      for (let r = 0; r < rows; r++) {
        const off = r * cols;
        for (let c = 0; c < cols; c++) {
          const i = off + c;
          if (!src[i]) { dst[i] = 0; continue; }
          depthMap[i] = pass;
          any = true;
          const l = c > 0 ? src[i - 1] : 0;
          const rt = c < cols - 1 ? src[i + 1] : 0;
          const u = r > 0 ? src[i - cols] : 0;
          const d = r < rows - 1 ? src[i + cols] : 0;
          dst[i] = (l && rt && u && d) ? 1 : 0;
        }
      }
      if (!any) break;
      const t = src; src = dst; dst = t;
    }
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    this.ensure(field.size);

    if (rd.advanced) this.tracker.update(field.size);
    if (rd.tick !== this.lastTick) {
      this.lastTick = rd.tick;
      this.measureDepth(field.cols, field.rows);
    }

    const { owner, contest, centroids, areas, tracks } = this.tracker;
    const { layer, depth, seam, birth, gain, floor } = this.o;
    const cols = field.cols;
    const smallArea = field.size * this.o.solidBelow;

    const hold = this.holdById;
    hold.clear();
    for (const t of tracks) hold.set(t.id, t.hold);

    // Everything that depends only on WHICH body a cell belongs to, looked up
    // once per run of cells rather than once per cell. A body is hundreds of
    // cells and nearly always contiguous along a row, so the three map lookups
    // per cell this replaces were most of this layer's cost.
    let curOid = -2, curA: { x: number; y: number } | undefined;
    let curSmall = false, curConfidence = 0;

    for (let i = 0; i < owner.length; i++) {
      const oid = owner[i];
      if (oid < 0) continue;
      const d = this.depthMap[i];
      if (d <= 0) continue;
      if (oid !== curOid) {
        curOid = oid;
        curA = centroids.get(oid);
        curSmall = (areas.get(oid) ?? 0) < smallArea;
        curConfidence = birth + (1 - birth) * (hold.get(oid) ?? 0);
      }

      const c = i % cols;
      const r = (i / cols) | 0;

      // --- the tear ------------------------------------------------------
      const rival = contest[i];
      if (rival >= 0 && rival !== oid) {
        const A = curA;
        const B = centroids.get(rival);
        if (A && B) {
          const da = Math.sqrt((c - A.x) * (c - A.x) + (r - A.y) * (r - A.y));
          const db = Math.sqrt((c - B.x) * (c - B.x) + (r - B.y) * (r - B.y));
          // The tear widens as the two centroids converge. That is not a
          // stylistic ramp: the closer two claimed centres are, the less basis
          // the machine has for assigning any cell to either of them, so the
          // band it cannot answer for genuinely grows. At a fixed width the
          // fusion read as a hairline and was easy to miss; now the mass opens
          // as the mistake deepens and closes as the people separate.
          const sep = Math.hypot(A.x - B.x, A.y - B.y);
          const w = seam * (1 + SEAM_REF / Math.max(SEAM_REF * 0.5, sep));
          if (Math.abs(da - db) < w) continue;
        }
      }

      // A mass too small to have an inside is drawn as all inside.
      const isCore = curSmall ? true : d > depth;
      if (layer === "core" ? !isCore : isCore) continue;

      const confidence = curConfidence;

      let v: number;
      if (layer === "core") {
        // FLAT. Every interior cell gets the same weight and therefore the same
        // glyph, so a body is one uniform substance rather than a modelled
        // shape. This is the single decision that stops BLOB reading as another
        // ASCII person: every other treatment varies within the body, and the
        // eye reads that variation as texture — as characters. A solid slab of
        // one mark is not text any more, it is an area.
        //
        // Confidence is deliberately kept OUT of the core and put into the rind
        // below: a body the machine is unsure about should have a dissolving
        // edge, not a translucent middle.
        v = gain;
      } else {
        v = Math.min(1, 0.85 * confidence * gain);
      }

      if (v < floor) continue;
      field.max(c, r, v);
    }
  }

  dispose(): void {
    this.depthMap = new Int16Array(0);
    this.a = this.b = new Uint8Array(0);
    this.n = 0;
  }
}
