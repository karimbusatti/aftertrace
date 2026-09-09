import type { Field } from "../field";
import type { Source, SourceContext } from "../sources/types";
import type { FrameReader } from "./reader";

/**
 * FLOW — the machine keeps only direction.
 *
 * Real Lucas-Kanade optical flow, solved per cell. Not arrows drawn over the
 * footage: the footage contributes nothing here. A cell that does not move is
 * never written, so a street empties to black and only the people arrive.
 *
 * WHY LUCAS-KANADE AND NOT FARNEBACK
 * ----------------------------------
 * The Python effect used Farneback dense flow at half resolution, which is the
 * right call at 960x540. At cell resolution the field is about 60x90, real
 * displacements are well under one cell per frame, and a pyramid buys nothing.
 * Single-scale LK over a 5x5 window solves the same 2x2 system directly:
 *
 *     [ SIxIx  SIxIy ] [u]     [ SIxIt ]
 *     [ SIxIy  SIyIy ] [v]  = -[ SIyIt ]
 *
 * CONFIDENCE IS PART OF THE PICTURE
 * ---------------------------------
 * That system is singular along an edge — the aperture problem. Every optical
 * flow implementation has to decide what to do about it, and most quietly
 * return a wrong vector. Here the smaller eigenvalue of the structure tensor
 * is used as a confidence, and low confidence is DRAWN as low confidence:
 *
 *   confident + fast   an arrow. direction resolved.
 *   confident + slow   an axis. the line is known, the sense is not stressed.
 *   not confident      no glyph at all, only weight — contact without direction.
 *
 * So the machine's own uncertainty is visible in the material. That is the
 * whole reason this is an artwork about machine vision and not a filter.
 *
 * THREE STUDIES
 *   field    the instantaneous vector field. direction only, no memory.
 *   wake     vectors deposit ink ALONG themselves into a decaying accumulation.
 *            Live flow keeps its glyph; remembered flow keeps only weight, so
 *            direction is the first thing forgotten.
 *   drag     the flow warps where the image is SAMPLED. Static tone is gated
 *            almost to nothing and moving tone is dragged along its own path,
 *            so a walking body is legible purely as spatial distortion.
 */

export type FlowVariant = "field" | "wake" | "drag";

/**
 * Direction agreement below this is ordinary and is never suppressed.
 *
 * Chosen from measurement, not taste: on the eight test moments a crossing
 * sits well under this and the close-up sits well over it.
 */
/**
 * Median independent motion, in cells per frame, above which a frame is
 * treated as fully informative. Measured: crossings sit at 0.13-1.2, a turning
 * close-up at 0.017, a near-still moment at 0.001. The knee is set below the
 * quietest real crossing on purpose — suppressing a crossing to fix a close-up
 * would be trading the effect's best behaviour for its worst.
 */
const INFORMATIVE = 0.1;

/**
 * Largest believable displacement between two decoded frames, in cells.
 *
 * At the browser's grain the frame is about 55 cells across and the footage is
 * 24fps, so a pedestrian crossing the entire frame in one second moves roughly
 * 2.3 cells per frame. Three is generous for anything that is actually a body.
 */
const MAX_SPEED = 3;

/** Octants, counter-clockwise from east. */
const FAST = [">", "/", "^", "\\", "<", "/", "v", "\\"];
const SLOW = ["-", "/", "|", "\\", "-", "/", "|", "\\"];

export interface FlowOptions {
  variant?: FlowVariant;
  /** Half-width of the LK window, in cells. */
  window?: number;
  /** Smaller eigenvalue below this means the direction is not trusted. */
  minEigen?: number;
  /** Cells/frame that counts as fast enough for an arrow. */
  fastSpeed?: number;
  /** Speed below this is treated as rest. */
  minSpeed?: number;
  /** Scales speed into written weight. */
  gain?: number;
  floor?: number;
  /** `wake` and `drag`: per decoded frame persistence of the accumulation. */
  decay?: number;
  /** `wake`: how far along its own vector a cell deposits, in cells. */
  reach?: number;
  /** `drag`: how far accumulated flow may displace the sample, in cells. */
  maxDrag?: number;
  /** `drag`: 0..1, how much a static cell keeps of its tone. */
  staticKeep?: number;
  /** Subtract the frame's dominant (camera) motion before anything is drawn. */
  compensate?: boolean;
  /**
   * Inter-frame change a cell must show, above the scene's ambient, before any
   * vector is drawn there.
   *
   * Lucas-Kanade always returns an answer. On a near-static portrait the only
   * thing in the temporal gradient is sensor and compression noise, and the
   * solve dutifully turns that into a full field of tiny random vectors — the
   * effect fills the frame with motion on footage where nothing is moving,
   * which is worse than useless: it is the machine reporting a measurement it
   * did not make. Requiring measurable change first is the honest gate.
   */
  minChange?: number;
  /** How far above the scene's own residual motion a cell must move. */
  residualWeight?: number;
  /**
   * How hard globally coherent motion is held back. 0 disables.
   *
   * FLOW should speak only when motion is informative. When the whole image
   * moves together the system has LESS relative-motion evidence, not more, and
   * the honest response is to say less. This multiplies the speed and change
   * thresholds by up to 1 + suppress, so a turning close-up thins toward
   * nothing while a crossing is left alone.
   */
  suppress?: number;
}

export class FlowSource implements Source {
  readonly id: string;
  enabled = true;

  private reader: FrameReader;
  private o: Required<FlowOptions>;

  private u = new Float32Array(0);
  private v = new Float32Array(0);
  private conf = new Float32Array(0);
  private acc = new Float32Array(0);
  private wx = new Float32Array(0);
  private wy = new Float32Array(0);
  private n = 0;
  /**
   * Median residual speed after compensation, in cells/frame.
   *
   * Subtracting the dominant vector removes the camera's translation but not
   * its parallax: on a hand-held shot the buildings still shear past the road
   * at different rates, so a fixed threshold admits most of the frame and the
   * effect says "everything is moving", which is exactly what it exists not to
   * say. The median residual is what the SCENE is doing after compensation, so
   * the threshold rises to meet it. On a locked-off camera it is near zero and
   * costs nothing.
   */
  private residual = 0;
  /** 0..1. Share of confident cells that are moving at all. */
  active = 0;

  constructor(id: string, reader: FrameReader, opts: FlowOptions = {}) {
    this.id = id;
    this.reader = reader;
    this.o = {
      variant: opts.variant ?? "field",
      window: opts.window ?? 2,
      minEigen: opts.minEigen ?? 0.004,
      fastSpeed: opts.fastSpeed ?? 0.34,
      minSpeed: opts.minSpeed ?? 0.1,
      gain: opts.gain ?? 2.4,
      floor: opts.floor ?? 0.1,
      decay: opts.decay ?? 0.9,
      reach: opts.reach ?? 3.2,
      maxDrag: opts.maxDrag ?? 5,
      staticKeep: opts.staticKeep ?? 0.06,
      compensate: opts.compensate ?? true,
      minChange: opts.minChange ?? 0.14,
      residualWeight: opts.residualWeight ?? 1.9,
      suppress: opts.suppress ?? 2.5,
    };
  }

  configure(opts: FlowOptions): void {
    Object.assign(this.o, opts);
  }

  private ensure(n: number): void {
    if (this.n === n) return;
    this.u = new Float32Array(n);
    this.v = new Float32Array(n);
    this.conf = new Float32Array(n);
    this.acc = new Float32Array(n);
    this.wx = new Float32Array(n);
    this.wy = new Float32Array(n);
    this.n = n;
  }

  /** Solve LK per cell into u/v/conf. Runs once per decoded frame. */
  private solve(): void {
    const rd = this.reader;
    const { lum, prev, cols } = rd;
    const { u, v, conf } = this;
    const R = this.o.window;
    const x0 = Math.max(rd.x0 + 1, 1), x1 = Math.min(rd.x1 - 1, rd.cols - 1);
    const y0 = Math.max(rd.y0 + 1, 1), y1 = Math.min(rd.y1 - 1, rd.rows - 1);

    u.fill(0); v.fill(0); conf.fill(0);

    for (let r = y0; r < y1; r++) {
      for (let c = x0; c < x1; c++) {
        let sxx = 0, syy = 0, sxy = 0, sxt = 0, syt = 0;
        const wr0 = Math.max(y0, r - R), wr1 = Math.min(y1 - 1, r + R);
        const wc0 = Math.max(x0, c - R), wc1 = Math.min(x1 - 1, c + R);
        for (let rr = wr0; rr <= wr1; rr++) {
          const off = rr * cols;
          for (let cc = wc0; cc <= wc1; cc++) {
            const i = off + cc;
            const ix = (lum[i + 1] - lum[i - 1]) * 0.5;
            const iy = (lum[i + cols] - lum[i - cols]) * 0.5;
            const it = lum[i] - prev[i];
            sxx += ix * ix; syy += iy * iy; sxy += ix * iy;
            sxt += ix * it; syt += iy * it;
          }
        }
        const det = sxx * syy - sxy * sxy;
        if (det <= 1e-9) continue;

        // Smaller eigenvalue of the structure tensor. Large means the window
        // has texture in two directions and the solution is trustworthy;
        // small means it is a straight edge and only one component is real.
        const tr = sxx + syy;
        const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
        const lambdaMin = (tr - disc) * 0.5;

        const i = r * cols + c;
        const du = -(syy * sxt - sxy * syt) / det;
        const dv = -(sxx * syt - sxy * sxt) / det;

        // PLAUSIBILITY.
        //
        // `det > 1e-9` says the system is solvable, not that its answer means
        // anything. A near-singular window passes that test and returns an
        // enormous displacement, and those are the marks that were filling the
        // frame: measured across the eight test moments, the MEAN speed of
        // every drawn cell was 5 to 12 cells per frame. At this grain a person
        // crossing the whole frame in a second moves under three. Every one of
        // those vectors was arithmetic, not motion.
        //
        // A displacement larger than a body could produce between two frames is
        // not a fast object, it is a failed solve, and the honest thing to do
        // with a failed solve is discard it rather than draw it at full weight.
        const sp2 = du * du + dv * dv;
        if (sp2 > MAX_SPEED * MAX_SPEED) continue;

        u[i] = du;
        v[i] = dv;
        conf[i] = Math.min(1, lambdaMin / this.o.minEigen);
      }
    }

    if (this.o.compensate) this.compensate(x0, x1, y0, y1, cols);
  }

  /**
   * Subtract the frame's own dominant motion.
   *
   * The street footage is hand-held, so the largest thing in the flow field is
   * the camera. Uncompensated, four fifths of every frame reads as moving and
   * the effect says nothing — the whole city is a subject. The median vector
   * over confident cells is a robust estimate of that global motion (median,
   * not mean, so a large moving body cannot drag it), and subtracting it
   * leaves flow RELATIVE TO THE SCENE.
   *
   * This is not stabilisation and nothing is warped. It is the machine
   * discounting its own movement before deciding what moved, which is both the
   * correct measurement and, on a shaky clip, the difference between an effect
   * and a noise field.
   */
  private compensate(x0: number, x1: number, y0: number, y1: number, cols: number): void {
    const { u, v, conf } = this;
    const su: number[] = [];
    const sv: number[] = [];
    const raw: number[] = [];
    let active = 0;
    for (let r = y0; r < y1; r += 3) {
      for (let c = x0; c < x1; c += 3) {
        const i = r * cols + c;
        if (conf[i] < 0.5) continue;
        su.push(u[i]);
        sv.push(v[i]);
        const sp = Math.sqrt(u[i] * u[i] + v[i] * v[i]);
        raw.push(sp);
        if (sp >= this.o.minSpeed) active++;
      }
    }
    if (su.length < 24) { this.residual = 0; this.active = 0; return; }
    su.sort((a, b) => a - b);
    sv.sort((a, b) => a - b);
    raw.sort((a, b) => a - b);
    const mu = su[su.length >> 1];
    const mv = sv[sv.length >> 1];
    const rawMed = raw[raw.length >> 1];
    if (!isFinite(mu) || !isFinite(mv)) { this.residual = 0; this.active = 0; return; }
    for (let r = y0; r < y1; r++) {
      const off = r * cols;
      for (let c = x0; c < x1; c++) {
        u[off + c] -= mu;
        v[off + c] -= mv;
      }
    }

    const res: number[] = [];
    for (let r = y0; r < y1; r += 3) {
      for (let c = x0; c < x1; c += 3) {
        const i = r * cols + c;
        if (conf[i] < 0.5) continue;
        res.push(Math.sqrt(u[i] * u[i] + v[i] * v[i]));
      }
    }
    if (res.length < 24) { this.residual = 0; this.active = 0; return; }
    res.sort((a, b) => a - b);
    this.residual = res[res.length >> 1];

    void rawMed;
    this.active = active / raw.length;
  }

  /**
   * How strongly to hold back this frame, 0..1.
   *
   * FLOW's subject is motion RELATIVE TO THE SCENE, and `residual` — the median
   * speed surviving compensation — is exactly how much of that exists. When it
   * is near zero the machine has no relative-motion evidence, and drawing a
   * full field would be reporting a measurement it did not make.
   *
   * Two other candidates were measured on the eight test moments first and
   * both failed, which is worth recording because both are the obvious guesses:
   *
   *   coherence   how much of the frame's motion one vector accounts for. Read
   *               ~0 everywhere, including the close-up it was built to catch.
   *               A median is robust against a minority, and on a close-up the
   *               moving face IS the minority of confident cells, so the median
   *               vector came out near zero and nothing was subtracted.
   *
   *   agreement   circular concentration of the moving cells' directions. Read
   *               0.03-0.26 across every moment with no separation between a
   *               crossing and a close-up.
   *
   * Residual separates them by two orders of magnitude: 1.07 at the crossing,
   * 0.017 at the close-up, 0.001 at the still moment. It is also the one
   * quantity here that is definitionally the thing FLOW claims to draw.
   */
  get suppression(): number {
    const informative = Math.min(1, this.residual / INFORMATIVE);
    return (1 - informative) * Math.min(1, this.active / 0.25);
  }

  private sampleLum(x: number, y: number): number {
    const rd = this.reader;
    if (x < rd.x0 || y < rd.y0 || x > rd.x1 - 1 || y > rd.y1 - 1) return 0;
    const cx = Math.floor(x), cy = Math.floor(y);
    const fx = x - cx, fy = y - cy;
    const i = cy * rd.cols + cx;
    const a = rd.lum[i], b = rd.lum[i + 1];
    const c2 = rd.lum[i + rd.cols], d = rd.lum[i + rd.cols + 1];
    return a + (b - a) * fx + (c2 - a) * fy + (a - b - c2 + d) * fx * fy;
  }

  write(field: Field, _ctx: SourceContext): void {
    if (!this.enabled) return;
    const rd = this.reader;
    if (!rd.primed || rd.cols !== field.cols || rd.rows !== field.rows) return;
    this.ensure(field.size);

    const { variant, fastSpeed, gain, floor, decay, reach, maxDrag, staticKeep } = this.o;
    const hold = 1 + this.o.suppress * this.suppression;
    const minSpeed = Math.max(this.o.minSpeed, this.residual * this.o.residualWeight) * hold;
    const cols = rd.cols;
    const { u, v, conf, acc, wx, wy } = this;

    if (rd.advanced) {
      this.solve();

      if (variant === "wake") {
        for (let i = 0; i < acc.length; i++) acc[i] *= decay;
        for (let r = rd.y0; r < rd.y1; r++) {
          for (let c = rd.x0; c < rd.x1; c++) {
            const i = r * cols + c;
            const du = u[i], dv = v[i];
            const sp = Math.sqrt(du * du + dv * dv);
            if (sp < minSpeed) continue;
            if (rd.motion[i] < this.o.minChange + rd.ambientMotion) continue;
            const w = Math.min(1, sp * gain) * (0.35 + 0.65 * conf[i]);
            // Deposit backwards along the vector: the trail lies where the
            // cell came FROM, which is what makes the wake read as a path
            // rather than as a prediction.
            const steps = Math.max(1, Math.round(reach));
            const nx = du / sp, ny = dv / sp;
            for (let s = 0; s < steps; s++) {
              const px = Math.round(c - nx * s);
              const py = Math.round(r - ny * s);
              if (px < rd.x0 || py < rd.y0 || px >= rd.x1 || py >= rd.y1) break;
              const j = py * cols + px;
              const fall = w * (1 - s / (steps + 0.6));
              if (fall > acc[j]) acc[j] = fall;
            }
          }
        }
      }

      if (variant === "drag") {
        for (let i = 0; i < acc.length; i++) {
          // The warp relaxes back to zero, so distortion is a memory of motion
          // and not a permanent deformation of the frame.
          wx[i] *= decay;
          wy[i] *= decay;
          const du = u[i], dv = v[i];
          const sp = Math.sqrt(du * du + dv * dv);
          if (sp >= minSpeed && rd.motion[i] >= this.o.minChange + rd.ambientMotion) {
            wx[i] += du * 2.6;
            wy[i] += dv * 2.6;
            const m = Math.sqrt(wx[i] * wx[i] + wy[i] * wy[i]);
            if (m > maxDrag) { wx[i] *= maxDrag / m; wy[i] *= maxDrag / m; }
          }
          acc[i] = Math.max(acc[i] * decay, Math.min(1, sp * gain));
        }
      }
    }

    // --- write -------------------------------------------------------------
    if (variant === "drag") {
      for (let r = rd.y0; r < rd.y1; r++) {
        for (let c = rd.x0; c < rd.x1; c++) {
          const i = r * cols + c;
          const t = this.sampleLum(c - wx[i], r - wy[i]);
          if (t <= 0) continue;
          const moving = Math.min(1, acc[i] * 1.5);
          const keep = staticKeep + (1 - staticKeep) * moving;
          const val = Math.min(1, Math.pow(t, 1.15) * keep * 1.6);
          if (val < floor) continue;
          field.max(c, r, val);
        }
      }
      return;
    }

    if (variant === "wake") {
      for (let i = 0; i < acc.length; i++) {
        const a = acc[i];
        if (a < floor) continue;
        field.max(i % cols, (i / cols) | 0, Math.min(1, a));
      }
    }

    // Live vectors, drawn on top of the wake in both directional studies.
    const changeGate = (this.o.minChange + rd.ambientMotion) * hold;
    for (let r = rd.y0; r < rd.y1; r++) {
      for (let c = rd.x0; c < rd.x1; c++) {
        const i = r * cols + c;
        if (rd.motion[i] < changeGate) continue;
        const du = u[i], dv = v[i];
        const sp = Math.sqrt(du * du + dv * dv);
        if (sp < minSpeed) continue;

        const cf = conf[i];
        const val = Math.min(1, sp * gain * (0.4 + 0.6 * cf));
        if (val < floor) continue;
        field.max(c, r, val);

        // Direction is only asserted where the structure tensor says it can be.
        if (cf < 0.55) continue;
        // atan2(-dv) because row index grows downward; octant 2 must read "up".
        let oct = Math.round((Math.atan2(-dv, du) / Math.PI) * 4);
        if (oct < 0) oct += 8;
        oct &= 7;
        field.setOverride(c, r, sp >= fastSpeed ? FAST[oct] : SLOW[oct]);
      }
    }
  }

  dispose(): void {
    this.u = this.v = this.conf = this.acc = this.wx = this.wy = new Float32Array(0);
    this.n = 0;
  }
}
