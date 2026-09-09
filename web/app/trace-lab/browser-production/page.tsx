"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { publicEffects, transitionBetween, type EffectDefinition } from "@/lib/registry";
import { PreviewStore, type PreviewState } from "@/lib/registry/preview";
import { FieldStack, type FieldStackHandle } from "./field-stack";

/**
 * THE EFFECT BROWSER — production candidate.
 *
 * Additive: nothing here is wired to the homepage. It exists to be looked at
 * and approved before it replaces anything.
 *
 * The screen is the visitor's own footage, read by one machine at a time. Two
 * rules follow from that and they are the reason this is not a filter app:
 *
 *   THE OUTPUT IS THE PAGE. No cards, no thumbnails, no grid, no settings
 *   panel. Type sits above the image, never over it, and at rest there is no
 *   chrome at all — the name arrives on the cut and leaves after 1.4s, and the
 *   sentence appears only after 2.6 seconds of stillness.
 *
 *   NOTHING SHOWS THE MACHINERY. Which effect is a character field and which
 *   is a Python render is an implementation detail. The visitor sees a
 *   perception; the only thing that ever betrays the difference is that some
 *   perceptions leave residue when they go and some cut, which is true and is
 *   worth showing.
 *
 * Nothing here knows how many effects there are. The rail is
 * `publicEffects()`, the index is `i + 1 / effects.length`, and curating the
 * set is a change to the registry.
 */

const HOLD_MS = 130;
const SWIPE_PX = 44;
/** The name is on screen this long after a cut, then goes. */
const NAME_MS = 1400;
/** Stillness before the human sentence arrives. */
const SENTENCE_MS = 2600;
/** Time on one perception before the two actions surface. */
const ENGAGED_MS = 4000;

/**
 * One framing for every engine.
 *
 * The trace fields read the clip through `placeFrame` with a 1.45 crop about a
 * focus point just above centre, because at 1:1 a pedestrian is four cells
 * across and every field collapses into texture. The raw video and the server
 * proxies are plain HTML media, so they have to be given the same crop by hand
 * — otherwise holding for the original would change the framing as well as the
 * treatment, and the one gesture the whole browser is built around would be
 * comparing two different pictures.
 */
const FRAMING: React.CSSProperties = {
  objectFit: "cover",
  objectPosition: "50% 44%",
  transform: "scale(1.45)",
};

const CLIPS: Record<string, string> = {
  cctv: "/lab/cctv.mp4",
  portrait: "/lab/portrait.mp4",
  subject: "/lab/subject.mp4",
};

type Departing = { effect: EffectDefinition; key: number; residue: boolean };

export default function BrowserProduction() {
  const effects = useMemo(() => publicEffects(), []);
  const [i, setI] = useState(0);
  const [alterById, setAlterById] = useState<Record<string, number>>({});
  const [holding, setHolding] = useState(false);
  const [altering, setAltering] = useState(false);
  const [departing, setDeparting] = useState<Departing | null>(null);
  const [cutAt, setCutAt] = useState(() => Date.now());
  const [lastInput, setLastInput] = useState(() => Date.now());
  const [now, setNow] = useState(() => Date.now());
  const [engaged, setEngaged] = useState(false);
  const [preview, setPreview] = useState<PreviewState>({ phase: "source" });
  const [chrome, setChrome] = useState(true);
  const [stage, setStage] = useState({ w: 390, h: 844 });
  const [clip, setClip] = useState(CLIPS.cctv);
  const [stats, setStats] = useState({ cells: 0, ms: 0, layers: 0, swipeMs: 0, alterMs: 0 });

  const videoRef = useRef<HTMLVideoElement>(null);
  const proxyRef = useRef<HTMLVideoElement>(null);
  const stackRef = useRef<FieldStackHandle>(null);
  const storeRef = useRef<PreviewStore | null>(null);
  const blobRef = useRef<Promise<Blob | null> | null>(null);
  const mountKey = useRef(0);

  const effect = effects[i];
  const alter = alterById[effect.id] ?? effect.alter?.value ?? 0;

  // The store notifies without arguments, so the listener has to know which
  // perception is on screen RIGHT NOW. Reading it from the closure captured
  // when the store was built meant every notification reported the state of
  // whatever effect had been showing at mount — so a proxy could finish and
  // the screen would keep showing the untreated source.
  const focusRef = useRef<{ effect: EffectDefinition; alter: number }>({ effect, alter });
  focusRef.current = { effect, alter };

  // ── config ────────────────────────────────────────────────────────────
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const n = (k: string, d: number) => {
      const v = Number(q.get(k));
      return Number.isFinite(v) && v > 0 ? v : d;
    };
    setStage({ w: n("w", 390), h: n("h", 844) });
    if (q.get("bare") === "1") setChrome(false);
    const c = q.get("clip");
    if (c && CLIPS[c]) setClip(CLIPS[c]);
    const e = q.get("e");
    const idx = effects.findIndex((x) => x.id === e);
    if (idx >= 0) setI(idx);
  }, [effects]);

  // ── the source, and a copy of it the server can be given ──────────────
  useEffect(() => {
    const api = new URLSearchParams(window.location.search).get("api")
      || process.env.NEXT_PUBLIC_API_URL
      || "http://localhost:8000";
    const base = api.endsWith("/api") ? api : `${api}/api`;
    const store = new PreviewStore(base, () => blobRef.current ?? Promise.resolve(null));
    storeRef.current = store;
    const off = store.subscribe(() => {
      const f = focusRef.current;
      setPreview(store.stateFor(f.effect, f.alter));
    });
    // The same bytes the visitor is watching, kept ready for the server.
    blobRef.current = fetch(clip).then((r) => r.blob()).catch(() => null);
    return () => { off(); store.dispose(); storeRef.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [clip]);

  // Ask for a proxy of the effect actually being looked at — one at a time.
  useEffect(() => {
    const store = storeRef.current;
    if (!store) return;
    setPreview(store.stateFor(effect, alter));
    if (effect.preview.kind === "server") void store.focus(effect, alter);
  }, [effect, alter]);

  // Autoplay does not start in a document that reports itself hidden, and a
  // paused decoder renders every field black.
  useEffect(() => {
    const t = setInterval(() => {
      for (const v of [videoRef.current, proxyRef.current]) {
        if (v && v.readyState >= 2 && v.paused) v.play().catch(() => {});
      }
    }, 400);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    const t = setInterval(() => {
      setNow(Date.now());
      const s = stackRef.current?.stats();
      if (s) setStats((p) => ({ ...p, ...s }));
    }, 200);
    return () => clearInterval(t);
  }, []);

  // ── moving between perceptions ────────────────────────────────────────
  const go = useCallback((delta: number) => {
    const t0 = performance.now();
    setI((prev) => {
      const next = (prev + delta + effects.length) % effects.length;
      if (next === prev) return prev;
      const from = effects[prev];
      const to = effects[next];
      const kind = transitionBetween(from, to);
      if (kind === "residue" && stackRef.current) {
        stackRef.current.release();
        mountKey.current += 1;
        setDeparting({ effect: from, key: mountKey.current, residue: true });
        window.setTimeout(() => setDeparting(null), 700);
      } else {
        setDeparting(null);
      }
      return next;
    });
    setAltering(false);
    setEngaged(false);
    setCutAt(Date.now());
    setLastInput(Date.now());
    setStats((p) => ({ ...p, swipeMs: +(performance.now() - t0).toFixed(2) }));
  }, [effects]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") go(1);
      else if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
        e.preventDefault();
        nudge(e.key === "ArrowUp" ? 1 : -1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [go, effect, alter]);

  const nudge = useCallback((dir: number) => {
    const a = effect.alter;
    if (!a) return;
    const t0 = performance.now();
    setAlterById((prev) => ({
      ...prev,
      [effect.id]: Math.min(a.max, Math.max(a.min, +((alter + dir * a.step).toFixed(4)))),
    }));
    setLastInput(Date.now());
    setStats((p) => ({ ...p, alterMs: +(performance.now() - t0).toFixed(2) }));
  }, [effect, alter]);

  // ── one gesture surface: hold, swipe, and alter-drag ──────────────────
  const g = useRef({ x: 0, y: 0, id: -1, timer: 0, moved: false, held: false, base: 0 });

  const onDown = (e: React.PointerEvent) => {
    const s = g.current;
    s.x = e.clientX; s.y = e.clientY; s.id = e.pointerId;
    s.moved = false; s.held = false; s.base = alter;
    setLastInput(Date.now());
    window.clearTimeout(s.timer);
    if (!altering) {
      s.timer = window.setTimeout(() => {
        if (!s.moved) { s.held = true; setHolding(true); setEngaged(true); }
      }, HOLD_MS);
    }
  };

  const onMove = (e: React.PointerEvent) => {
    const s = g.current;
    if (s.id !== e.pointerId) return;
    const dx = e.clientX - s.x;
    const dy = e.clientY - s.y;
    if (Math.abs(dx) > 10 || Math.abs(dy) > 10) {
      s.moved = true;
      window.clearTimeout(s.timer);
    }
    // In alter mode the whole screen is the control: drag up for more.
    if (altering && effect.alter) {
      const a = effect.alter;
      const span = a.max - a.min;
      const next = s.base + (-dy / (stage.h * 0.55)) * span;
      const snapped = Math.round(next / a.step) * a.step;
      setAlterById((prev) => ({
        ...prev,
        [effect.id]: Math.min(a.max, Math.max(a.min, +snapped.toFixed(4))),
      }));
      setLastInput(Date.now());
    }
  };

  const onUp = (e: React.PointerEvent) => {
    const s = g.current;
    if (s.id !== e.pointerId) return;
    window.clearTimeout(s.timer);
    const dx = e.clientX - s.x;
    const dy = e.clientY - s.y;
    if (s.held) setHolding(false);
    else if (!altering && Math.abs(dx) > SWIPE_PX && Math.abs(dx) > Math.abs(dy)) {
      go(dx < 0 ? 1 : -1);
    }
    s.id = -1; s.held = false;
    setLastInput(Date.now());
  };

  // ── what the chrome is doing right now ────────────────────────────────
  const sinceCut = now - cutAt;
  const sinceInput = now - lastInput;
  const showName = sinceCut < NAME_MS;
  const showSentence = sinceInput > SENTENCE_MS && !holding && !altering;
  useEffect(() => {
    if (sinceCut > ENGAGED_MS) setEngaged(true);
  }, [sinceCut]);
  const showActions = engaged && !holding;

  const isServer = effect.preview.kind === "server";
  const proxyUrl = preview.phase === "ready" ? preview.url : undefined;
  // State A: their own footage, untreated, while the reading is still coming.
  const showingSource = isServer && !proxyUrl;

  return (
    <main style={S.page}>
      <div
        style={{ ...S.stage, width: stage.w, height: stage.h }}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
        onContextMenu={(e) => e.preventDefault()}
      >
        {/* ── the image ─────────────────────────────────────────────── */}
        <div style={S.frame}>
          <video
            key={clip}
            ref={videoRef}
            src={clip}
            muted loop playsInline autoPlay preload="auto" aria-hidden="true"
            style={{
              ...S.media, ...FRAMING,
              // Held, or standing in for a reading that has not arrived.
              opacity: holding || showingSource ? 1 : 0,
            }}
          />

          {proxyUrl && (
            <video
              key={proxyUrl}
              ref={proxyRef}
              src={proxyUrl}
              muted loop playsInline autoPlay preload="auto" aria-hidden="true"
              style={{ ...S.media, ...FRAMING, opacity: holding ? 0 : 1 }}
            />
          )}

          {/* The outgoing field, decaying in place. Only ever a trace field. */}
          {departing && departing.effect.preview.kind === "tracefield" && (
            <div key={`out-${departing.key}`} style={{ ...S.layer, opacity: holding ? 0 : 1 }}>
              <FieldStack
                layers={departing.effect.preview.layers}
                video={() => videoRef.current}
                alter={alterById[departing.effect.id] ?? departing.effect.alter?.value ?? 0}
              />
            </div>
          )}

          {effect.preview.kind === "tracefield" && (
            <div key={effect.id} style={{ ...S.layer, opacity: holding ? 0 : 1 }}>
              <FieldStack
                ref={stackRef}
                layers={effect.preview.layers}
                video={() => videoRef.current}
                alter={alter}
              />
            </div>
          )}
        </div>

        {/* ── chrome ────────────────────────────────────────────────── */}
        {chrome && (
          <>
            <div style={{ ...S.top, opacity: showName || altering ? 1 : 0 }}>
              <span style={S.index}>
                {String(i + 1).padStart(2, "0")}
                <span style={{ color: "#3a3a37" }}> / </span>
                {String(effects.length).padStart(2, "0")}
              </span>
              <span style={S.name}>{effect.name}</span>
            </div>

            <p style={{ ...S.sentence, opacity: showSentence ? 1 : 0 }}>{effect.line}</p>

            {/* One truthful line, outside the image, only when it is real. */}
            {preview.phase === "rendering" && preview.totalFrames ? (
              <p style={S.machine}>
                DERIVING &nbsp;FRAME {preview.frame ?? 0}&mdash;{preview.totalFrames}
              </p>
            ) : preview.phase === "failed" ? (
              <p style={S.machine}>NO READING &mdash; {preview.error}</p>
            ) : null}

            <div style={S.bottom}>
              {effect.alter && (
                <button
                  onClick={() => { setAltering((v) => !v); setEngaged(true); setLastInput(Date.now()); }}
                  style={{ ...S.action, color: altering ? "#f0f0ec" : "#6d6d67" }}
                  aria-pressed={altering}
                >
                  alter
                </button>
              )}
              {showActions && (
                <div style={S.actions}>
                  <button style={{ ...S.action, color: "#6d6d67" }}>inspect</button>
                  <button style={{ ...S.action, color: "#f0f0ec" }}>make video</button>
                </div>
              )}
            </div>

            {altering && effect.alter && (
              <div style={S.alterRail}>
                <span style={S.alterLabel}>{effect.alter.label}</span>
                <span style={S.alterValue}>{effect.alter.format(alter)}</span>
                <div style={S.track}>
                  <i
                    style={{
                      ...S.fill,
                      width: `${((alter - effect.alter.min) / (effect.alter.max - effect.alter.min)) * 100}%`,
                    }}
                  />
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {chrome && (
        <p style={S.stats}>
          {stats.layers}L &middot; {stats.cells} cells &middot; {stats.ms}ms &middot;
          swipe {stats.swipeMs}ms &middot; alter {stats.alterMs}ms &middot;
          {isServer ? ` server ${preview.phase}` : " live"}
        </p>
      )}
    </main>
  );
}

const MONO = '"IBM Plex Mono", ui-monospace, monospace';
const SANS = 'var(--font-grotesk), system-ui, sans-serif';

const S: Record<string, React.CSSProperties> = {
  page: { minHeight: "100dvh", background: "#000", display: "flex", justifyContent: "center", alignItems: "flex-start" },
  stage: {
    position: "relative", background: "#000", overflow: "hidden",
    touchAction: "none", userSelect: "none", WebkitUserSelect: "none",
    paddingTop: "env(safe-area-inset-top)",
  },
  frame: { position: "absolute", inset: 0, background: "#000", overflow: "hidden" },
  media: { position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "cover", pointerEvents: "none" },
  layer: { position: "absolute", inset: 0 },

  top: {
    position: "absolute", left: 22, right: 22, top: 22,
    display: "flex", gap: 14, alignItems: "baseline",
    transition: "opacity 160ms linear", pointerEvents: "none",
  },
  index: { font: `400 10px/1 ${MONO}`, letterSpacing: "0.24em", color: "#8d8d86" },
  name: { font: `500 10px/1 ${MONO}`, letterSpacing: "0.26em", color: "#f0f0ec" },

  sentence: {
    position: "absolute", left: 22, right: 60, bottom: 96, margin: 0,
    font: `400 17px/1.35 ${SANS}`, letterSpacing: "-0.01em", color: "#f0f0ec",
    transition: "opacity 420ms linear", pointerEvents: "none",
  },
  machine: {
    position: "absolute", left: 22, bottom: 66, margin: 0,
    font: `400 9px/1 ${MONO}`, letterSpacing: "0.22em", color: "#54544e",
  },

  bottom: {
    position: "absolute", left: 22, right: 22, bottom: 22,
    display: "flex", justifyContent: "space-between", alignItems: "baseline",
  },
  actions: { display: "flex", gap: 18, alignItems: "baseline" },
  action: {
    background: "none", border: 0, padding: "12px 0", margin: "-12px 0",
    minHeight: 44, cursor: "pointer", font: `400 12px/1 ${SANS}`,
  },

  alterRail: {
    position: "absolute", left: 22, right: 22, bottom: 62,
    display: "flex", gap: 12, alignItems: "center", pointerEvents: "none",
  },
  alterLabel: { font: `400 9px/1 ${MONO}`, letterSpacing: "0.22em", textTransform: "uppercase", color: "#6d6d67", flex: "0 0 auto" },
  alterValue: { font: `400 10px/1 ${MONO}`, color: "#f0f0ec", flex: "0 0 auto", fontVariantNumeric: "tabular-nums" },
  track: { position: "relative", flex: "1 1 auto", height: 1, background: "#2a2a28" },
  fill: { position: "absolute", left: 0, top: 0, bottom: 0, background: "#f0f0ec", display: "block" },

  stats: {
    position: "fixed", left: 10, bottom: 6, margin: 0,
    font: `400 9px/1 ${MONO}`, letterSpacing: "0.16em", color: "#2e2e2c",
  },
};
