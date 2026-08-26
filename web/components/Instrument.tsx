"use client";

import { useEffect, useRef, useState } from "react";
import { FLAGSHIP, LAB, MODES, type ModeId } from "@/lib/effects";
import { useVisiblePlayback } from "@/lib/useVisiblePlayback";
import { apiUnavailableReason } from "@/lib/api";
import { SequenceTimeline } from "./SequenceTimeline";

/**
 * The instrument: the artwork having become a tool.
 *
 * Composition is roughly 2/3 media, 1/3 controls on desktop. The clip you are
 * working on is the largest thing on screen at all times — selecting an effect
 * should never mean losing sight of the footage it will be applied to.
 */

interface InstrumentProps {
  file: File | null;
  onFileSelect: (file: File) => void;
  onClearFile: () => void;

  preset: string;
  onPresetChange: (id: string) => void;

  mode: ModeId;
  onModeChange: (mode: ModeId) => void;

  sequence: string[];
  onSequenceChange: (seq: string[]) => void;
  maxSlots: number;
  onMaxSlotsChange: (n: number) => void;
  segmentDuration: number;
  onSegmentDurationChange: (d: number) => void;

  disabled: boolean;
  canSubmit: boolean;
  onSubmit: () => void;
  error?: string | null;
}

/** Local playback of the user's own clip, so the file becomes the interface. */
function SourceSurface({
  file,
  onChoose,
  onClear,
  disabled,
}: {
  file: File | null;
  onChoose: (f: File) => void;
  onClear: () => void;
  disabled: boolean;
}) {
  const [url, setUrl] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [meta, setMeta] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  useVisiblePlayback(videoRef);

  // Object URLs are revoked when the file changes or the component unmounts —
  // holding them leaks the whole decoded clip.
  useEffect(() => {
    if (!file) {
      setUrl(null);
      setMeta(null);
      return;
    }
    const next = URL.createObjectURL(file);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [file]);

  const accept = (f: File | undefined) => {
    if (!f || !f.type.startsWith("video/") || disabled) return;
    onChoose(f);
  };

  if (!file) {
    return (
      <label
        htmlFor="clip-input"
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          accept(e.dataTransfer.files[0]);
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          setDragging(false);
        }}
        className={`flex aspect-video w-full cursor-pointer flex-col justify-end border border-dashed p-6
                    transition-colors duration-200 md:p-8
                    focus-within:outline focus-within:outline-2 focus-within:outline-white
                    ${dragging ? "border-white bg-surface" : "border-line hover:border-white/40"}
                    ${disabled ? "cursor-not-allowed opacity-40" : ""}`}
      >
        <input
          id="clip-input"
          type="file"
          accept="video/*"
          className="sr-only"
          disabled={disabled}
          onChange={(e) => accept(e.target.files?.[0])}
        />
        <p className="meta-label">Source</p>
        <p className="mt-3 text-2xl tracking-tightest md:text-4xl">
          Drop a clip
        </p>
        <p className="meta mt-3 leading-relaxed">
          Accepts up to 4K, up to 60 seconds. Rendered and returned at 1080p.
        </p>
      </label>
    );
  }

  return (
    <div className="relative">
      <video
        ref={videoRef}
        src={url ?? undefined}
        muted
        loop
        autoPlay
        playsInline
        onLoadedMetadata={(e) => {
          const v = e.currentTarget;
          setMeta(
            `${v.videoWidth}×${v.videoHeight} · ${v.duration.toFixed(1)}s · ${(
              file.size /
              (1024 * 1024)
            ).toFixed(1)}MB`
          );
        }}
        className="block aspect-video w-full bg-ink object-contain"
      />
      {/*
        Overlay labels sit on top of arbitrary footage — bright frames made
        white text unreadable. A short bottom gradient guarantees legibility
        without introducing a panel.
      */}
      <div
        aria-hidden
        className="pointer-events-none absolute inset-x-0 bottom-0 h-36 bg-gradient-to-t from-ink via-ink/75 to-transparent"
      />
      <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between p-4 md:p-5">
        <div>
          <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-white">
            Your clip
          </p>
          {meta && (
            <p className="mt-1.5 font-mono text-[10px] tracking-[0.14em] text-grey-1">
              {meta}
            </p>
          )}
        </div>
        <label
          htmlFor="clip-input"
          className="pointer-events-auto cursor-pointer border border-line px-3 py-2
                     font-mono text-[10px] uppercase tracking-[0.18em]
                     transition-colors duration-200 hover:border-white hover:bg-white hover:text-ink"
        >
          Change
          <input
            id="clip-input"
            type="file"
            accept="video/*"
            className="sr-only"
            disabled={disabled}
            onChange={(e) => accept(e.target.files?.[0])}
          />
        </label>
      </div>
    </div>
  );
}

export function Instrument(props: InstrumentProps) {
  const {
    file, onFileSelect, onClearFile,
    preset, onPresetChange,
    mode, onModeChange,
    sequence, onSequenceChange,
    maxSlots, onMaxSlotsChange,
    segmentDuration, onSegmentDurationChange,
    disabled, canSubmit, onSubmit, error,
  } = props;

  const [labOpen, setLabOpen] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  // Resolved on the client only — it depends on window.location, so it cannot
  // be computed during SSR without producing a hydration mismatch.
  const [noRenderer, setNoRenderer] = useState<string | null>(null);
  useEffect(() => setNoRenderer(apiUnavailableReason()), []);
  const isMulti = mode === "sequence" || mode === "overlay";
  const activeMode = MODES.find((m) => m.id === mode)!;

  const pick = (id: string) => {
    if (mode === "single") onPresetChange(id);
    else if (sequence.length < maxSlots) onSequenceChange([...sequence, id]);
  };

  const effectList = (list: typeof FLAGSHIP) => (
    <ul>
      {list.map((effect) => {
        const count = isMulti
          ? sequence.filter((id) => id === effect.id).length
          : 0;
        const selected = mode === "single" && preset === effect.id;
        return (
          <li key={effect.id}>
            <button
              onClick={() => pick(effect.id)}
              disabled={disabled || (isMulti && sequence.length >= maxSlots)}
              aria-pressed={selected || count > 0}
              className={`group flex w-full items-baseline justify-between gap-3 border-b border-line-faint
                          py-2.5 text-left transition-colors duration-200
                          disabled:cursor-not-allowed disabled:opacity-35
                          ${selected || count > 0 ? "text-white" : "text-grey-2 hover:text-white"}`}
            >
              <span className="flex items-baseline gap-2.5">
                <span
                  aria-hidden
                  className={`inline-block h-px w-3 shrink-0 transition-colors duration-200 ${
                    selected || count > 0 ? "bg-white" : "bg-grey-3 group-hover:bg-white"
                  }`}
                />
                <span className="font-mono text-[11px] uppercase tracking-[0.14em]">
                  {effect.name}
                </span>
              </span>
              {count > 0 && (
                <span className="font-mono text-[10px] tabular-nums">×{count}</span>
              )}
            </button>
          </li>
        );
      })}
    </ul>
  );

  const controls = (
    <>
        {/* Mode */}
        <div>
          <p className="meta-label">Mode</p>
          <div className="mt-4 grid grid-cols-3 gap-1">
            {MODES.map((m) => (
              <button
                key={m.id}
                onClick={() => onModeChange(m.id)}
                disabled={disabled}
                aria-pressed={mode === m.id}
                className={`min-h-[44px] border px-2 py-2 font-mono text-[10px] uppercase tracking-[0.12em]
                            transition-colors duration-200 disabled:opacity-40
                            ${
                              mode === m.id
                                ? "border-white bg-white text-ink"
                                : "border-line text-grey-1 hover:border-white/50 hover:text-white"
                            }`}
              >
                {m.name}
              </button>
            ))}
          </div>
          <p className="meta mt-3 leading-relaxed">{activeMode.hint}</p>
        </div>
  
        {/* Composition (multi-effect only) */}
        {isMulti && (
          <div className="animate-fade mt-8 border-t border-line-soft pt-6">
            <div className="flex items-center justify-between">
              <p className="meta-label">
                {mode === "overlay" ? "Layers" : "Steps"}
              </p>
              <div className="flex gap-1">
                {[2, 3, 4, 5].map((n) => (
                  <button
                    key={n}
                    onClick={() => {
                      onMaxSlotsChange(n);
                      if (sequence.length > n) onSequenceChange(sequence.slice(0, n));
                    }}
                    disabled={disabled}
                    aria-pressed={maxSlots === n}
                    className={`h-9 w-9 border font-mono text-[10px] tabular-nums
                                transition-colors duration-200 disabled:opacity-40
                                ${
                                  maxSlots === n
                                    ? "border-white bg-white text-ink"
                                    : "border-line text-grey-1 hover:border-white/50"
                                }`}
                  >
                    {n}
                  </button>
                ))}
              </div>
            </div>
  
            {mode === "sequence" && (
              <div className="mt-4 flex items-center justify-between">
                <p className="meta-label">Cut every</p>
                <div className="flex gap-1">
                  {[0.25, 0.5, 1, 2].map((d) => (
                    <button
                      key={d}
                      onClick={() => onSegmentDurationChange(d)}
                      disabled={disabled}
                      aria-pressed={segmentDuration === d}
                      className={`h-9 min-w-[2.9rem] border px-1 font-mono text-[10px] tabular-nums
                                  transition-colors duration-200 disabled:opacity-40
                                  ${
                                    segmentDuration === d
                                      ? "border-white bg-white text-ink"
                                      : "border-line text-grey-1 hover:border-white/50"
                                  }`}
                    >
                      {d}s
                    </button>
                  ))}
                </div>
              </div>
            )}
  
            <div className="mt-5">
              <SequenceTimeline
                sequence={sequence}
                presets={[...FLAGSHIP, ...LAB]}
                onRemove={(i) => {
                  const next = [...sequence];
                  next.splice(i, 1);
                  onSequenceChange(next);
                }}
                maxSlots={maxSlots}
              />
            </div>
          </div>
        )}
  
        {/* Effects */}
        <div className="mt-8 border-t border-line-soft pt-6">
          <p className="meta-label">Vision system</p>
          <div className="mt-4">{effectList(FLAGSHIP)}</div>
          <button
            onClick={() => setLabOpen((v) => !v)}
            aria-expanded={labOpen}
            className="meta mt-4 transition-colors duration-200 hover:text-white"
          >
            {labOpen ? "− " : "+ "}All experiments · {LAB.length}
          </button>
          {labOpen && <div className="animate-fade mt-3">{effectList(LAB)}</div>}
        </div>
  
        {/* Run */}
        <div className="mt-8 border-t border-line-soft pt-6">
          <button
            onClick={onSubmit}
            disabled={!canSubmit || Boolean(noRenderer)}
            className="btn btn-solid w-full"
          >
            {disabled ? "Working…" : "Create trace"}
          </button>
          {noRenderer && (
            <p className="meta mt-4 leading-relaxed text-grey-1">{noRenderer}</p>
          )}
          {error && (
            <p className="mt-4 text-sm leading-relaxed text-alert">{error}</p>
          )}
          <p className="meta mt-4 leading-relaxed">
            Your upload is deleted once read. The result is held 30 minutes, then
            deleted automatically.
          </p>
        </div>
    </>
  );

  return (
    <section className="border-t border-line lg:grid lg:grid-cols-12">
      {/* Media workspace — the largest thing on screen. */}
      <div className="border-b border-line lg:col-span-8 lg:border-b-0 lg:border-r xl:col-span-9">
        <SourceSurface
          file={file}
          onChoose={onFileSelect}
          onClear={onClearFile}
          disabled={disabled}
        />
      </div>

      {/* Control system — sparse. Inline on desktop, in a drawer on mobile. */}
      <div className="hidden flex-col px-6 py-8 lg:col-span-4 lg:flex lg:px-7 xl:col-span-3">
        {controls}
      </div>

      {/*
        Mobile: a bottom drawer instead of a stacked column.

        Stacking put CREATE TRACE below a screen of options, so the primary
        action was never reachable with a thumb. Collapsed, the bar shows the
        current selection and the action; expanded, it becomes the full control
        set in a sheet. Safe-area padding keeps it clear of the home indicator.
      */}
      <div className="lg:hidden">
        <div className="fixed inset-x-0 bottom-0 z-30 border-t border-line bg-ink pb-[env(safe-area-inset-bottom)]">
          <div className="flex items-center gap-3 px-4 py-3">
            <button
              onClick={() => setDrawerOpen(true)}
              className="min-w-0 flex-1 border border-line px-3 py-3 text-left transition-colors duration-200 hover:border-white/50"
              aria-expanded={drawerOpen}
            >
              <span className="meta-label block">{activeMode.name}</span>
              <span className="mt-1 block truncate font-mono text-[11px] uppercase tracking-[0.14em]">
                {isMulti
                  ? `${sequence.length}/${maxSlots} selected`
                  : FLAGSHIP.concat(LAB).find((e) => e.id === preset)?.name ??
                    preset}
              </span>
            </button>
            <button
              onClick={onSubmit}
              disabled={!canSubmit || Boolean(noRenderer)}
              className="btn btn-solid shrink-0"
            >
              {disabled ? "Working…" : "Create"}
            </button>
          </div>
        </div>

        {drawerOpen && (
          <div className="fixed inset-0 z-40">
            <div
              className="absolute inset-0 bg-ink/90"
              onClick={() => setDrawerOpen(false)}
              aria-hidden
            />
            <div
              role="dialog"
              aria-modal="true"
              aria-label="Trace controls"
              className="animate-settle absolute inset-x-0 bottom-0 max-h-[88dvh] overflow-y-auto
                         border-t border-line bg-ink px-6 pb-[max(1.5rem,env(safe-area-inset-bottom))] pt-5"
            >
              <div className="mb-6 flex items-center justify-between">
                <p className="meta-label">Controls</p>
                <button
                  onClick={() => setDrawerOpen(false)}
                  className="meta transition-colors duration-200 hover:text-white"
                >
                  Done
                </button>
              </div>
              {controls}
            </div>
          </div>
        )}
      </div>

      {/* Keeps the last of the page clear of the fixed bar. */}
      <div aria-hidden className="h-24 lg:hidden" />
    </section>
  );
}
