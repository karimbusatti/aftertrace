"use client";

import { useState } from "react";
import { SequenceTimeline } from "./SequenceTimeline";

type Preset = {
  id: string;
  name: string;
  /** What the effect actually does to the image, factually. */
  description: string;
};

/**
 * Effect curation.
 *
 * Not every effect deserves equal weight. Eight carry the project; the rest
 * are real and usable but live behind one disclosure, so the first screen is a
 * considered selection rather than a wall of 26 equivalent chips.
 *
 * Backend ids are unchanged — this is presentation only.
 */
const FLAGSHIP: Preset[] = [
  { id: "blob_track", name: "Blob Track", description: "Bounding boxes over moving regions" },
  { id: "codenet_overlay", name: "CodeNet", description: "Feature graph, nodes linked by proximity" },
  { id: "point_cloud", name: "Point Cloud", description: "Depth-sorted dot field, audio reactive" },
  { id: "binary_bloom", name: "Binary Bloom", description: "Subject filled with ones and zeroes" },
  { id: "crystallize", name: "Crystallize", description: "Delaunay mesh, flat-shaded facets" },
  { id: "ocular_overload", name: "Ocular", description: "Contrast threshold, eye-region shift" },
  { id: "data_body", name: "Matrix", description: "Glyph grid driven by luminance" },
  { id: "signal_bloom", name: "Signal Bloom", description: "Threshold bloom, heat falloff" },
];

const LAB: Preset[] = [
  { id: "cursor_cloud", name: "Cursor Cloud", description: "Pointer glyph grid" },
  { id: "neon_glow", name: "Neon Glow", description: "Edge outline, cycling hue" },
  { id: "light_trails", name: "Light Trails", description: "Long exposure accumulation" },
  { id: "motion_trace", name: "Motion Flow", description: "Dense optical flow trails" },
  { id: "signal_map", name: "Signal Map", description: "Contour boxes and readouts" },
  { id: "code_shadow", name: "Code Shadow", description: "ASCII density map" },
  { id: "glyph_trace", name: "Glyph Trace", description: "Glyphs along detected edges" },
  { id: "ascii_core", name: "ASCII Core", description: "Fine ASCII grid, white on black" },
  { id: "chromatic_ghost", name: "Chromatic", description: "Channel-separated motion ghosts" },
  { id: "slit_scan", name: "Slit Scan", description: "Time displacement per row" },
  { id: "tv_static", name: "TV Static", description: "Subject replaced with noise" },
  { id: "halftone", name: "Halftone", description: "Black dots, size by luminance" },
  { id: "blacktone", name: "Blacktone", description: "Halftone inverted, soft glow" },
  { id: "ink", name: "Ink", description: "Edge-preserving threshold, pen look" },
  { id: "dither_trace", name: "Dither Trace", description: "Ordered Bayer dither, 1-bit" },
  { id: "contour_trace", name: "Ghost Trace", description: "Canny edges only" },
  { id: "kaleidoscope", name: "Kaleidoscope", description: "Polar mirror, rotating" },
];

const ALL_PRESETS: Preset[] = [...FLAGSHIP, ...LAB];

/** Authored mode names, with the technical label kept for clarity. */
const MODES = [
  { id: "single", name: "Trace", technical: "SINGLE", hint: "One effect for the whole clip." },
  { id: "sequence", name: "Cut", technical: "SEQUENCE", hint: "Effects alternate over time." },
  { id: "overlay", name: "Stack", technical: "OVERLAY", hint: "Effects layered on every frame." },
] as const;

interface PresetPickerProps {
  value: string;
  onChange: (preset: string) => void;
  disabled?: boolean;
  mode: "single" | "sequence" | "overlay";
  onModeChange: (mode: "single" | "sequence" | "overlay") => void;
  sequence: string[];
  onSequenceChange: (seq: string[]) => void;
  maxSlots: number;
  onMaxSlotsChange: (slots: number) => void;
  segmentDuration: number;
  onSegmentDurationChange: (duration: number) => void;
}

function EffectButton({
  preset,
  selected,
  inSequence,
  count,
  disabled,
  onClick,
}: {
  preset: Preset;
  selected: boolean;
  inSequence: boolean;
  count: number;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      aria-pressed={selected || inSequence}
      className={`
        relative flex min-h-[4.5rem] flex-col items-start gap-1 border p-3 text-left
        transition-colors duration-200 disabled:cursor-not-allowed disabled:opacity-35
        ${
          selected
            ? "border-white bg-white text-ink"
            : inSequence
              ? "border-white/60 text-white"
              : "border-line text-white hover:border-white/50"
        }
      `}
    >
      <span className="font-mono text-[11px] uppercase tracking-[0.14em]">
        {preset.name}
      </span>
      <span
        className={`text-[10px] leading-snug ${
          selected ? "text-ink/70" : "text-grey-2"
        }`}
      >
        {preset.description}
      </span>
      {count > 0 && (
        <span className="absolute right-2 top-2 font-mono text-[10px] tabular-nums">
          {count}
        </span>
      )}
    </button>
  );
}

export function PresetPicker({
  value,
  onChange,
  disabled,
  mode,
  onModeChange,
  sequence,
  onSequenceChange,
  maxSlots,
  onMaxSlotsChange,
  segmentDuration,
  onSegmentDurationChange,
}: PresetPickerProps) {
  const [labOpen, setLabOpen] = useState(false);
  const isMulti = mode === "sequence" || mode === "overlay";
  const activeMode = MODES.find((m) => m.id === mode)!;

  const handlePresetClick = (presetId: string) => {
    if (mode === "single") {
      onChange(presetId);
    } else if (sequence.length < maxSlots) {
      onSequenceChange([...sequence, presetId]);
    }
  };

  const handleMaxSlotsChange = (newMax: number) => {
    onMaxSlotsChange(newMax);
    if (sequence.length > newMax) onSequenceChange(sequence.slice(0, newMax));
  };

  const renderGrid = (presets: Preset[]) => (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
      {presets.map((preset) => {
        const count = isMulti
          ? sequence.filter((id) => id === preset.id).length
          : 0;
        return (
          <EffectButton
            key={preset.id}
            preset={preset}
            selected={mode === "single" && value === preset.id}
            inSequence={count > 0}
            count={count}
            disabled={Boolean(disabled) || (isMulti && sequence.length >= maxSlots)}
            onClick={() => handlePresetClick(preset.id)}
          />
        );
      })}
    </div>
  );

  return (
    <div>
      {/* Mode ------------------------------------------------------------ */}
      <div className="flex flex-wrap items-center gap-1">
        {MODES.map((m) => (
          <button
            key={m.id}
            onClick={() => onModeChange(m.id)}
            disabled={disabled}
            aria-pressed={mode === m.id}
            className={`min-h-[44px] border px-4 py-2.5 font-mono text-[11px] uppercase tracking-[0.16em]
                        transition-colors duration-200 disabled:opacity-40
                        ${
                          mode === m.id
                            ? "border-white bg-white text-ink"
                            : "border-line text-grey-1 hover:border-white/50 hover:text-white"
                        }`}
          >
            {m.name}
            <span
              className={`ml-2 text-[9px] tracking-[0.2em] ${
                mode === m.id ? "text-ink/50" : "text-grey-3"
              }`}
            >
              {m.technical}
            </span>
          </button>
        ))}
      </div>
      <p className="meta mt-3">{activeMode.hint}</p>

      {/* Multi-effect controls ------------------------------------------- */}
      {isMulti && (
        <div className="animate-fade mt-6 border-t border-line-soft pt-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <p className="meta-label">
              {mode === "overlay" ? "Layers" : "Steps"}
            </p>
            <div className="flex gap-1">
              {[2, 3, 4, 5].map((num) => (
                <button
                  key={num}
                  onClick={() => handleMaxSlotsChange(num)}
                  disabled={disabled}
                  aria-pressed={maxSlots === num}
                  className={`h-11 w-11 border font-mono text-[11px] tabular-nums
                              transition-colors duration-200 disabled:opacity-40
                              ${
                                maxSlots === num
                                  ? "border-white bg-white text-ink"
                                  : "border-line text-grey-1 hover:border-white/50 hover:text-white"
                              }`}
                >
                  {num}
                </button>
              ))}
            </div>
          </div>

          {mode === "sequence" && (
            <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
              <p className="meta-label">Cut every</p>
              <div className="flex gap-1">
                {[0.25, 0.5, 1, 2].map((dur) => (
                  <button
                    key={dur}
                    onClick={() => onSegmentDurationChange(dur)}
                    disabled={disabled}
                    aria-pressed={segmentDuration === dur}
                    className={`h-11 min-w-[3.5rem] border px-2 font-mono text-[11px] tabular-nums
                                transition-colors duration-200 disabled:opacity-40
                                ${
                                  segmentDuration === dur
                                    ? "border-white bg-white text-ink"
                                    : "border-line text-grey-1 hover:border-white/50 hover:text-white"
                                }`}
                  >
                    {dur}s
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="mt-6">
            <SequenceTimeline
              sequence={sequence}
              presets={ALL_PRESETS}
              onRemove={(index) => {
                const next = [...sequence];
                next.splice(index, 1);
                onSequenceChange(next);
              }}
              maxSlots={maxSlots}
            />
          </div>
        </div>
      )}

      {/* Effects ---------------------------------------------------------- */}
      <div className="mt-8">{renderGrid(FLAGSHIP)}</div>

      <div className="mt-6 border-t border-line-soft pt-5">
        <button
          onClick={() => setLabOpen((v) => !v)}
          aria-expanded={labOpen}
          className="meta transition-colors duration-200 hover:text-white"
        >
          {labOpen ? "− " : "+ "}Lab · {LAB.length} more
        </button>
        {labOpen && <div className="animate-fade mt-5">{renderGrid(LAB)}</div>}
      </div>
    </div>
  );
}
