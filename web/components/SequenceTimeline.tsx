"use client";

interface SequenceTimelineProps {
  sequence: string[];
  presets: { id: string; name: string }[];
  onRemove: (index: number) => void;
  maxSlots: number;
}

/**
 * The chain of effects, as a strip of slots.
 *
 * Previously animated with framer-motion spring transitions on add/remove.
 * That motion said nothing about the work — it was decoration — so it is gone,
 * along with the dependency's cost on this path. Slots simply appear.
 */
export function SequenceTimeline({
  sequence,
  presets,
  onRemove,
  maxSlots,
}: SequenceTimelineProps) {
  const nameFor = (id: string) => presets.find((p) => p.id === id)?.name ?? id;
  const emptyCount = Math.max(0, maxSlots - sequence.length);

  return (
    <div>
      <div className="flex items-baseline justify-between">
        <p className="meta-label">
          Chain {sequence.length}/{maxSlots}
        </p>
        {sequence.length === 0 && (
          <p className="meta text-grey-3">Select effects below</p>
        )}
      </div>

      <ol
        className="mt-3 grid gap-1"
        style={{ gridTemplateColumns: `repeat(${maxSlots}, minmax(0, 1fr))` }}
      >
        {sequence.map((effectId, index) => (
          <li key={`${effectId}-${index}`} className="relative">
            <button
              onClick={() => onRemove(index)}
              aria-label={`Remove ${nameFor(effectId)} from position ${index + 1}`}
              className="flex h-14 w-full flex-col items-center justify-center gap-1 border border-line
                         px-1 transition-colors duration-200 hover:border-alert hover:text-alert"
            >
              <span className="font-mono text-[9px] tabular-nums text-grey-3">
                {index + 1}
              </span>
              <span className="w-full truncate px-1 text-center text-[10px] leading-tight">
                {nameFor(effectId)}
              </span>
            </button>
          </li>
        ))}

        {Array.from({ length: emptyCount }).map((_, i) => (
          <li
            key={`empty-${i}`}
            aria-hidden
            className="h-14 border border-dashed border-line-faint"
          />
        ))}
      </ol>
    </div>
  );
}
