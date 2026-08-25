"use client";

import { useId, useState } from "react";

/**
 * Where the machine kept hold, across the clip.
 *
 * Two measured series per bucket, both from the analyser:
 *   hold - features held that moment, as a fraction of capacity
 *   age  - how long it had been holding them, against the 2s reference
 *
 * This is NOT recognition confidence and the label says so. It is a picture of
 * where trackable structure existed and survived.
 */

export interface TimelineBucket {
  t: number;
  hold: number;
  age: number;
}

export function PersistenceTimeline({
  buckets,
  durationSeconds,
  referenceSeconds,
}: {
  buckets: TimelineBucket[];
  durationSeconds: number;
  referenceSeconds: number;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const gradientId = useId();

  if (!buckets.length) return null;

  const W = 1000;
  const H = 120;

  const x = (i: number) => (i / Math.max(1, buckets.length - 1)) * W;
  const yAge = (v: number) => H - v * H;

  const areaPath =
    `M 0 ${H} ` +
    buckets.map((b, i) => `L ${x(i).toFixed(2)} ${yAge(b.age).toFixed(2)}`).join(" ") +
    ` L ${W} ${H} Z`;

  const linePath = buckets
    .map((b, i) => `${i === 0 ? "M" : "L"} ${x(i).toFixed(2)} ${yAge(b.age).toFixed(2)}`)
    .join(" ");

  const active = hover !== null ? buckets[hover] : null;

  const fmt = (s: number) => {
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return `${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
  };

  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <p className="meta-label">Where the machine kept hold</p>
        <p className="meta text-grey-3">
          Feature persistence, not recognition confidence
        </p>
      </div>

      <div
        className="relative mt-5"
        onPointerLeave={() => setHover(null)}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          const ratio = (e.clientX - r.left) / r.width;
          const i = Math.round(ratio * (buckets.length - 1));
          setHover(Math.max(0, Math.min(buckets.length - 1, i)));
        }}
      >
        <svg
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="none"
          className="block h-[120px] w-full"
          role="img"
          aria-label={`Feature persistence across ${fmt(durationSeconds)} of footage.`}
        >
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="white" stopOpacity="0.22" />
              <stop offset="100%" stopColor="white" stopOpacity="0.02" />
            </linearGradient>
          </defs>

          {/* Bars: how much was held at that moment. */}
          {buckets.map((b, i) => {
            const bw = W / buckets.length;
            const bh = Math.max(1, b.hold * H);
            return (
              <rect
                key={i}
                x={i * bw}
                y={H - bh}
                width={Math.max(1, bw - 1.5)}
                height={bh}
                fill="white"
                opacity={hover === i ? 0.55 : 0.14}
              />
            );
          })}

          {/* Line: how long it had been holding. */}
          <path d={areaPath} fill={`url(#${gradientId})`} />
          <path
            d={linePath}
            fill="none"
            stroke="white"
            strokeWidth="1.5"
            vectorEffect="non-scaling-stroke"
          />

          {hover !== null && (
            <line
              x1={x(hover)}
              x2={x(hover)}
              y1={0}
              y2={H}
              stroke="white"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
              opacity="0.6"
            />
          )}
        </svg>

        <div className="mt-2 flex items-baseline justify-between">
          <span className="meta text-grey-3">00:00</span>
          {active ? (
            <span className="font-mono text-[10px] tabular-nums tracking-[0.14em] text-white">
              {fmt(active.t)} · held {Math.round(active.hold * 100)}% · survived{" "}
              {(active.age * referenceSeconds).toFixed(1)}s
            </span>
          ) : (
            <span className="meta text-grey-3">
              Bars: features held · Line: how long they survived
            </span>
          )}
          <span className="meta text-grey-3">{fmt(durationSeconds)}</span>
        </div>
      </div>
    </div>
  );
}
