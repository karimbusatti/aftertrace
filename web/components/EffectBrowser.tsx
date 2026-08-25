"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useVisiblePlayback } from "@/lib/useVisiblePlayback";
import {
  FLAGSHIP,
  LAB,
  SOURCE_PREVIEW,
  previewSources,
  type EffectDef,
} from "@/lib/effects";

/**
 * See the effect before you spend minutes rendering one.
 *
 * One dominant surface plus a sparse list. Hover, focus or tap a name and the
 * surface becomes that effect — the same source frame transformed, which is the
 * comparison the whole project is about.
 *
 * The loops are pre-rendered by backend/tools/make_previews.py using the real
 * pipeline, so nothing here is a mock-up and nothing triggers a server render.
 */

interface EffectBrowserProps {
  /** Currently committed selection (used when this drives the instrument). */
  value?: string;
  onChange?: (id: string) => void;
}

const ORIGINAL_ID = "__source__";

export function EffectBrowser({ value, onChange }: EffectBrowserProps) {
  // What the surface is showing right now. Starts on the untouched source so
  // the first thing anyone sees is the "before".
  const [shown, setShown] = useState<string>(ORIGINAL_ID);
  const [labOpen, setLabOpen] = useState(false);
  const [ready, setReady] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  useVisiblePlayback(videoRef);

  const isOriginal = shown === ORIGINAL_ID;
  const current: EffectDef | undefined = isOriginal
    ? undefined
    : [...FLAGSHIP, ...LAB].find((e) => e.id === shown);

  const media = isOriginal
    ? { video: SOURCE_PREVIEW.video, poster: SOURCE_PREVIEW.poster }
    : previewSources(shown);

  // Swap source without tearing down the element, so the surface never flashes.
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    setReady(false);
    el.load();
    const play = () => {
      el.play().catch(() => {
        /* autoplay can be refused; the poster remains, which is fine */
      });
    };
    play();
  }, [shown]);

  const show = useCallback((id: string) => setShown(id), []);

  const commit = useCallback(
    (id: string) => {
      setShown(id);
      onChange?.(id);
    },
    [onChange]
  );

  const renderRow = (effect: EffectDef) => {
    const isShown = shown === effect.id;
    const isSelected = value === effect.id;
    return (
      <li key={effect.id}>
        <button
          onMouseEnter={() => effect.hasPreview && show(effect.id)}
          onFocus={() => effect.hasPreview && show(effect.id)}
          onClick={() => commit(effect.id)}
          aria-pressed={isSelected}
          className={`group flex w-full items-baseline justify-between gap-4 border-b border-line-faint
                      py-3 text-left transition-colors duration-200
                      ${isShown ? "text-white" : "text-grey-2 hover:text-white"}`}
        >
          <span className="flex items-baseline gap-3">
            {/* A mark, not an icon: present only for the active row. */}
            <span
              aria-hidden
              className={`inline-block h-px w-4 shrink-0 transition-all duration-200 ${
                isShown ? "bg-white" : "bg-grey-3 group-hover:bg-white"
              }`}
            />
            <span className="font-mono text-[11px] uppercase tracking-[0.16em]">
              {effect.name}
            </span>
          </span>
          <span className="hidden text-[10px] leading-snug text-grey-3 sm:block">
            {effect.description}
          </span>
          {isSelected && (
            <span className="font-mono text-[9px] tracking-[0.2em] text-white">
              SELECTED
            </span>
          )}
        </button>
      </li>
    );
  };

  return (
    <div className="md:grid md:grid-cols-12">
      {/* Surface ---------------------------------------------------------- */}
      <div className="relative border-b border-line md:col-span-8 md:border-b-0 md:border-r">
        <div className="relative bg-ink">
          <video
            ref={videoRef}
            poster={media.poster}
            muted
            loop
            playsInline
            preload="metadata"
            onCanPlay={() => setReady(true)}
            aria-label={
              isOriginal
                ? "Unprocessed source clip"
                : `${current?.name} applied to the source clip`
            }
            className="block aspect-video w-full bg-ink object-cover"
          >
            <source src={media.video} type="video/mp4" />
          </video>

          {/* Keeps the readout legible over bright effect output. */}
          <div
            aria-hidden
            className="pointer-events-none absolute inset-x-0 bottom-0 h-36 bg-gradient-to-t from-ink via-ink/75 to-transparent"
          />

          {/* Readout sits on the media, bottom-left, tiny. */}
          <div className="pointer-events-none absolute bottom-0 left-0 p-4 md:p-5">
            <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-white">
              {isOriginal ? SOURCE_PREVIEW.name : current?.name}
            </p>
            <p className="mt-1.5 font-mono text-[10px] tracking-[0.14em] text-grey-1">
              {isOriginal ? SOURCE_PREVIEW.description : current?.description}
            </p>
          </div>

          {!ready && (
            <div className="pointer-events-none absolute right-0 top-0 p-4 md:p-5">
              <span className="meta-label">Loading</span>
            </div>
          )}
        </div>
      </div>

      {/* Selector --------------------------------------------------------- */}
      <div className="px-6 py-8 md:col-span-4 md:px-8">
        <p className="meta-label">Vision systems</p>

        <ul className="mt-5">
          <li>
            <button
              onMouseEnter={() => show(ORIGINAL_ID)}
              onFocus={() => show(ORIGINAL_ID)}
              onClick={() => show(ORIGINAL_ID)}
              className={`group flex w-full items-baseline justify-between gap-4 border-b border-line-faint
                          py-3 text-left transition-colors duration-200
                          ${isOriginal ? "text-white" : "text-grey-2 hover:text-white"}`}
            >
              <span className="flex items-baseline gap-3">
                <span
                  aria-hidden
                  className={`inline-block h-px w-4 shrink-0 transition-all duration-200 ${
                    isOriginal ? "bg-white" : "bg-grey-3 group-hover:bg-white"
                  }`}
                />
                <span className="font-mono text-[11px] uppercase tracking-[0.16em]">
                  Original
                </span>
              </span>
              <span className="hidden text-[10px] text-grey-3 sm:block">
                Unprocessed
              </span>
            </button>
          </li>
          {FLAGSHIP.map(renderRow)}
        </ul>

        <div className="mt-6">
          <button
            onClick={() => setLabOpen((v) => !v)}
            aria-expanded={labOpen}
            className="meta transition-colors duration-200 hover:text-white"
          >
            {labOpen ? "− " : "+ "}All experiments · {LAB.length}
          </button>
          {labOpen && (
            <>
              <p className="meta mt-4 leading-relaxed text-grey-3">
                No pre-rendered preview for these yet — they render on your clip.
              </p>
              <ul className="animate-fade mt-3">{LAB.map(renderRow)}</ul>
            </>
          )}
        </div>

        {/*
          No call to action here on purpose. The invitation lives in the
          section immediately below, so there is exactly one — two identical
          buttons a screen apart read as an oversight, not emphasis.
        */}
      </div>
    </div>
  );
}
