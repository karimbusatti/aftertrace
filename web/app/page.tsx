"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Observer } from "@/components/Observer";
import { Wordmark } from "@/components/Wordmark";
import { EffectBrowser } from "@/components/EffectBrowser";
import { Instrument } from "@/components/Instrument";
import { Working } from "@/components/Working";
import { ResultPanel } from "@/components/ResultPanel";
import { TipsSheet } from "@/components/TipsSheet";
import { renderVideo, type ProcessResponse, type RenderProgress } from "@/lib/api";
import type { ModeId } from "@/lib/effects";

const REQUEST_TIMEOUT_MS = 8 * 60 * 1000;

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preset, setPreset] = useState("blob_track");
  const [isLoading, setIsLoading] = useState(false);
  const [progress, setProgress] = useState<RenderProgress | null>(null);
  const [result, setResult] = useState<ProcessResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isTipsOpen, setIsTipsOpen] = useState(false);

  // The instrument stays out of the way until asked for. Discovery first.
  const [instrumentOpen, setInstrumentOpen] = useState(false);

  const [mode, setMode] = useState<ModeId>("single");
  const [sequence, setSequence] = useState<string[]>([]);
  const [maxSlots, setMaxSlots] = useState(3);
  const [segmentDuration, setSegmentDuration] = useState(0.5);

  const abortRef = useRef<AbortController | null>(null);
  const instrumentRef = useRef<HTMLDivElement | null>(null);
  const outputRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const revealInstrument = useCallback(() => {
    setInstrumentOpen(true);
    requestAnimationFrame(() =>
      instrumentRef.current?.scrollIntoView({ behavior: "smooth", block: "start" })
    );
  }, []);

  // Choosing an effect in the browser arms the instrument with it.
  const handleBrowserChange = useCallback((id: string) => {
    setPreset(id);
    setMode("single");
  }, []);

  const handleSubmit = async () => {
    if (!file) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    setIsLoading(true);
    setProgress(null);
    setError(null);
    setValidationError(null);
    setResult(null);

    requestAnimationFrame(() =>
      outputRef.current?.scrollIntoView({ behavior: "smooth", block: "start" })
    );

    try {
      const multiConfig =
        mode === "sequence" || mode === "overlay"
          ? { mode, effects: sequence, segmentDuration }
          : null;

      const response = await renderVideo(
        file,
        preset,
        false,
        multiConfig,
        (p) => {
          if (abortRef.current === controller) setProgress(p);
        },
        controller.signal
      );
      if (abortRef.current !== controller) return;
      setResult(response);
    } catch (err) {
      if (abortRef.current !== controller) return;
      if (controller.signal.aborted) {
        setError("The render was cancelled after eight minutes. Try a shorter clip.");
      } else {
        const message = err instanceof Error ? err.message : "Something went wrong.";
        if (message.includes("too heavy") || message.includes("too large")) {
          setValidationError(message);
        } else {
          setError(message);
        }
      }
    } finally {
      clearTimeout(timeoutId);
      if (abortRef.current === controller) setIsLoading(false);
    }
  };

  const handleDestroyed = useCallback(() => setFile(null), []);

  const canSubmit = Boolean(
    file && !isLoading && (mode === "single" || sequence.length > 0)
  );
  const showOutput = Boolean(result || error || isLoading);

  return (
    <main className="min-h-dvh">
      <Observer />

      {/* Masthead -------------------------------------------------------- */}
      <header className="flex items-baseline justify-between border-b border-line px-6 py-5 md:px-10">
        <Wordmark />
        <span className="meta-label hidden sm:block">Machine vision study</span>
      </header>

      {/* ACT I — OBSERVED -------------------------------------------------- */}
      <section className="border-b border-line px-6 py-24 md:px-10 md:py-36 lg:py-44">
        <h1
          className="max-w-[14ch] text-[3.5rem] font-semibold leading-[0.86] tracking-tightest
                     sm:text-8xl md:text-9xl lg:text-[10rem] xl:text-[12rem]"
        >
          See what cameras see
        </h1>

        <div className="mt-14 grid gap-10 md:mt-20 md:grid-cols-12">
          <p className="max-w-xl text-lg leading-relaxed text-grey-1 md:col-span-6 md:text-xl">
            Not a filter. An instrument for looking at what a machine extracts
            from a moving image — and what it never understood in the first
            place.
          </p>
          <div className="md:col-span-4 md:col-start-9">
            <p className="meta-label">Method</p>
            <p className="meta mt-3 leading-relaxed">
              Shi–Tomasi corner detection. Lucas–Kanade optical flow, validated
              both directions. No recognition. No identity. No database.
            </p>
          </div>
        </div>
      </section>

      {/* ACT II — DISCOVERY ------------------------------------------------ */}
      <section className="border-b border-line">
        <div className="flex items-baseline justify-between px-6 py-5 md:px-10">
          <p className="meta-label">Vision systems</p>
          <p className="meta hidden sm:block">
            Hover a system to apply it to the same clip
          </p>
        </div>
        <EffectBrowser
          value={instrumentOpen ? preset : undefined}
          onChange={handleBrowserChange}
        />
      </section>

      {/* ACT III — CONTROL ------------------------------------------------- */}
      <div ref={instrumentRef}>
        {instrumentOpen ? (
          <Instrument
            file={file}
            onFileSelect={(f) => {
              setFile(f);
              setValidationError(null);
            }}
            onClearFile={() => setFile(null)}
            preset={preset}
            onPresetChange={setPreset}
            mode={mode}
            onModeChange={setMode}
            sequence={sequence}
            onSequenceChange={setSequence}
            maxSlots={maxSlots}
            onMaxSlotsChange={setMaxSlots}
            segmentDuration={segmentDuration}
            onSegmentDurationChange={setSegmentDuration}
            disabled={isLoading}
            canSubmit={canSubmit}
            onSubmit={handleSubmit}
            error={validationError}
          />
        ) : (
          <section className="border-t border-line px-6 py-16 md:px-10 md:py-20">
            <div className="flex flex-col justify-between gap-8 md:flex-row md:items-end">
              <div className="max-w-xl">
                <p className="meta-label">Your turn</p>
                <p className="mt-4 text-2xl leading-tight tracking-tightest md:text-4xl">
                  Run one of these over your own footage.
                </p>
              </div>
              <button onClick={revealInstrument} className="btn btn-solid shrink-0">
                Use my clip
              </button>
            </div>
          </section>
        )}
      </div>

      {/* ACT IV — REVELATION ----------------------------------------------- */}
      <div ref={outputRef}>
        {showOutput &&
          (isLoading ? (
            <Working progress={progress} />
          ) : (
            <ResultPanel
              result={result}
              error={error}
              onOpenTips={() => setIsTipsOpen(true)}
              onDestroyed={handleDestroyed}
            />
          ))}
      </div>

      {/* Colophon ---------------------------------------------------------- */}
      <footer className="border-t border-line px-6 py-10 md:px-10">
        <div className="flex flex-col justify-between gap-6 sm:flex-row sm:items-baseline">
          <p className="meta max-w-md leading-relaxed">
            Aftertrace measures how long generic image features can be followed.
            It does not recognise faces or identify anyone.
          </p>
          <p className="meta">
            <a
              href="https://instagram.com/thechildofvenus"
              target="_blank"
              rel="noopener noreferrer"
              className="transition-colors duration-200 hover:text-white"
            >
              Karim Busatti
            </a>
          </p>
        </div>
      </footer>

      <TipsSheet
        isOpen={isTipsOpen}
        onClose={() => setIsTipsOpen(false)}
        analysis={result?.metadata.analysis ?? null}
      />
    </main>
  );
}
