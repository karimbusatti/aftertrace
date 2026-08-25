"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { UploadZone } from "@/components/UploadZone";
import { PresetPicker } from "@/components/PresetPicker";
import { ResultPanel } from "@/components/ResultPanel";
import { TipsSheet } from "@/components/TipsSheet";
import { processVideo, type ProcessResponse } from "@/lib/api";

// Long enough for a slow render on a big clip, short enough to not hang
// forever if the backend or network genuinely drops the request.
const REQUEST_TIMEOUT_MS = 6 * 60 * 1000;

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preset, setPreset] = useState("blob_track");
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<ProcessResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isTipsOpen, setIsTipsOpen] = useState(false);

  // Sequence / overlay mode state
  const [mode, setMode] = useState<"single" | "sequence" | "overlay">("single");
  const [sequence, setSequence] = useState<string[]>([]);
  const [maxSlots, setMaxSlots] = useState(3);
  const [segmentDuration, setSegmentDuration] = useState(0.5);

  // Tracks the in-flight request so a new submit can cancel a stale one, and
  // so a stale response/error can't clobber state from a newer request.
  const abortRef = useRef<AbortController | null>(null);
  const resultRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const handleSubmit = async () => {
    if (!file) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    setIsLoading(true);
    setError(null);
    setValidationError(null);
    setResult(null);

    // Move the viewport to the machine's output — the point of the interaction.
    requestAnimationFrame(() =>
      resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" })
    );

    try {
      const multiConfig =
        mode === "sequence" || mode === "overlay"
          ? { mode, effects: sequence, segmentDuration }
          : null;

      const response = await processVideo(
        file,
        preset,
        false,
        multiConfig,
        controller.signal
      );
      if (abortRef.current !== controller) return;
      setResult(response);
    } catch (err) {
      if (abortRef.current !== controller) return;
      if (controller.signal.aborted) {
        setError(
          "The render was cancelled after six minutes. Try a shorter clip."
        );
      } else {
        const message =
          err instanceof Error ? err.message : "Something went wrong.";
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

  const handleFileSelect = (selectedFile: File) => {
    setFile(selectedFile);
    setValidationError(null);
  };

  // The server copy is gone. Clear the staged file so the form returns to a
  // clean state — but keep `result` so the panel can stay mounted and show the
  // confirmation that the trace was destroyed.
  const handleDestroyed = useCallback(() => {
    setFile(null);
  }, []);

  const canSubmit =
    file && !isLoading && (mode === "single" || sequence.length > 0);

  const showOutput = Boolean(result || error || isLoading);

  return (
    <main className="min-h-dvh">
      {/* ---------------------------------------------------------------- */}
      {/* Masthead                                                          */}
      {/* ---------------------------------------------------------------- */}
      <header className="flex items-baseline justify-between border-b border-line px-6 py-5 md:px-10">
        <span className="font-mono text-xs uppercase tracking-[0.32em]">
          Aftertrace
        </span>
        <span className="meta-label hidden sm:block">
          Machine vision instrument
        </span>
      </header>

      {/* ---------------------------------------------------------------- */}
      {/* ACT I — OBSERVED                                                  */}
      {/* ---------------------------------------------------------------- */}
      <section className="border-b border-line px-6 py-20 md:px-10 md:py-32">
        <div className="animate-settle">
          <h1
            className="max-w-[16ch] text-[3.25rem] font-semibold leading-[0.92] tracking-tightest
                       sm:text-7xl md:text-8xl lg:text-9xl"
          >
            What the machine keeps
          </h1>

          <div className="mt-12 grid gap-10 md:mt-16 md:grid-cols-12">
            <p className="max-w-xl text-lg leading-relaxed text-grey-1 md:col-span-7 md:text-xl">
              Give it a few seconds of footage. It will follow whatever it can
              hold on to, frame by frame, and show you what survived — and what
              it never understood in the first place.
            </p>
            <div className="md:col-span-4 md:col-start-9">
              <p className="meta-label">Method</p>
              <p className="meta mt-3 leading-relaxed">
                Shi–Tomasi corner detection. Lucas–Kanade optical flow,
                validated forwards and backwards. No recognition. No identity.
                No database.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* ---------------------------------------------------------------- */}
      {/* ACT II — MACHINE: the instrument itself                           */}
      {/* ---------------------------------------------------------------- */}
      <section className="border-b border-line md:grid md:grid-cols-12">
        {/* Source */}
        <div className="border-b border-line px-6 py-10 md:col-span-5 md:border-b-0 md:border-r md:px-10 md:py-14">
          <div className="flex items-baseline justify-between">
            <p className="meta-label">01 — Source</p>
          </div>
          <div className="mt-6">
            <UploadZone
              onFileSelect={handleFileSelect}
              file={file}
              disabled={isLoading}
              error={validationError}
            />
          </div>

          <div className="mt-10 border-t border-line-soft pt-6">
            <p className="meta-label">Retention</p>
            <p className="mt-3 text-sm leading-relaxed text-grey-1">
              Your upload is deleted as soon as it has been read. The rendered
              result is held for 30 minutes so you can watch and download it,
              then deleted automatically — you can also destroy it immediately.
            </p>
          </div>
        </div>

        {/* Transform */}
        <div className="px-6 py-10 md:col-span-7 md:px-10 md:py-14">
          <p className="meta-label">02 — Transform</p>
          <div className="mt-6">
            <PresetPicker
              value={preset}
              onChange={setPreset}
              mode={mode}
              onModeChange={setMode}
              sequence={sequence}
              onSequenceChange={setSequence}
              maxSlots={maxSlots}
              onMaxSlotsChange={setMaxSlots}
              segmentDuration={segmentDuration}
              onSegmentDurationChange={setSegmentDuration}
              disabled={isLoading}
            />
          </div>

          <div className="mt-10 border-t border-line-soft pt-6">
            <button
              onClick={handleSubmit}
              disabled={!canSubmit}
              className="btn btn-solid w-full sm:w-auto"
            >
              {isLoading ? "Working…" : "Create trace"}
            </button>
            <p className="meta mt-4 leading-relaxed">
              Rendered frame by frame on the server. A few seconds of footage
              takes a few seconds to a few minutes, depending on length and
              resolution.
            </p>
          </div>
        </div>
      </section>

      {/* ---------------------------------------------------------------- */}
      {/* ACT III — AFTERTRACE                                              */}
      {/* ---------------------------------------------------------------- */}
      <div ref={resultRef} className="scroll-mt-0">
        {showOutput && (
          <ResultPanel
            result={result}
            error={error}
            isLoading={isLoading}
            onOpenTips={() => setIsTipsOpen(true)}
            onDestroyed={handleDestroyed}
          />
        )}
      </div>

      {/* ---------------------------------------------------------------- */}
      {/* Colophon                                                          */}
      {/* ---------------------------------------------------------------- */}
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

      <TipsSheet isOpen={isTipsOpen} onClose={() => setIsTipsOpen(false)} />
    </main>
  );
}
