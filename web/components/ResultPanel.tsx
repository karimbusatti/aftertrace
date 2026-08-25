"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ProcessResponse, DeletionReport } from "@/lib/api";
import { getDownloadUrl, getTraceStatus, destroyTrace } from "@/lib/api";
import {
  contextNotes,
  getPersistenceBand,
  methodology,
  statDefinitions,
} from "@/lib/copy";

interface ResultPanelProps {
  result: ProcessResponse | null;
  error: string | null;
  isLoading: boolean;
  onOpenTips: () => void;
  onDestroyed: () => void;
}

/* -------------------------------------------------------------------------- */
/* Working state                                                              */
/* -------------------------------------------------------------------------- */

/**
 * Deliberately shows elapsed time and nothing else.
 *
 * The previous version invented stage names ("isolating subject", "encoding")
 * and a progress bar derived from a timer, with no connection to what the
 * backend was actually doing. The render is a single opaque call — we cannot
 * see inside it, so we do not pretend to.
 */
function Working() {
  const [elapsed, setElapsed] = useState(0);
  const [noteIndex, setNoteIndex] = useState(() =>
    Math.floor(Math.random() * contextNotes.length)
  );

  useEffect(() => {
    const started = Date.now();
    const id = setInterval(() => setElapsed((Date.now() - started) / 1000), 100);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    const id = setInterval(
      () => setNoteIndex((i) => (i + 1) % contextNotes.length),
      9000
    );
    return () => clearInterval(id);
  }, []);

  const note = contextNotes[noteIndex];

  return (
    <section
      className="relative overflow-hidden border-t border-line"
      aria-live="polite"
      aria-busy="true"
    >
      {/* A single scan line. The only motion, and it means "working". */}
      <div
        aria-hidden
        className="pointer-events-none absolute inset-x-0 top-0 h-px
                   bg-gradient-to-r from-transparent via-white/50 to-transparent
                   animate-scan"
      />

      <div className="px-6 py-16 md:px-10 md:py-24">
        <p className="meta-label">Machine working</p>

        <p className="mt-6 font-mono text-5xl tabular-nums tracking-tightest md:text-7xl">
          {elapsed.toFixed(1)}
          <span className="ml-2 text-lg text-grey-2 md:text-2xl">s</span>
        </p>

        <p className="meta mt-6 max-w-md leading-relaxed">
          Reading the clip frame by frame. No progress estimate is shown because
          the renderer does not report one.
        </p>

        <div className="mt-14 max-w-xl border-t border-line-soft pt-6">
          <p className="meta-label">External context, not this clip</p>
          <p
            key={noteIndex}
            className="animate-fade mt-4 text-sm leading-relaxed text-grey-1"
          >
            {note.text}
          </p>
          <p className="meta mt-3 text-grey-3">{note.source}</p>
        </div>
      </div>
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* Statistic                                                                  */
/* -------------------------------------------------------------------------- */

function Stat({
  value,
  label,
  definitionKey,
}: {
  value: string;
  label: string;
  definitionKey: string;
}) {
  return (
    <div className="border-t border-line-soft pt-4">
      <p className="font-mono text-2xl tabular-nums leading-none md:text-3xl">
        {value}
      </p>
      <p className="meta mt-3" title={statDefinitions[definitionKey]}>
        {label}
      </p>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Trace lifecycle                                                            */
/* -------------------------------------------------------------------------- */

function formatCountdown(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

/**
 * Shows the real server-side expiry, polled from the backend, and offers
 * destruction. Every claim here is backed by a server response — when the
 * server cannot be reached we say the state is unknown rather than guessing.
 */
function TraceLifecycle({
  jobId,
  initialSeconds,
  onDestroyed,
}: {
  jobId: string;
  initialSeconds: number;
  onDestroyed: () => void;
}) {
  const [remaining, setRemaining] = useState<number | null>(initialSeconds);
  const [unknown, setUnknown] = useState(false);
  const [destroying, setDestroying] = useState(false);
  const [report, setReport] = useState<DeletionReport | null>(null);
  const [destroyError, setDestroyError] = useState<string | null>(null);
  const destroyedRef = useRef(false);

  // Local tick between server polls, so the number moves smoothly.
  useEffect(() => {
    const id = setInterval(() => {
      if (destroyedRef.current) return;
      setRemaining((r) => (r === null ? null : Math.max(0, r - 1)));
    }, 1000);
    return () => clearInterval(id);
  }, []);

  // Re-sync with the server periodically — it owns the truth, not our timer.
  useEffect(() => {
    const controller = new AbortController();
    const sync = async () => {
      if (destroyedRef.current) return;
      const status = await getTraceStatus(jobId, controller.signal);
      if (destroyedRef.current || controller.signal.aborted) return;
      if (!status) {
        setUnknown(true);
        return;
      }
      setUnknown(false);
      setRemaining(status.expires_in_seconds);
    };
    const id = setInterval(sync, 30_000);
    return () => {
      controller.abort();
      clearInterval(id);
    };
  }, [jobId]);

  const handleDestroy = useCallback(async () => {
    setDestroying(true);
    setDestroyError(null);
    try {
      const res = await destroyTrace(jobId);
      if (!res.verified_removed_from_server) {
        // The server could not confirm removal. Do not claim that it did.
        setDestroyError(
          `The server could not confirm removal of ${res.failed.length} file(s). The automatic expiry still applies.`
        );
        return;
      }
      destroyedRef.current = true;
      setReport(res);
      onDestroyed();
    } catch (err) {
      setDestroyError(
        err instanceof Error ? err.message : "Deletion request failed."
      );
    } finally {
      setDestroying(false);
    }
  }, [jobId, onDestroyed]);

  if (report) {
    return (
      <div className="border-t border-line pt-6">
        <p className="font-mono text-xs uppercase tracking-[0.22em]">
          Trace destroyed
        </p>
        <p className="mt-3 max-w-lg text-sm leading-relaxed text-grey-1">
          The server deleted {report.deleted.length} file
          {report.deleted.length === 1 ? "" : "s"} and confirmed nothing for this
          trace remains on disk.
        </p>
        <p className="meta mt-3 leading-relaxed text-grey-3">
          Any copy you downloaded is yours and is unaffected. We make no claim
          about copies held by your browser cache or network.
        </p>
      </div>
    );
  }

  return (
    <div className="border-t border-line pt-6">
      <div className="flex flex-wrap items-baseline justify-between gap-x-8 gap-y-2">
        <p className="meta-label">Server copy</p>
        {unknown ? (
          <p className="meta text-grey-1">Status unknown — server unreachable</p>
        ) : remaining === null ? (
          <p className="meta text-grey-1">No longer on the server</p>
        ) : (
          <p className="font-mono text-xs tabular-nums tracking-[0.18em]">
            EXPIRES IN {formatCountdown(remaining)}
          </p>
        )}
      </div>

      <p className="mt-4 max-w-lg text-sm leading-relaxed text-grey-1">
        The processed clip and a re-encoded copy of your original are held on the
        server so they can be played and downloaded. They are deleted
        automatically when the timer runs out, whether or not you come back.
      </p>

      <button
        onClick={handleDestroy}
        disabled={destroying}
        className="btn btn-destroy mt-6"
      >
        {destroying ? "Destroying…" : "Destroy trace now"}
      </button>

      {destroyError && (
        <p className="mt-4 max-w-lg text-sm leading-relaxed text-alert">
          {destroyError}
        </p>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Panel                                                                      */
/* -------------------------------------------------------------------------- */

export function ResultPanel({
  result,
  error,
  isLoading,
  onOpenTips,
  onDestroyed,
}: ResultPanelProps) {
  const [showMethod, setShowMethod] = useState(false);
  // Kept locally so the panel can stay mounted after destruction and show the
  // confirmation. Unmounting it would delete the evidence of the deletion.
  const [destroyed, setDestroyed] = useState(false);

  const handleDestroyed = useCallback(() => {
    setDestroyed(true);
    onDestroyed();
  }, [onDestroyed]);

  if (isLoading) return <Working />;

  if (error) {
    return (
      <section className="border-t border-line px-6 py-16 md:px-10">
        <p className="meta-label text-alert">Render failed</p>
        <p className="mt-5 max-w-xl text-lg leading-relaxed">{error}</p>
        <p className="mt-4 max-w-xl text-sm leading-relaxed text-grey-1">
          Nothing was kept. Try a different clip, or a shorter one.
        </p>
      </section>
    );
  }

  if (!result) return null;

  const a = result.metadata.analysis;
  const band = getPersistenceBand(a.visual_persistence);
  const videoUrl = getDownloadUrl(result.job_id);

  return (
    <section className="border-t border-line">
      {/*
        The footage is the hero: full-bleed, no card, no frame.

        Once the trace is destroyed the surface it occupied stays, empty. The
        absence is the point — the machine's copy of you is gone, and you can
        see the space where it was.
      */}
      <div className="bg-ink">
        {destroyed ? (
          <div className="flex aspect-video max-h-[60vh] w-full items-center justify-center border-b border-line-faint">
            <p className="meta-label">No copy remains on the server</p>
          </div>
        ) : (
          <video
            src={videoUrl}
            controls
            autoPlay
            loop
            muted
            playsInline
            className="block max-h-[80vh] w-full bg-ink object-contain"
          />
        )}
      </div>

      <div className="px-6 py-12 md:px-10 md:py-16">
        {/* Headline reading */}
        <div className="max-w-3xl">
          <p className="meta-label">Experimental reading</p>
          <h2 className="mt-5 text-4xl font-semibold tracking-tightest md:text-6xl">
            {band.label}
          </h2>
          <p className="mt-5 text-base leading-relaxed text-grey-1 md:text-lg">
            {band.reading}
          </p>
        </div>

        {/* Measurements */}
        <div className="mt-14 grid grid-cols-2 gap-x-8 gap-y-8 md:grid-cols-4 md:gap-x-12">
          <Stat
            value={`${a.visual_persistence}`}
            label="Persistence / 100"
            definitionKey="persistence"
          />
          <Stat
            value={a.features_tracked_total.toLocaleString()}
            label="Features followed"
            definitionKey="features"
          />
          <Stat
            value={`${a.longest_track_seconds.toFixed(2)}s`}
            label="Longest single track"
            definitionKey="longest"
          />
          {a.face_detection_ran && a.peak_faces_visible !== null ? (
            <Stat
              value={`${a.peak_faces_visible}`}
              label="Peak faces visible"
              definitionKey="faces"
            />
          ) : (
            <div className="border-t border-line-soft pt-4">
              <p className="font-mono text-2xl leading-none text-grey-3 md:text-3xl">
                —
              </p>
              <p
                className="meta mt-3"
                title="This effect does not use face detection, so no face measurement was taken. That is not the same as finding no faces."
              >
                Faces not measured
              </p>
            </div>
          )}
        </div>

        {/* Methodology, always reachable, never buried in a footer */}
        <div className="mt-14 border-t border-line-soft pt-6">
          <button
            onClick={() => setShowMethod((v) => !v)}
            aria-expanded={showMethod}
            className="meta transition-colors duration-200 hover:text-white"
          >
            {showMethod ? "− " : "+ "}
            {methodology.title}
          </button>

          {showMethod && (
            <div className="animate-fade mt-6 grid max-w-4xl gap-8 md:grid-cols-2">
              <div>
                <p className="text-sm leading-relaxed text-grey-1">
                  {methodology.summary}
                </p>
                <p className="meta mt-5 leading-relaxed">{methodology.caveat}</p>
              </div>
              <div className="grid gap-6 sm:grid-cols-2">
                <div>
                  <p className="meta-label">Measured</p>
                  <ul className="mt-3 space-y-2">
                    {methodology.measures.map((m) => (
                      <li key={m} className="text-xs leading-relaxed text-grey-1">
                        {m}
                      </li>
                    ))}
                  </ul>
                </div>
                <div>
                  <p className="meta-label">Not measured</p>
                  <ul className="mt-3 space-y-2">
                    {methodology.doesNotMeasure.map((m) => (
                      <li key={m} className="text-xs leading-relaxed text-grey-2">
                        {m}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Actions. The download disappears with the file it pointed at. */}
        <div className="mt-12 flex flex-wrap gap-3">
          {!destroyed && (
            <a href={videoUrl} download className="btn btn-solid">
              Download
            </a>
          )}
          <button onClick={onOpenTips} className="btn">
            Reducing what cameras take
          </button>
        </div>

        {/* Lifecycle */}
        <div className="mt-14 max-w-2xl">
          <TraceLifecycle
            jobId={result.job_id}
            initialSeconds={result.expires_in_seconds}
            onDestroyed={handleDestroyed}
          />
        </div>
      </div>
    </section>
  );
}
