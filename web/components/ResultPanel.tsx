"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ProcessResponse, DeletionReport } from "@/lib/api";
import {
  getDownloadUrl,
  getOriginalUrl,
  getTraceStatus,
  destroyTrace,
} from "@/lib/api";
import { getPersistenceBand, methodology, statDefinitions } from "@/lib/copy";
import { findEffect } from "@/lib/effects";
import { Comparison } from "./Comparison";
import { PersistenceTimeline } from "./PersistenceTimeline";
import { HoldToDestroy } from "./HoldToDestroy";
import {
  downloadBlob,
  renderSpecimen,
  specimenFormats,
  specimenNumber,
  type SpecimenFormat,
} from "@/lib/specimen";

interface ResultPanelProps {
  result: ProcessResponse | null;
  error: string | null;
  onOpenTips: () => void;
  onDestroyed: () => void;
}

/* -------------------------------------------------------------------------- */

function Stat({
  value,
  label,
  definitionKey,
}: {
  value: string;
  label: string;
  definitionKey?: string;
}) {
  return (
    <div className="border-t border-line-soft pt-4">
      <p className="font-mono text-2xl tabular-nums leading-none md:text-3xl">
        {value}
      </p>
      <p
        className="meta mt-3"
        title={definitionKey ? statDefinitions[definitionKey] : undefined}
      >
        {label}
      </p>
    </div>
  );
}

function formatCountdown(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

/* -------------------------------------------------------------------------- */
/* Export                                                                     */
/* -------------------------------------------------------------------------- */

function Artifacts({
  result,
  videoRef,
}: {
  result: ProcessResponse;
  videoRef: React.RefObject<HTMLVideoElement>;
}) {
  const [busy, setBusy] = useState<SpecimenFormat | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const a = result.metadata.analysis;
  const effect = findEffect(result.preset);

  /** Align the capture element with whatever the viewer is currently seeing. */
  const seekToVisibleFrame = (capture: HTMLVideoElement) =>
    new Promise<void>((resolve) => {
      const onscreen = document.querySelector<HTMLVideoElement>(
        'video[src*="/download/"]:not([aria-hidden="true"])'
      );
      const t = onscreen?.currentTime;
      if (t === undefined || Math.abs(capture.currentTime - t) < 0.05) {
        resolve();
        return;
      }
      const done = () => {
        capture.removeEventListener("seeked", done);
        resolve();
      };
      capture.addEventListener("seeked", done);
      capture.currentTime = t;
      // Never hang the export on a seek that does not report back.
      setTimeout(done, 800);
    });

  const makeSpecimen = async (format: SpecimenFormat) => {
    const video = videoRef.current;
    if (!video) return;
    setBusy(format);
    setErr(null);
    try {
      await seekToVisibleFrame(video);
      const blob = await renderSpecimen(
        video,
        {
          jobId: result.job_id,
          effectName: effect?.name ?? result.preset,
          persistence: a.visual_persistence,
          featuresFollowed: a.features_tracked_total,
          longestTrackSeconds: a.longest_track_seconds,
          framesAnalysed: a.analysis_frames,
          peakFacesVisible: a.face_detection_ran ? a.peak_faces_visible : null,
        },
        format
      );
      downloadBlob(
        blob,
        `aftertrace-${specimenNumber(result.job_id)}-${format}.png`
      );
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Export failed.");
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      <p className="meta-label">Take it with you</p>
      <div className="mt-5 flex flex-wrap gap-2">
        <a href={getDownloadUrl(result.job_id)} download className="btn btn-solid">
          Video
        </a>
        {specimenFormats().map((f) => (
          <button
            key={f.id}
            onClick={() => makeSpecimen(f.id)}
            disabled={busy !== null}
            className="btn"
          >
            {busy === f.id ? "Rendering…" : f.id === "poster" ? "Poster" : "Story 9:16"}
          </button>
        ))}
      </div>
      <p className="meta mt-4 leading-relaxed">
        The poster captures the frame currently on screen, with this trace&rsquo;s
        real measurements.
      </p>
      {err && <p className="mt-3 text-sm text-alert">{err}</p>}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Lifecycle                                                                  */
/* -------------------------------------------------------------------------- */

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
  const [report, setReport] = useState<DeletionReport | null>(null);
  const [destroyError, setDestroyError] = useState<string | null>(null);
  const destroyedRef = useRef(false);

  useEffect(() => {
    const id = setInterval(() => {
      if (destroyedRef.current) return;
      setRemaining((r) => (r === null ? null : Math.max(0, r - 1)));
    }, 1000);
    return () => clearInterval(id);
  }, []);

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
    setDestroyError(null);
    try {
      const res = await destroyTrace(jobId);
      if (!res.verified_removed_from_server) {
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
    }
  }, [jobId, onDestroyed]);

  if (report) {
    return (
      <div>
        <p className="font-mono text-xs uppercase tracking-[0.22em]">
          Server copy destroyed
        </p>
        <p className="mt-4 max-w-lg text-sm leading-relaxed text-grey-1">
          The server deleted {report.deleted.length} file
          {report.deleted.length === 1 ? "" : "s"} and confirmed nothing for this
          trace remains on disk.
        </p>
        <p className="meta mt-3 leading-relaxed text-grey-3">
          Anything you already downloaded is yours and is unaffected. We make no
          claim about copies held by your browser cache or your network.
        </p>
      </div>
    );
  }

  return (
    <div>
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
        Held so it can be played and downloaded, then deleted automatically
        whether or not you come back. You can end it now.
      </p>

      <div className="mt-6 max-w-xs">
        <HoldToDestroy onComplete={handleDestroy} />
      </div>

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
  onOpenTips,
  onDestroyed,
}: ResultPanelProps) {
  const [showMethod, setShowMethod] = useState(false);
  const [destroyed, setDestroyed] = useState(false);
  const [revealed, setRevealed] = useState(false);
  const machineRef = useRef<HTMLVideoElement>(null);

  // A brief, deliberate beat before the result arrives. Not a loading state —
  // the work is already done — but the difference between a file appearing and
  // something being handed back.
  useEffect(() => {
    if (!result) return;
    setRevealed(false);
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      setRevealed(true);
      return;
    }
    const id = setTimeout(() => setRevealed(true), 900);
    return () => clearTimeout(id);
  }, [result]);

  const handleDestroyed = useCallback(() => {
    setDestroyed(true);
    onDestroyed();
  }, [onDestroyed]);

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
  const effect = findEffect(result.preset);
  const machineUrl = getDownloadUrl(result.job_id);
  const humanUrl = result.original_download_url
    ? getOriginalUrl(result.job_id)
    : null;

  if (!revealed) {
    return (
      <section className="flex min-h-[60vh] items-center border-t border-line px-6 md:px-10">
        <div className="animate-fade">
          <p className="meta-label">Trace complete</p>
          <p className="mt-6 font-mono text-3xl tabular-nums tracking-tightest md:text-5xl">
            {a.analysis_frames.toLocaleString()} frames read
          </p>
        </div>
      </section>
    );
  }

  return (
    <section className="animate-fade border-t border-line">
      {/* ------------------------------------------------------------------ */}
      {/* The record                                                         */}
      {/* ------------------------------------------------------------------ */}
      {destroyed ? (
        <div className="flex aspect-video max-h-[60vh] w-full items-center justify-center border-b border-line-faint">
          <p className="meta-label">No copy remains on the server</p>
        </div>
      ) : humanUrl ? (
        <Comparison
          humanSrc={humanUrl}
          machineSrc={machineUrl}
          effectName={effect?.name ?? result.preset}
        />
      ) : (
        <video
          src={machineUrl}
          controls
          autoPlay
          loop
          muted
          playsInline
          className="block max-h-[78vh] w-full bg-ink object-contain"
        />
      )}

      {/*
        A dedicated off-screen element the poster is captured from.

        Separate from the on-screen surface for two reasons: the export works
        the same whether the comparison or the plain player is mounted, and it
        can carry crossOrigin — the API is a different origin, and without it
        the canvas is tainted and toBlob() throws.

        Deliberately NOT autoplaying. It stays paused and is seeked to whatever
        the visible clip is showing at the moment of export, so the poster
        matches the frame on screen without a fifth decoder running the whole
        time the result is open.
      */}
      {!destroyed && (
        <video
          ref={machineRef}
          src={machineUrl}
          muted
          playsInline
          preload="auto"
          crossOrigin="anonymous"
          aria-hidden
          tabIndex={-1}
          className="pointer-events-none absolute h-px w-px opacity-0"
        />
      )}

      <div className="px-6 py-12 md:px-10 md:py-16">
        {/* Reading -------------------------------------------------------- */}
        <div className="max-w-3xl">
          <p className="meta-label">Experimental reading</p>
          <h2 className="mt-5 text-4xl font-semibold tracking-tightest md:text-6xl">
            {band.label}
          </h2>
          <p className="mt-5 text-base leading-relaxed text-grey-1 md:text-lg">
            {band.reading}
          </p>
        </div>

        {/* Measurements --------------------------------------------------- */}
        <div className="mt-14 grid grid-cols-2 gap-x-8 gap-y-8 md:grid-cols-4 md:gap-x-12">
          <Stat
            value={`${a.visual_persistence}`}
            label="Visual persistence / 100"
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

        {/* Timeline ------------------------------------------------------- */}
        {a.timeline && a.timeline.length > 0 && (
          <div className="mt-16">
            <PersistenceTimeline
              buckets={a.timeline}
              durationSeconds={result.metadata.duration_seconds}
              referenceSeconds={a.timeline_reference_seconds}
            />
          </div>
        )}

        {/* Why ------------------------------------------------------------ */}
        <div className="mt-16 max-w-3xl border-t border-line-soft pt-6">
          <p className="meta-label">What produced this reading</p>
          <dl className="mt-5 grid gap-x-10 gap-y-4 sm:grid-cols-2">
            <div className="flex items-baseline justify-between gap-4 border-b border-line-faint pb-3">
              <dt className="text-sm text-grey-1">
                Tracks lasting over {a.timeline_reference_seconds}s
              </dt>
              <dd className="font-mono text-sm tabular-nums">
                {Math.round(a.long_track_ratio * 100)}%
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4 border-b border-line-faint pb-3">
              <dt className="text-sm text-grey-1">Median track length</dt>
              <dd className="font-mono text-sm tabular-nums">
                {a.median_track_seconds.toFixed(2)}s
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4 border-b border-line-faint pb-3">
              <dt className="text-sm text-grey-1">Mean features held at once</dt>
              <dd className="font-mono text-sm tabular-nums">
                {a.mean_simultaneous_features.toFixed(0)}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4 border-b border-line-faint pb-3">
              <dt className="text-sm text-grey-1">Frames analysed</dt>
              <dd className="font-mono text-sm tabular-nums">
                {a.analysis_frames.toLocaleString()}
              </dd>
            </div>
          </dl>
          <p className="meta mt-5 max-w-xl leading-relaxed">
            These four are the measurements the reading is computed from. Factors
            like occlusion, lighting stability and trajectory smoothness are not
            measured by this pipeline, so they are not claimed.
          </p>
        </div>

        {/* Methodology ---------------------------------------------------- */}
        <div className="mt-10 border-t border-line-soft pt-6">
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

        {/* Artifacts + lifecycle ------------------------------------------ */}
        {/*
          One TraceLifecycle instance, always mounted. Rendering it in two
          branches would remount it on destroy and lose the confirmation it
          just produced — the evidence of deletion would delete itself.
        */}
        <div className="mt-16 grid gap-14 border-t border-line-soft pt-10 lg:grid-cols-2 lg:gap-20">
          {!destroyed && <Artifacts result={result} videoRef={machineRef} />}
          <TraceLifecycle
            jobId={result.job_id}
            initialSeconds={result.expires_in_seconds}
            onDestroyed={handleDestroyed}
          />
        </div>

        <div className="mt-14">
          <button onClick={onOpenTips} className="btn">
            What this showed, and what it didn&rsquo;t
          </button>
        </div>
      </div>
    </section>
  );
}
