const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const API_URL = API_BASE.endsWith("/api") ? API_BASE : `${API_BASE}/api`;

if (!process.env.NEXT_PUBLIC_API_URL && typeof window !== "undefined" && window.location.hostname !== "localhost") {
  // eslint-disable-next-line no-console
  console.warn(
    "NEXT_PUBLIC_API_URL is not set — falling back to http://localhost:8000, which will not work in production."
  );
}

/**
 * Why rendering cannot work right now, or null if it should.
 *
 * A deployed preview with no backend configured would otherwise fail at the
 * final step with a generic "render failed", implying the user's clip was at
 * fault. Worse, an https page calling http://localhost is blocked as mixed
 * content, so the failure is silent and unexplained. Detect both up front and
 * say plainly that the renderer is not connected.
 */
export function apiUnavailableReason(): string | null {
  if (typeof window === "undefined") return null;

  const pageIsSecure = window.location.protocol === "https:";
  const apiIsLocal = /^https?:\/\/(localhost|127\.0\.0\.1)/.test(API_BASE);

  if (apiIsLocal && window.location.hostname !== "localhost") {
    return pageIsSecure
      ? "This preview has no renderer connected. Everything up to Create trace works; rendering needs the processing server."
      : "No renderer is configured for this deployment.";
  }
  return null;
}

/**
 * Machine analysis of the SOURCE clip.
 *
 * Computed by the backend with fixed canonical parameters, independent of the
 * chosen effect — see backend/app/services/analysis.py. Face fields are `null`
 * when face detection never ran, which is different from "no faces present".
 */
export interface SourceAnalysis {
  /** 0-100 experimental measure of how stably generic image features persist. */
  visual_persistence: number;
  persistence_components: {
    median_track_duration: number;
    mean_track_duration: number;
    feature_density: number;
  };
  /**
   * Persistence bucketed across the clip. `hold` is features held as a
   * fraction of capacity; `age` is how long they had survived against the
   * reference window. Not recognition confidence.
   */
  timeline: { t: number; hold: number; age: number }[];
  timeline_reference_seconds: number;
  /** Fraction of tracks that reached the reference window (0–1). */
  long_track_ratio: number;
  features_tracked_total: number;
  longest_track_seconds: number;
  median_track_seconds: number;
  mean_simultaneous_features: number;
  analysis_frames: number;
  /** Peak SIMULTANEOUS visible faces — not unique people, not identities. */
  peak_faces_visible: number | null;
  frames_with_face_visible: number | null;
  face_visible_ratio: number | null;
  face_detection_ran: boolean;
  analysis_resolution_edge: number;
  analysis_is_preset_independent: boolean;
}

export interface ProcessMetadata {
  // Basic stats
  frames_processed: number;
  total_points_spawned: number;
  average_points_per_frame: number;
  beats_detected: number;
  duration_seconds: number;
  processing_time_seconds: number;
  output_path: string;
  preset_used: string;

  /** Preset-independent measurements of the source clip. */
  analysis: SourceAnalysis;

  // Composition stats (v2)
  composition_mode?: boolean;
  segments_applied?: {
    effect: string;
    start_frame: number;
    end_frame: number;
  }[];
}

export interface ProcessResponse {
  success: boolean;
  job_id: string;
  filename: string;
  preset: string;
  overlay_mode: boolean;
  metadata: ProcessMetadata;
  download_url: string;
  original_download_url: string | null;  // For alternating playback
  /** Absolute unix time the server copy is swept. */
  expires_at: number;
  expires_in_seconds: number;
  ttl_seconds: number;
}

/** What the server still holds for a job. Used for a truthful countdown. */
export interface TraceStatus {
  job_id: string;
  exists_on_server: boolean;
  file_count: number;
  bytes_on_server: number;
  expires_in_seconds: number | null;
  ttl_seconds: number;
}

/**
 * Result of destroying a trace. `verified_removed_from_server` is only true
 * when the backend re-checked the filesystem and found nothing left — never
 * claim destruction to the user without it.
 */
export interface DeletionReport {
  job_id: string;
  deleted: string[];
  failed: string[];
  verified_removed_from_server: boolean;
}

export interface Preset {
  id: string;
  name: string;
  description: string;
}

export interface PresetsResponse {
  presets: Preset[];
}

export interface ApiError {
  detail: string;
}

/**
 * Live render progress, straight from the pipeline.
 *
 * Null fields mean "not measured yet", never zero-as-placeholder. `frame` and
 * `total_frames` are real counters from the decode loop.
 */
export interface RenderProgress {
  job_id: string;
  status: "queued" | "running" | "done" | "error";
  phase: "queued" | "preparing" | "analysing_audio" | "rendering" | "encoding" | "done" | "error";
  elapsed_seconds: number;
  frame: number | null;
  total_frames: number | null;
  tracks_active: number | null;
  features_held: number | null;
  result?: ProcessResponse;
  detail?: string;
}

export async function getProgress(
  jobId: string,
  signal?: AbortSignal
): Promise<RenderProgress | null> {
  try {
    const res = await fetch(`${API_URL}/progress/${jobId}`, { signal });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

/**
 * Submit a render. Returns as soon as the server accepts the job — the render
 * itself runs in a worker thread and is watched via getProgress().
 */
export async function submitVideo(
  file: File,
  preset: string,
  overlayMode: boolean = false,
  multiConfig: { mode: "sequence" | "overlay"; effects: string[]; segmentDuration: number } | null = null,
  signal?: AbortSignal
): Promise<{ job_id: string }> {
  const formData = new FormData();
  formData.append("file", file);

  if (multiConfig && multiConfig.effects.length > 0) {
    // Sequence (alternate over time) or Overlay (stack every frame) payload.
    formData.append("mode", multiConfig.mode);
    formData.append("effects", JSON.stringify(multiConfig.effects));
    formData.append("segment_duration_s", multiConfig.segmentDuration.toString());

    // Fallback preset for backend tracking initialization (use first effect)
    formData.append("preset", multiConfig.effects[0]);
  } else {
    // Standard Single Preset Mode
    formData.append("mode", "single");
    formData.append("preset", preset);
  }
  
  formData.append("overlay_mode", overlayMode.toString());

  const res = await fetch(`${API_URL}/process`, {
    method: "POST",
    body: formData,
    signal,
  });

  if (!res.ok) {
    const error: ApiError = await res.json().catch(() => ({ detail: "Unknown error" }));
    throw new Error(error.detail || `Request failed: ${res.status}`);
  }

  return res.json();
}

/**
 * Submit, then watch until the render finishes.
 *
 * `onProgress` receives real pipeline state as it arrives. Polling is used
 * rather than SSE/WebSocket because the render is a single long job with a
 * low-frequency readout — a 700ms poll is a handful of tiny requests, and it
 * survives proxies and sleeping tabs without reconnection logic.
 */
export async function renderVideo(
  file: File,
  preset: string,
  overlayMode: boolean,
  multiConfig: { mode: "sequence" | "overlay"; effects: string[]; segmentDuration: number } | null,
  onProgress: (p: RenderProgress) => void,
  signal?: AbortSignal
): Promise<ProcessResponse> {
  const { job_id } = await submitVideo(file, preset, overlayMode, multiConfig, signal);

  return new Promise<ProcessResponse>((resolve, reject) => {
    const tick = async () => {
      if (signal?.aborted) {
        reject(new DOMException("Aborted", "AbortError"));
        return;
      }

      const p = await getProgress(job_id, signal);

      // A missed poll is not a failure — the next one usually succeeds.
      if (p) {
        onProgress(p);
        if (p.status === "done" && p.result) {
          resolve(p.result);
          return;
        }
        if (p.status === "error") {
          reject(new Error(p.detail || "Processing failed."));
          return;
        }
      }

      timer = setTimeout(tick, 700);
    };

    let timer = setTimeout(tick, 250);
    signal?.addEventListener("abort", () => clearTimeout(timer), { once: true });
  });
}

/** Ask the server what it still holds for this job. */
export async function getTraceStatus(
  jobId: string,
  signal?: AbortSignal
): Promise<TraceStatus | null> {
  try {
    const res = await fetch(`${API_URL}/trace/${jobId}`, { signal });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    // Network failure means we don't know the state — say nothing rather than
    // guessing. Callers treat null as "unknown", never as "deleted".
    return null;
  }
}

/** Destroy the server copy. Throws on failure so the UI cannot claim success. */
export async function destroyTrace(jobId: string): Promise<DeletionReport> {
  const res = await fetch(`${API_URL}/cleanup/${jobId}`, { method: "DELETE" });
  if (!res.ok) {
    throw new Error(`Server refused the deletion request (${res.status}).`);
  }
  return res.json();
}

export function getDownloadUrl(jobId: string): string {
  return `${API_URL}/download/${jobId}`;
}

export function getOriginalUrl(jobId: string): string {
  return `${API_URL}/download/${jobId}/original`;
}
