/**
 * THE VISITOR'S OWN FOOTAGE.
 *
 * The browser is a machine looking at someone. Looking at a stock street is a
 * demonstration; looking at the visitor is the work. So the camera is a first-
 * class source: every perception runs on it live, and a recording of it is
 * what MAKE VIDEO renders.
 *
 * Two constraints shape this file:
 *
 *   The camera needs a secure origin and a gesture. Nothing here opens it on
 *   load; `openCamera` is only ever called from a tap.
 *
 *   The recording has to be SEEKABLE, because the exporter renders a file by
 *   seeking it frame by frame. MP4 is preferred wherever the browser can
 *   record it (Safari, current Chrome); WebM from older Chrome records without
 *   a duration, which the exporter repairs before it seeks.
 */

export type Facing = "user" | "environment";

/** Longest recording, in seconds. Long enough for a gesture, short to render. */
export const MAX_RECORD_S = 8;

export function cameraAvailable(): boolean {
  return typeof navigator !== "undefined" && !!navigator.mediaDevices?.getUserMedia;
}

export async function openCamera(facing: Facing): Promise<MediaStream> {
  return navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: facing,
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
    },
  });
}

export function closeCamera(stream: MediaStream | null | undefined): void {
  stream?.getTracks().forEach((t) => t.stop());
}

/**
 * The container to record into.
 *
 * WebM first wherever it exists: Chrome's WebM recorder is long-established,
 * where its MP4 recorder is recent and was measured returning an empty file
 * under load. Safari cannot record WebM at all, so an iPhone falls through to
 * MP4, which is its native and reliable path. The one cost of WebM — no
 * duration in the header — is repaired by the exporter before it seeks.
 */
function recorderType(): string | undefined {
  if (typeof MediaRecorder === "undefined") return undefined;
  const webm = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
  const mp4 = ["video/mp4;codecs=avc1", "video/mp4"];
  // Newer Safari can record WebM too, but its own MP4 is the path it plays
  // and seeks reliably, so Apple devices keep MP4.
  const apple = typeof navigator !== "undefined" && /Apple/.test(navigator.vendor);
  const prefs = apple ? [...mp4, ...webm] : [...webm, ...mp4];
  return prefs.find((t) => MediaRecorder.isTypeSupported(t));
}

export function canRecord(): boolean {
  return typeof MediaRecorder !== "undefined";
}

export interface Recording {
  stop(): void;
  /** Resolves with the file when recording stops, by hand or at the limit. */
  done: Promise<Blob>;
}

export function record(stream: MediaStream, maxS = MAX_RECORD_S): Recording {
  const mimeType = recorderType();
  const rec = new MediaRecorder(stream, {
    ...(mimeType ? { mimeType } : {}),
    videoBitsPerSecond: 8_000_000,
  });
  const chunks: Blob[] = [];
  rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  const done = new Promise<Blob>((resolve, reject) => {
    rec.onstop = () => {
      const blob = new Blob(chunks, { type: rec.mimeType || mimeType || "video/webm" });
      if (blob.size) resolve(blob);
      else reject(new Error("nothing was recorded"));
    };
    rec.onerror = () => reject(new Error("the recording failed"));
  });
  rec.start(250);
  const limit = window.setTimeout(() => { if (rec.state !== "inactive") rec.stop(); }, maxS * 1000);
  return {
    stop() {
      window.clearTimeout(limit);
      if (rec.state !== "inactive") {
        // Flush what is buffered before stopping, so a short take is not lost.
        try { rec.requestData(); } catch { /* not recording */ }
        rec.stop();
      }
    },
    done,
  };
}
