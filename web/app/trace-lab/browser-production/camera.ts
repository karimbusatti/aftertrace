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

/** The best container this browser can record into, seekable first. */
function recorderType(): string | undefined {
  if (typeof MediaRecorder === "undefined") return undefined;
  const prefs = [
    "video/mp4;codecs=avc1",
    "video/mp4",
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
  ];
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
      if (rec.state !== "inactive") rec.stop();
    },
    done,
  };
}
