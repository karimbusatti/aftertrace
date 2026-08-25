/**
 * The specimen: a still record of one trace, generated client-side.
 *
 * A frame the machine actually produced, captured from the result video, laid
 * out as a catalogued specimen with its real measurements. Everything printed
 * on it comes from the render — nothing is decorative filler.
 *
 * Drawn to a canvas rather than assembled server-side so it costs no render
 * time and works on whatever frame the viewer chose to stop on.
 */

export type SpecimenFormat = "poster" | "story";

export interface SpecimenData {
  jobId: string;
  effectName: string;
  persistence: number;
  featuresFollowed: number;
  longestTrackSeconds: number;
  framesAnalysed: number;
  peakFacesVisible: number | null;
}

const FORMATS: Record<SpecimenFormat, { w: number; h: number; label: string }> = {
  poster: { w: 1600, h: 2000, label: "Poster 4:5" },
  story: { w: 1080, h: 1920, label: "Story 9:16" },
};

export function specimenFormats() {
  return Object.entries(FORMATS).map(([id, f]) => ({
    id: id as SpecimenFormat,
    ...f,
  }));
}

/** Six-digit catalogue number derived from the job id — stable, not random. */
export function specimenNumber(jobId: string): string {
  let h = 0;
  for (let i = 0; i < jobId.length; i++) h = (h * 31 + jobId.charCodeAt(i)) >>> 0;
  return String(h % 1_000_000).padStart(6, "0");
}

/**
 * Compose the specimen. Returns a PNG blob.
 *
 * `video` must be seeked and decodable — the caller passes the live result
 * element, so the still is whatever the viewer is looking at.
 */
export async function renderSpecimen(
  video: HTMLVideoElement,
  data: SpecimenData,
  format: SpecimenFormat
): Promise<Blob> {
  const { w, h } = FORMATS[format];
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas is unavailable in this browser.");

  const INK = "#000000";
  const WHITE = "#ffffff";
  const GREY = "#8a8a8a";
  const margin = Math.round(w * 0.075);

  ctx.fillStyle = INK;
  ctx.fillRect(0, 0, w, h);

  // --- Frame ---------------------------------------------------------------
  // The image sits high, occupying the top ~55%, letterboxed to preserve
  // aspect. Portrait footage stays portrait.
  const plateTop = Math.round(h * 0.16);
  const plateH = Math.round(h * 0.5);
  const plateW = w - margin * 2;

  const vw = video.videoWidth || 16;
  const vh = video.videoHeight || 9;
  const scale = Math.min(plateW / vw, plateH / vh);
  const dw = Math.round(vw * scale);
  const dh = Math.round(vh * scale);
  const dx = Math.round((w - dw) / 2);
  const dy = Math.round(plateTop + (plateH - dh) / 2);

  try {
    ctx.drawImage(video, dx, dy, dw, dh);
  } catch {
    // Cross-origin frames taint the canvas; better to fail loudly than to
    // hand back a poster with a blank plate.
    throw new Error("This frame could not be captured for export.");
  }

  // --- Header --------------------------------------------------------------
  ctx.textBaseline = "alphabetic";
  const mono = (size: number, weight = "400") =>
    `${weight} ${size}px "IBM Plex Mono", ui-monospace, monospace`;
  const grotesk = (size: number, weight = "600") =>
    `${weight} ${size}px Archivo, system-ui, sans-serif`;

  const track = (
    text: string,
    x: number,
    y: number,
    spacing: number,
    align: "left" | "right" = "left"
  ) => {
    const chars = [...text];
    const total =
      chars.reduce((acc, c) => acc + ctx.measureText(c).width, 0) +
      spacing * (chars.length - 1);
    let cx = align === "right" ? x - total : x;
    for (const c of chars) {
      ctx.fillText(c, cx, y);
      cx += ctx.measureText(c).width + spacing;
    }
    return total;
  };

  ctx.fillStyle = WHITE;
  ctx.font = mono(Math.round(w * 0.019));
  track("AFTERTRACE", margin, Math.round(h * 0.072), Math.round(w * 0.008));

  ctx.fillStyle = GREY;
  ctx.font = mono(Math.round(w * 0.016));
  track(
    `TRACE / ${specimenNumber(data.jobId)}`,
    w - margin,
    Math.round(h * 0.072),
    Math.round(w * 0.006),
    "right"
  );

  // Hairline under the header
  ctx.fillStyle = "rgba(255,255,255,0.16)";
  ctx.fillRect(margin, Math.round(h * 0.092), w - margin * 2, 1);

  // --- Effect name ---------------------------------------------------------
  const belowPlate = plateTop + plateH + Math.round(h * 0.055);
  ctx.fillStyle = WHITE;
  ctx.font = grotesk(Math.round(w * 0.062));
  ctx.fillText(data.effectName, margin, belowPlate);

  // --- Measurements --------------------------------------------------------
  const stats: [string, string][] = [
    ["VISUAL PERSISTENCE", `${data.persistence} / 100`],
    ["FEATURES FOLLOWED", data.featuresFollowed.toLocaleString()],
    ["LONGEST TRACK", `${data.longestTrackSeconds.toFixed(2)}s`],
    ["FRAMES ANALYSED", data.framesAnalysed.toLocaleString()],
  ];
  if (data.peakFacesVisible !== null) {
    stats.push(["PEAK FACES VISIBLE", String(data.peakFacesVisible)]);
  }

  const rowTop = belowPlate + Math.round(h * 0.035);
  const rowH = Math.round(h * 0.042);

  stats.forEach(([label, value], i) => {
    const y = rowTop + i * rowH;
    ctx.fillStyle = "rgba(255,255,255,0.10)";
    ctx.fillRect(margin, y - Math.round(rowH * 0.62), w - margin * 2, 1);

    ctx.fillStyle = GREY;
    ctx.font = mono(Math.round(w * 0.0135));
    track(label, margin, y, Math.round(w * 0.005));

    ctx.fillStyle = WHITE;
    ctx.font = mono(Math.round(w * 0.019));
    track(value, w - margin, y, Math.round(w * 0.003), "right");
  });

  // --- Footer --------------------------------------------------------------
  const footY = h - Math.round(h * 0.045);
  ctx.fillStyle = "rgba(255,255,255,0.16)";
  ctx.fillRect(margin, footY - Math.round(h * 0.028), w - margin * 2, 1);

  ctx.fillStyle = GREY;
  ctx.font = mono(Math.round(w * 0.0135));
  track("AFTER-TRACE.COM", margin, footY, Math.round(w * 0.005));
  track(
    new Date().toISOString().slice(0, 10),
    w - margin,
    footY,
    Math.round(w * 0.005),
    "right"
  );

  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (blob) =>
        blob ? resolve(blob) : reject(new Error("Could not encode the image.")),
      "image/png"
    );
  });
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Revoke on the next tick; revoking synchronously can cancel the download.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
