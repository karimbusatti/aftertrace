"use client";

import { useEffect, useRef } from "react";
import { Compositor } from "@/lib/tracefield/compositor";
import { MediaSource, PortraitSource, RAMPS, MEDIA_RAMP } from "@/lib/tracefield";

/**
 * One field, authored exactly as Claude Design specifies it.
 *
 * The design document describes every field as a set of data-attributes on an
 * absolutely-positioned box — clip, source, ramp, cell, crop, tone. This
 * component is that box. The prop names are deliberately the design's names so
 * a composition can be read straight against `Aftertrace.dc.html` without
 * translation, and so a change there is a change of one number here.
 *
 * It is NOT a layout component. It positions nothing on its own: every
 * composition supplies its own absolute rect, because the seven signature
 * states are individually authored and their disagreement is the point.
 */

export type ClipId = "cctv" | "portrait" | "crossing-wide" | "crossing-high" | "street-far";

/** Design clip names → repository assets. */
const CLIPS: Record<ClipId, { video?: string; still: string }> = {
  cctv: { video: "/lab/cctv.mp4", still: "/lab/cctv.jpg" },
  portrait: { video: "/lab/portrait.mp4", still: "/lab/still-portrait.jpg" },
  "crossing-wide": { still: "/lab/crossing-wide.jpg" },
  "crossing-high": { still: "/lab/crossing-high.jpg" },
  "street-far": { still: "/lab/street-far.jpg" },
};

export interface FieldProps {
  clip: ClipId;
  /** Which renderer. `portrait` isolates a subject; `media` reads evidence. */
  src?: "media" | "portrait";
  ramp?: keyof typeof RAMPS;
  /** Glyph size in px. Line height is derived as round(cell * 1.15). */
  cell?: number;
  /** Freeze the clip at this many ms and stop working. */
  freeze?: number;
  fit?: "cover" | "contain";
  zoom?: number;
  fx?: number;
  fy?: number;
  floor?: number;
  gamma?: number;
  edge?: number;
  lc?: number;
  subjectFloor?: number;
  gain?: number;
  /** Absolute rect within the 390x844 stage, in design pixels. */
  rect: { left: number; top: number; width: number; height: number };
  /** Older traces are dimmer, not just sparser. Inherited by the glyphs. */
  color?: string;
  /** Kept running and exposed so a hold can degrade it. */
  onReady?: (c: Compositor, s: MediaSource | PortraitSource) => void;
  live?: boolean;
}

export function Field({
  clip, src = "media", ramp = "media", cell = 7, freeze = 1000,
  fit = "cover", zoom = 1, fx = 0.5, fy = 0.5,
  floor, gamma, edge, lc, subjectFloor, gain,
  rect, color, onReady, live = false,
}: FieldProps) {
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const asset = CLIPS[clip];
    let media: HTMLVideoElement | HTMLImageElement;

    if (asset.video) {
      const v = document.createElement("video");
      v.src = asset.video;
      v.muted = true; v.playsInline = true; v.preload = "auto"; v.loop = live;
      v.setAttribute("aria-hidden", "true");
      v.style.cssText =
        "position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;pointer-events:none";
      document.body.appendChild(v);
      media = v;
    } else {
      const i = new Image();
      i.src = asset.still;
      media = i;
    }

    const comp = new Compositor(host, {
      grid: {
        fontSize: cell,
        lineHeight: Math.max(5, Math.round(cell * 1.15)),
        letterSpacing: 0,
        maxCells: 12000,
      },
      ramp: RAMPS[ramp] ?? MEDIA_RAMP,
      gamma: 1,
      historyMs: 0,
      maxFps: 30,
    });

    const shared = { fit, zoom, fx, fy, gain: gain ?? 1 };
    const source =
      src === "portrait"
        ? new PortraitSource("p", () => media, {
            ...shared,
            localContrast: lc ?? 0.35,
            gamma: gamma ?? 0.9,
            edgeBoost: edge ?? 0,
            isolate: true,
            subjectFloor: subjectFloor ?? 0.14,
          } as never)
        : new MediaSource("m", () => media, {
            ...shared,
            edgeBoost: edge ?? 0.3,
            gamma: gamma ?? 1.4,
            floor: floor ?? 0.2,
          } as never);

    comp.add(source);
    comp.start();
    onReady?.(comp, source);

    // A frozen plate does no work once it has drawn — but it must actually
    // draw first. Stopping on a fixed timer raced the media: the image or the
    // seek landed after the compositor had already been shut down, and every
    // field rendered empty at exactly the right coordinates.
    let stopTimer = 0;
    const settle = () => {
      window.clearTimeout(stopTimer);
      stopTimer = window.setTimeout(() => comp.stop(), 320);
    };

    if (!live) {
      if (asset.video) {
        const v = media as HTMLVideoElement;
        const seek = () => { try { v.currentTime = freeze / 1000; } catch { /* not seekable yet */ } };
        if (v.readyState >= 1) seek();
        else v.addEventListener("loadedmetadata", seek, { once: true });
        v.addEventListener("seeked", settle, { once: true });
      } else {
        const i = media as HTMLImageElement;
        if (i.complete && i.naturalWidth > 0) settle();
        else i.addEventListener("load", settle, { once: true });
      }
    }

    return () => {
      window.clearTimeout(stopTimer);
      comp.destroy();
      if (asset.video) {
        const v = media as HTMLVideoElement;
        v.pause(); v.removeAttribute("src"); v.load(); v.remove();
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      style={{
        position: "absolute",
        left: rect.left, top: rect.top, width: rect.width, height: rect.height,
        overflow: "hidden",
        color,
      }}
    />
  );
}
