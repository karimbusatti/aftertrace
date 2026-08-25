import { ImageResponse } from "next/og";

/**
 * The link preview.
 *
 * Generated at build time rather than shipped as a static asset so it stays in
 * step with the identity: black ground, one line of type, and a field of marks
 * standing in for tracked features. No logo-on-gradient card.
 *
 * The marks are deterministic — a fixed pseudo-random walk — so the image is
 * byte-identical between builds and does not thrash caches.
 */

export const runtime = "edge";
export const alt = "Aftertrace — See what cameras see";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

function marks() {
  // Small LCG so the layout is stable across builds.
  let seed = 20260825;
  const rnd = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };

  const out: { x: number; y: number; s: number; o: number }[] = [];
  // A loose cluster right of centre, denser toward its middle — reads as a
  // tracked subject rather than uniform noise.
  for (let i = 0; i < 420; i++) {
    const a = rnd() * Math.PI * 2;
    const r = Math.pow(rnd(), 0.55) * 210;
    out.push({
      x: 880 + Math.cos(a) * r * 1.15,
      y: 315 + Math.sin(a) * r,
      s: rnd() > 0.9 ? 3 : 2,
      o: 0.25 + rnd() * 0.75,
    });
  }
  return out;
}

export default function Image() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          background: "#000000",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: 64,
          position: "relative",
          fontFamily: "monospace",
        }}
      >
        {/* Tracked-feature field */}
        {marks().map((m, i) => (
          <div
            key={i}
            style={{
              position: "absolute",
              left: m.x,
              top: m.y,
              width: m.s,
              height: m.s,
              background: "#ffffff",
              opacity: m.o,
            }}
          />
        ))}

        {/* Corner lock, the same mark the cursor observer draws */}
        <div
          style={{
            position: "absolute",
            left: 806,
            top: 241,
            width: 148,
            height: 148,
            border: "1px solid rgba(255,255,255,0.55)",
            display: "flex",
          }}
        />

        <div style={{ display: "flex", justifyContent: "space-between" }}>
          <div style={{ fontSize: 20, letterSpacing: 8, color: "#ffffff", display: "flex" }}>
            AFTERTRACE
          </div>
          <div style={{ fontSize: 18, letterSpacing: 5, color: "#8a8a8a", display: "flex" }}>
            MACHINE VISION STUDY
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column" }}>
          <div
            style={{
              fontSize: 92,
              lineHeight: 0.92,
              letterSpacing: -3,
              color: "#ffffff",
              fontWeight: 700,
              display: "flex",
              flexDirection: "column",
              maxWidth: 620,
            }}
          >
            <span>See what</span>
            <span>cameras see</span>
          </div>
          <div
            style={{
              marginTop: 28,
              fontSize: 18,
              letterSpacing: 4,
              color: "#8a8a8a",
              display: "flex",
            }}
          >
            AFTER-TRACE.COM
          </div>
        </div>
      </div>
    ),
    size
  );
}
