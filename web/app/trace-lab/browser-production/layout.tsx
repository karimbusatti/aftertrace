import type { Viewport } from "next";

/**
 * The browser runs edge to edge, under the notch and the home indicator, so
 * the footage can take the whole screen. That only works if the page is told
 * it may cover the safe areas; without `viewport-fit=cover` every
 * `env(safe-area-inset-*)` reads zero on iOS and the chrome collides with the
 * status bar.
 *
 * Scoped to this route on purpose: the homepage has not been laid out for it.
 */
export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#000000",
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return children;
}
