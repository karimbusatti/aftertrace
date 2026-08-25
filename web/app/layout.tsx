import type { Metadata, Viewport } from "next";
import { Archivo, IBM_Plex_Mono } from "next/font/google";
import "./globals.css";

/*
  Two typefaces, two jobs.

  Archivo   - neo-grotesk. Human/editorial voice. Tight apertures hold up at
              very large display sizes without feeling like a UI font.
  Plex Mono - machine voice. Everything the system reports about itself:
              metadata, measurements, timers, state.

  Loaded via next/font so they are self-hosted and pre-loaded — no external
  request to fonts.googleapis.com on first paint.
*/
const grotesk = Archivo({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-grotesk",
  display: "swap",
});

const mono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Aftertrace",
  description:
    "An instrument for looking at what machine vision extracts from a moving image.",
  manifest: "/manifest.json",
  appleWebApp: {
    capable: true,
    statusBarStyle: "black-translucent",
    title: "Aftertrace",
  },
  icons: {
    icon: [
      { url: "/icons/icon-192.png", sizes: "192x192", type: "image/png" },
      { url: "/icons/icon-512.png", sizes: "512x512", type: "image/png" },
    ],
    apple: [
      { url: "/icons/apple-touch-icon.png", sizes: "180x180", type: "image/png" },
    ],
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  // Pinch zoom restored. Locking it out was an accessibility failure: users
  // who need to magnify text could not. Aesthetics do not justify that.
  themeColor: "#000000",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={`${grotesk.variable} ${mono.variable}`}>
      <body className="font-sans">{children}</body>
    </html>
  );
}
