import type { Metadata, Viewport } from "next";
import { Archivo, IBM_Plex_Mono, Newsreader } from "next/font/google";
import "./globals.css";

/*
  Three typefaces, three jobs.

  Newsreader - the human voice. Chosen in Claude Design over Libre Caslon
               Display: Caslon's display cut has wide ball terminals and
               stressed thin strokes, and at 31px on black those read as
               heritage — the art-book register this work is trying to leave.
               Newsreader was cut for screen text, so its terminals are blunter
               and its contrast lower; set large it holds severity rather than
               elegance, and sits closer to a public record than a museum label.
               It also pairs better with Plex Mono, being a screen face rather
               than a print revival.
  Archivo    - neo-grotesk. Retained for existing interface text.
  Plex Mono  - machine voice, AND the glyph field itself. Not interchangeable:
               the media ramp's ink coverage was measured against this exact
               face, so swapping it invalidates the ramp.

  Loaded via next/font so they are self-hosted and pre-loaded — no external
  request to fonts.googleapis.com on first paint.
*/
const human = Newsreader({
  subsets: ["latin"],
  weight: ["400"],
  variable: "--font-human",
  display: "swap",
  // Only the benches use it, so the homepage should not wait for it.
  preload: false,
});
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

const DESCRIPTION =
  "An instrument for looking at what machine vision extracts from a moving image — and what it never understood in the first place.";

export const metadata: Metadata = {
  metadataBase: new URL("https://after-trace.com"),
  title: "Aftertrace — See what cameras see",
  description: DESCRIPTION,
  openGraph: {
    title: "Aftertrace — See what cameras see",
    description: DESCRIPTION,
    siteName: "Aftertrace",
    type: "website",
    url: "https://after-trace.com",
  },
  twitter: {
    card: "summary_large_image",
    title: "Aftertrace — See what cameras see",
    description: DESCRIPTION,
  },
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
    <html lang="en" className={`${grotesk.variable} ${mono.variable} ${human.variable}`}>
      <body className="font-sans">{children}</body>
    </html>
  );
}
