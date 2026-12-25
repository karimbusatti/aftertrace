import type { Metadata } from "next";
import { Syne } from "next/font/google";
import { Aftertrace } from "@/components/trace/Aftertrace";

const display = Syne({ subsets: ["latin"], weight: ["700"], variable: "--font-display", display: "swap" });

const title = "Aftertrace: see what cameras see";
const description =
  "Six things a camera has to get right to follow you, and how to break each one. Then try it on your own camera or clip: eight effects, nothing is uploaded.";

export const metadata: Metadata = {
  title,
  description,
  alternates: { canonical: "/" },
  openGraph: { title, description, siteName: "Aftertrace", type: "website", url: "https://after-trace.com" },
  twitter: { card: "summary_large_image", title, description },
};

export default function Home() {
  return <div className={display.variable}><Aftertrace /></div>;
}
