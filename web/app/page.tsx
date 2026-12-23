import type { Metadata } from "next";
import { Syne } from "next/font/google";
import { Aftertrace } from "@/components/trace/Aftertrace";

const display = Syne({ subsets: ["latin"], weight: ["700"], variable: "--font-display", display: "swap" });

const title = "Aftertrace: see what cameras see";
const description =
  "Aftertrace finds the people in a video, follows them, and turns them into surveillance art. Eight effects, on your own camera or clip. Nothing is uploaded.";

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
