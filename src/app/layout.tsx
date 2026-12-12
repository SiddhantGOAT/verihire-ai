import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import Link from "next/link";
import { Bricolage_Grotesque, IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google";
import "./globals.css";

const display = Bricolage_Grotesque({ subsets: ["latin"], variable: "--font-bricolage", display: "swap" });
const sans = IBM_Plex_Sans({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-plex-sans", display: "swap" });
const mono = IBM_Plex_Mono({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-plex-mono", display: "swap" });

export const metadata: Metadata = {
  title: { default: "VeriHire AI — is this internship real?", template: "%s · VeriHire AI" },
  description:
    "Paste a job posting, upload a screenshot or scan from your browser. VeriHire AI scores recruitment fraud risk from 0 to 100 and shows the exact phrases and red flags behind the score.",
};

export const viewport: Viewport = { themeColor: "#07080d" };

function Logo() {
  return (
    <svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true">
      <rect width="30" height="30" rx="8" fill="#151826" stroke="rgba(255,255,255,0.14)" />
      <path d="M7 19a8 8 0 0 1 16 0" fill="none" stroke="#3c4158" strokeWidth="2.6" strokeLinecap="round" />
      <path d="M7 19a8 8 0 0 1 11.2-7.3" fill="none" stroke="#a394ff" strokeWidth="2.6" strokeLinecap="round" />
      <circle cx="15" cy="19" r="1.9" fill="#e9ebf2" />
    </svg>
  );
}

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${sans.variable} ${mono.variable}`}>
      <body className="antialiased">
        <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-surface focus:px-4 focus:py-2">
          Skip to content
        </a>
        <header className="mx-auto flex w-full max-w-6xl items-center justify-between gap-4 px-4 py-5 sm:px-6">
          <Link href="/" className="flex items-center gap-2.5">
            <Logo />
            <span className="font-display text-lg font-semibold tracking-tight">VeriHire AI</span>
          </Link>
          <nav aria-label="Primary" className="flex items-center gap-1 text-sm">
            <Link href="/" className="rounded-full px-3.5 py-2 text-muted transition-colors hover:bg-white/5 hover:text-fg">
              Scanner
            </Link>
            <Link href="/model" className="rounded-full px-3.5 py-2 text-muted transition-colors hover:bg-white/5 hover:text-fg">
              Model card
            </Link>
          </nav>
        </header>
        <main id="main" className="mx-auto w-full max-w-6xl px-4 pb-20 sm:px-6">
          {children}
        </main>
      </body>
    </html>
  );
}
