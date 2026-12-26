import type { Metadata } from "next";
import "./globals.css";
import { SiteHeader } from "@/components/SiteHeader";

export const metadata: Metadata = {
  title: "Freeze or Watch — Simulated Mule Account Replay",
  description:
    "Interactive static replay of a simulated money-mule detection and debit-freeze decision system.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="flex min-h-screen flex-col">
        <SiteHeader />
        <main id="main-content" tabIndex={-1} className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
          {children}
        </main>
        <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-500">
          <div className="mx-auto max-w-7xl px-4 sm:px-6">
            Freeze or Watch runs entirely on simulated transactions. Static export — no live backend, no real customer data.
          </div>
        </footer>
      </body>
    </html>
  );
}
