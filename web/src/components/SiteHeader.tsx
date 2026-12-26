"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { ShieldAlert } from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Replay" },
  { href: "/account", label: "Account" },
  { href: "/results", label: "Results" },
];

export function SiteHeader() {
  const pathname = usePathname();

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
      <a
        href="#main-content"
        className="visually-hidden fixed top-2 left-2 z-50 rounded-md bg-blue-700 px-3 py-2 text-sm font-medium text-white shadow"
      >
        Skip to main content
      </a>
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <Link
            href="/"
            className="flex items-center gap-2 text-base font-semibold tracking-tight text-slate-900 no-underline"
          >
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
              <ShieldAlert className="h-4 w-4" aria-hidden="true" />
            </span>
            <span>Freeze or Watch</span>
          </Link>
          <span className="inline-flex items-center rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-900">
            Simulated data
          </span>
        </div>

        <nav aria-label="Primary">
          <ul className="flex items-center gap-1 sm:gap-2">
            {NAV_ITEMS.map((item) => {
              const isActive =
                item.href === "/"
                  ? pathname === "/"
                  : pathname === item.href || pathname.startsWith(`${item.href}/`);
              return (
                <li key={item.href}>
                  <Link
                    href={item.href}
                    aria-current={isActive ? "page" : undefined}
                    className={
                      isActive
                        ? "inline-flex items-center border-b-2 border-blue-700 px-3 py-1.5 text-sm font-semibold text-blue-800"
                        : "inline-flex items-center border-b-2 border-transparent px-3 py-1.5 text-sm font-medium text-slate-600 hover:border-slate-300 hover:text-slate-900"
                    }
                  >
                    {item.label}
                  </Link>
                </li>
              );
            })}
          </ul>
        </nav>
      </div>
    </header>
  );
}
