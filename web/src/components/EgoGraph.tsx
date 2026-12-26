"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import type { EgoEdge } from "@/lib/types";
import { fmtChannel, fmtMoney } from "@/lib/format";

interface EgoGraphProps {
  accountId: string;
  edges: EgoEdge[];
  frozen: boolean;
  knownAccountIds: Set<string>;
}

export function EgoGraph({ accountId, edges, frozen, knownAccountIds }: EgoGraphProps) {
  const [scope, setScope] = useState<"window" | "prior" | "all">("window");
  const [selected, setSelected] = useState<EgoEdge | null>(null);

  const filtered = useMemo(() => {
    if (scope === "window") return edges.filter((e) => e.is_window);
    if (scope === "prior") return edges.filter((e) => !e.is_window);
    return edges;
  }, [edges, scope]);

  // Aggregate by (src, dst) for cleaner SVG layout
  const aggregated = useMemo(() => {
    const map = new Map<string, EgoEdge>();
    for (const e of filtered) {
      const key = `${e.src}->${e.dst}`;
      const prev = map.get(key);
      if (!prev) {
        map.set(key, { ...e, channels: [...e.channels] });
      } else {
        prev.total_amt += e.total_amt;
        prev.count += e.count;
        prev.blocked_count += e.blocked_count;
        prev.is_window = prev.is_window || e.is_window;
        prev.channels = Array.from(new Set([...prev.channels, ...e.channels]));
      }
    }
    return Array.from(map.values());
  }, [filtered]);

  const incoming = useMemo(
    () =>
      aggregated
        .filter((e) => e.dst === accountId)
        .sort((a, b) => b.total_amt - a.total_amt)
        .slice(0, 12),
    [aggregated, accountId]
  );

  const outgoing = useMemo(
    () =>
      aggregated
        .filter((e) => e.src === accountId)
        .sort((a, b) => b.total_amt - a.total_amt)
        .slice(0, 12),
    [aggregated, accountId]
  );

  const maxAmt = Math.max(
    1,
    ...incoming.map((e) => e.total_amt),
    ...outgoing.map((e) => e.total_amt)
  );

  const totalRows = Math.max(incoming.length, outgoing.length, 3);
  const svgWidth = 760;
  const svgHeight = Math.max(300, totalRows * 50 + 72);
  const boxW = 116;
  const leftBoxX = 12;
  const leftEdgeX = leftBoxX + boxW; // 128 — exact right edge of sender boxes
  const centerW = 124;
  const centerX = svgWidth / 2; // 380
  const centerLeftX = centerX - centerW / 2; // 318
  const centerRightX = centerX + centerW / 2; // 442
  const rightBoxX = svgWidth - 12 - boxW; // 632 — exact left edge of destination boxes
  const centerY = svgHeight / 2;

  const yPos = (idx: number, count: number) => {
    if (count <= 1) return centerY;
    const usable = svgHeight - 88;
    return 44 + (idx / (count - 1)) * usable;
  };

  const hiddenIn = Math.max(0, aggregated.filter((e) => e.dst === accountId).length - incoming.length);
  const hiddenOut = Math.max(0, aggregated.filter((e) => e.src === accountId).length - outgoing.length);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1" role="group" aria-label="Edge time range">
          {(
            [
              ["window", "Days 22–30"],
              ["prior", "Prior 7 days"],
              ["all", "All (15 days)"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => {
                setScope(key);
                setSelected(null);
              }}
              aria-pressed={scope === key}
              className={
                scope === key
                  ? "rounded-md bg-white px-2.5 py-1 text-xs font-semibold text-slate-900 shadow-sm"
                  : "rounded-md px-2.5 py-1 text-xs font-medium text-slate-600 hover:text-slate-900"
              }
            >
              {label}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 bg-blue-600" aria-hidden="true" />
            Inflow
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 bg-slate-500" aria-hidden="true" />
            Outflow
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-rose-600" aria-hidden="true" />
            Blocked after freeze
          </span>
        </div>
      </div>

      <figure className="rounded-lg border border-slate-200 bg-slate-50/60 p-2">
        {incoming.length === 0 && outgoing.length === 0 ? (
          <div className="flex h-44 items-center justify-center text-sm text-slate-500">
            No edges recorded in this time range.
          </div>
        ) : (
          <>
            <p className="mb-1.5 px-1 text-[11px] font-medium text-slate-500 md:hidden">
              Scroll graph sideways for readable labels, or open the counterparty table below →
            </p>
            <div className="graph-scroll">
              <svg
                viewBox={`0 0 ${svgWidth} ${svgHeight}`}
                className="h-auto w-full min-w-[680px]"
                role="img"
                aria-label={`Money-flow graph for ${accountId} showing ${incoming.length} incoming senders and ${outgoing.length} outgoing destinations.`}
              >
            <title>Money-flow graph for {accountId}</title>
            <defs>
              <marker
                id="arrow-in"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="9"
                markerHeight="9"
                markerUnits="userSpaceOnUse"
                orient="auto"
              >
                <path d="M 0 1 L 9 5 L 0 9 z" fill="#2563eb" />
              </marker>
              <marker
                id="arrow-out"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="9"
                markerHeight="9"
                markerUnits="userSpaceOnUse"
                orient="auto"
              >
                <path d="M 0 1 L 9 5 L 0 9 z" fill="#64748b" />
              </marker>
              <marker
                id="arrow-blocked"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="9"
                markerHeight="9"
                markerUnits="userSpaceOnUse"
                orient="auto"
              >
                <path d="M 0 1 L 9 5 L 0 9 z" fill="#be123c" />
              </marker>
            </defs>

            {/* Incoming edges */}
            {incoming.map((e, i) => {
              const y1 = yPos(i, incoming.length);
              const strokeW = 1.4 + (e.total_amt / maxAmt) * 4.2;
              const isExt = e.src.startsWith("ext_");
              const isSel = selected?.src === e.src && selected?.dst === e.dst;
              const cp1x = leftEdgeX + 72;
              const cp2x = centerLeftX - 72;
              return (
                <g key={`in-${e.src}`} className="cursor-pointer" onClick={() => setSelected(e)}>
                  <path
                    d={`M ${leftEdgeX} ${y1} C ${cp1x} ${y1}, ${cp2x} ${centerY}, ${centerLeftX - 2} ${centerY}`}
                    fill="none"
                    stroke={isSel ? "#1e3a8a" : "#2563eb"}
                    strokeOpacity={isSel ? 1 : 0.65}
                    strokeWidth={strokeW}
                    markerEnd="url(#arrow-in)"
                  />
                  <rect
                    x={leftBoxX}
                    y={y1 - 13}
                    width={boxW}
                    height={26}
                    rx={6}
                    fill={isSel ? "#eff6ff" : isExt ? "#f1f5f9" : "#ffffff"}
                    stroke={isSel ? "#1d4ed8" : "#cbd5e1"}
                    strokeWidth={isSel ? 2 : 1}
                  />
                  <text x={leftBoxX + boxW / 2} y={y1 + 4} textAnchor="middle" fontSize="11" fill="#0f172a" fontFamily="ui-monospace, monospace">
                    {e.src}
                  </text>
                  <text
                    x={leftEdgeX + 10}
                    y={y1 <= centerY ? y1 - 8 : y1 + 15}
                    fontSize="11"
                    fill="#1e40af"
                    fontWeight="600"
                    paintOrder="stroke"
                    stroke="#f8fafc"
                    strokeWidth="5"
                    strokeLinejoin="round"
                  >
                    {fmtMoney(e.total_amt)}
                  </text>
                </g>
              );
            })}

            {/* Outgoing edges */}
            {outgoing.map((e, i) => {
              const y2 = yPos(i, outgoing.length);
              const strokeW = 1.4 + (e.total_amt / maxAmt) * 4.2;
              const hasBlocked = e.blocked_count > 0;
              const isExt = e.dst.startsWith("ext_");
              const isSel = selected?.src === e.src && selected?.dst === e.dst;
              const cp1x = centerRightX + 72;
              const cp2x = rightBoxX - 72;
              return (
                <g key={`out-${e.dst}`} className="cursor-pointer" onClick={() => setSelected(e)}>
                  <path
                    d={`M ${centerRightX} ${centerY} C ${cp1x} ${centerY}, ${cp2x} ${y2}, ${rightBoxX - 2} ${y2}`}
                    fill="none"
                    stroke={hasBlocked ? "#be123c" : isSel ? "#0f172a" : "#64748b"}
                    strokeOpacity={isSel || hasBlocked ? 0.95 : 0.65}
                    strokeWidth={strokeW}
                    strokeDasharray={hasBlocked ? "6 4" : undefined}
                    markerEnd={hasBlocked ? "url(#arrow-blocked)" : "url(#arrow-out)"}
                  />
                  <rect
                    x={rightBoxX}
                    y={y2 - 13}
                    width={boxW}
                    height={26}
                    rx={6}
                    fill={hasBlocked ? "#fff1f2" : isSel ? "#f1f5f9" : isExt ? "#f1f5f9" : "#ffffff"}
                    stroke={hasBlocked ? "#e11d48" : isSel ? "#334155" : "#cbd5e1"}
                    strokeWidth={isSel ? 2 : 1}
                  />
                  <text x={rightBoxX + boxW / 2} y={y2 + 4} textAnchor="middle" fontSize="11" fill={hasBlocked ? "#881337" : "#0f172a"} fontFamily="ui-monospace, monospace">
                    {e.dst}
                  </text>
                  <text
                    x={rightBoxX - 18}
                    y={y2 <= centerY ? y2 - 8 : y2 + 15}
                    textAnchor="end"
                    fontSize="11"
                    fill={hasBlocked ? "#9f1239" : "#334155"}
                    fontWeight="600"
                    paintOrder="stroke"
                    stroke="#f8fafc"
                    strokeWidth="5"
                    strokeLinejoin="round"
                  >
                    {fmtMoney(e.total_amt)}{hasBlocked ? ` (${e.blocked_count} blk)` : ""}
                  </text>
                </g>
              );
            })}

            {/* Center account node */}
            <rect
              x={centerLeftX}
              y={centerY - 28}
              width={centerW}
              height={56}
              rx={10}
              fill={frozen ? "#fff1f2" : "#eff6ff"}
              stroke={frozen ? "#be123c" : "#1d4ed8"}
              strokeWidth={2.5}
            />
            <text x={centerX} y={centerY - 4} textAnchor="middle" fontSize="12" fontWeight="700" fill="#0f172a" fontFamily="ui-monospace, monospace">
              {accountId}
            </text>
            <text x={centerX} y={centerY + 14} textAnchor="middle" fontSize="10" fontWeight="600" fill={frozen ? "#9f1239" : "#1e40af"}>
              {frozen ? "FROZEN" : "ACTIVE"}
            </text>
              </svg>
            </div>
          </>
        )}
        <figcaption className="mt-2 flex flex-wrap items-center justify-between gap-2 px-1 text-xs text-slate-600">
          <span>
            Showing top {incoming.length} incoming and {outgoing.length} outgoing counterparties
            {hiddenIn + hiddenOut > 0 ? ` (${hiddenIn} more incoming, ${hiddenOut} more outgoing in table below)` : ""}. Click an edge for details.
          </span>
          {selected && (
            <span className="rounded bg-white px-2 py-1 font-medium text-slate-800 shadow-sm ring-1 ring-slate-200">
              {selected.src} → {selected.dst}: {fmtMoney(selected.total_amt, 2)} ({selected.count} txns
              {selected.blocked_count > 0 ? `, ${selected.blocked_count} blocked` : ""},{" "}
              {selected.channels.map(fmtChannel).join(", ")})
            </span>
          )}
        </figcaption>
      </figure>

      {/* Accessible semantic table fallback & complete edge list */}
      <details className="rounded-lg border border-slate-200 bg-white">
        <summary className="cursor-pointer px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50">
          View all {aggregated.length} counterparties as a table
        </summary>
        <div className="table-wrapper max-h-64 border-t border-slate-200" tabIndex={0} role="region" aria-label="Counterparty edges table">
          <table className="w-full text-left text-xs">
            <caption className="visually-hidden">Aggregated money-flow edges for {accountId}</caption>
            <thead className="text-slate-600">
              <tr>
                <th scope="col" className="px-3 py-2 font-semibold">Direction</th>
                <th scope="col" className="px-3 py-2 font-semibold">Counterparty</th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">Amount</th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">Txns</th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">Blocked</th>
                <th scope="col" className="px-3 py-2 font-semibold">Rails</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {aggregated
                .slice()
                .sort((a, b) => b.total_amt - a.total_amt)
                .map((e) => {
                  const isIn = e.dst === accountId;
                  const cp = isIn ? e.src : e.dst;
                  return (
                    <tr key={`${e.src}-${e.dst}`} className="hover:bg-slate-50">
                      <td className="px-3 py-1.5 font-medium">{isIn ? "Inflow" : "Outflow"}</td>
                      <td className="px-3 py-1.5 font-mono">
                        {knownAccountIds.has(cp) ? (
                          <Link href={`/account?id=${encodeURIComponent(cp)}`} className="text-blue-700 underline decoration-blue-300 underline-offset-2 hover:text-blue-900">
                            {cp}
                          </Link>
                        ) : (
                          cp
                        )}
                      </td>
                      <td className="px-3 py-1.5 text-right">{fmtMoney(e.total_amt, 2)}</td>
                      <td className="px-3 py-1.5 text-right">{e.count}</td>
                      <td className="px-3 py-1.5 text-right">{e.blocked_count > 0 ? e.blocked_count : "—"}</td>
                      <td className="px-3 py-1.5 text-slate-600">{e.channels.map(fmtChannel).join(", ")}</td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
