"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowDownRight, ArrowLeft, ArrowUpRight, Eye, EyeOff, ShieldBan } from "lucide-react";
import { fetchDemoData } from "@/lib/data";
import type { DemoData } from "@/lib/types";
import {
  DAY_SEC,
  fmtAccountType,
  fmtChannel,
  fmtMoney,
  fmtScore,
  fmtSimTime,
} from "@/lib/format";
import { SimBanner } from "./SimBanner";
import { OutcomeBadge } from "./OutcomeBadge";
import { EgoGraph } from "./EgoGraph";

const DEFAULT_ACCOUNT = "acct_00090";

function cleanReasonFact(text: string): string {
  const withoutSuffix = text.replace(/\s+[—-]\s+(raised|lowered)\s+raw mule score\s+\([^)]+\)\s*$/i, "");
  return withoutSuffix.replace(/(\b\d+)\s+([a-z][a-z\s-]*?)\(s\)/gi, (_m, num: string, noun: string) =>
    num === "1" ? `${num} ${noun}` : `${num} ${noun}s`
  );
}

export function AccountView() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const [data, setData] = useState<DemoData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [revealTruth, setRevealTruth] = useState(false);
  const [explainIdx, setExplainIdx] = useState(0);
  const decisionsScrollRef = useRef<HTMLDivElement | null>(null);
  const freezeRowRef = useRef<HTMLTableRowElement | null>(null);

  useEffect(() => {
    fetchDemoData()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const requestedId = searchParams.get("id") || DEFAULT_ACCOUNT;

  const pickerAccounts = useMemo(() => {
    if (!data) return [];
    return Object.values(data.accounts)
      .filter((a) => revealTruth || a.visible_without_reveal)
      .sort((a, b) => {
        if (a.frozen !== b.frozen) return a.frozen ? -1 : 1;
        return b.peak_p_cal - a.peak_p_cal;
      });
  }, [data, revealTruth]);

  const acct = useMemo(() => {
    if (!data) return null;
    const found = data.accounts[requestedId];
    if (found && (revealTruth || found.visible_without_reveal)) return found;
    return data.accounts[DEFAULT_ACCOUNT] ?? pickerAccounts[0] ?? null;
  }, [data, requestedId, revealTruth, pickerAccounts]);

  useEffect(() => {
    setExplainIdx(0);
  }, [acct?.id]);

  // Scroll decision history container directly to the freeze row when present
  useEffect(() => {
    const container = decisionsScrollRef.current;
    const row = freezeRowRef.current;
    if (!container || !row) return;
    const cRect = container.getBoundingClientRect();
    const rRect = row.getBoundingClientRect();
    const offsetWithin = rRect.top - cRect.top + container.scrollTop;
    container.scrollTop = Math.max(0, offsetWithin - container.clientHeight / 2 + rRect.height / 2);
  }, [acct?.id, acct?.scores.length]);

  const knownAccountIds = useMemo(() => {
    if (!data) return new Set<string>();
    return new Set(
      Object.values(data.accounts)
        .filter((a) => revealTruth || a.visible_without_reveal)
        .map((a) => a.id)
    );
  }, [data, revealTruth]);

  if (error) {
    return (
      <div className="card p-6 text-rose-800">
        <p className="font-semibold">Failed to load account data</p>
        <p className="mt-1 text-sm">{error}</p>
      </div>
    );
  }

  if (!data || !acct) {
    return (
      <div className="space-y-4">
        <SimBanner illustration />
        <div className="card flex h-64 items-center justify-center text-sm text-slate-500">
          Loading account inspector…
        </div>
      </div>
    );
  }

  const gt = revealTruth ? data.ground_truth.accounts[acct.id] : undefined;
  const hiddenRequested =
    data.accounts[requestedId] && !data.accounts[requestedId].visible_without_reveal && !revealTruth;
  const activeExplanation = acct.explanations[explainIdx] ?? acct.explanations[0] ?? null;

  const chartData = acct.scores.map((s) => ({
    t_sec: s.t_sec,
    day: Number((s.t_sec / DAY_SEC).toFixed(3)),
    p_cal: s.p_cal,
    p_raw: s.p_raw,
    action: s.action,
    amt: s.amt,
    ch: s.ch,
    dir: s.dir,
  }));

  const maxAbsContrib = activeExplanation
    ? Math.max(0.25, ...activeExplanation.reasons.map((r) => Math.abs(r.contribution)))
    : 1;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex w-full min-w-0 flex-wrap items-center gap-2.5 sm:w-auto sm:gap-3">
          <Link
            href="/"
            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
            Back to Replay
          </Link>
          <div className="flex w-full min-w-0 items-center gap-2 sm:w-auto">
            <label htmlFor="account-picker" className="shrink-0 text-xs font-semibold text-slate-700">
              Account:
            </label>
            <select
              id="account-picker"
              value={acct.id}
              onChange={(e) => router.push(`/account?id=${encodeURIComponent(e.target.value)}`)}
              className="min-w-0 max-w-full flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs font-semibold text-slate-900 sm:flex-initial"
            >
              {pickerAccounts.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.id} — {a.frozen ? "FROZEN" : `p=${a.peak_p_cal.toFixed(2)}`} ({fmtAccountType(a.account_type)})
                </option>
              ))}
            </select>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setRevealTruth((v) => !v)}
          aria-pressed={revealTruth}
          className={
            revealTruth
              ? "inline-flex items-center gap-2 rounded-lg border border-rose-300 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-900 hover:bg-rose-100"
              : "inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50"
          }
        >
          {revealTruth ? <Eye className="h-3.5 w-3.5" aria-hidden="true" /> : <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />}
          {revealTruth ? "Hide ground truth" : "Reveal ground truth"}
        </button>
      </div>

      <SimBanner illustration />

      {hiddenRequested && (
        <div role="note" className="rounded-lg border border-slate-300 bg-slate-100 px-3.5 py-2 text-xs text-slate-700">
          Account <code className="font-mono font-semibold">{requestedId}</code> did not alert or freeze in this replay, so it is hidden while ground truth is off. Showing{" "}
          <code className="font-mono font-semibold">{acct.id}</code> instead.
        </div>
      )}

      {/* Account Header Summary */}
      <section className="card p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="font-mono text-2xl font-bold tracking-tight text-slate-900">
                {acct.id}
              </h1>
              {acct.frozen ? (
                <span className="inline-flex items-center gap-1 rounded-full border border-rose-300 bg-rose-50 px-2.5 py-0.5 text-xs font-semibold text-rose-900">
                  <ShieldBan className="h-3.5 w-3.5" aria-hidden="true" />
                  Frozen{acct.frozen_at_sec != null ? ` (${fmtSimTime(acct.frozen_at_sec)})` : ""}
                </span>
              ) : (
                <span className="inline-flex items-center rounded-full border border-slate-200 bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
                  Not frozen
                </span>
              )}
              {gt && <OutcomeBadge gt={gt} />}
            </div>
            <p className="text-xs text-slate-600">
              {fmtAccountType(acct.account_type)} · bank <code className="font-mono">{acct.bank_id}</code> · false-freeze cost{" "}
              <strong className="text-slate-900">{fmtMoney(acct.false_freeze_cost)}</strong>
            </p>
          </div>

          <dl className="grid w-full grid-cols-2 gap-3 border-t border-slate-100 pt-3 text-left sm:w-auto sm:grid-cols-4 sm:gap-4 sm:border-t-0 sm:pt-0 sm:text-right">
            <div>
              <dt className="text-xs text-slate-500">Peak p (cal)</dt>
              <dd className="font-mono text-lg font-bold text-slate-900 tabular-nums">{fmtScore(acct.peak_p_cal)}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Peak p (raw)</dt>
              <dd className="font-mono text-lg font-bold text-slate-700 tabular-nums">{fmtScore(acct.peak_p_raw)}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Window txns</dt>
              <dd className="font-mono text-lg font-bold text-slate-900 tabular-nums">{acct.n_txns_window}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-500">Blocked outflows</dt>
              <dd className="font-mono text-lg font-bold text-rose-800 tabular-nums">{acct.blocked_outflows}</dd>
            </div>
          </dl>
        </div>

        {gt && (
          <div className="mt-4 flex flex-wrap gap-x-6 gap-y-2 border-t border-rose-200 pt-3 text-xs text-rose-950">
            <span>
              <strong>Mule:</strong> {gt.is_mule ? "Yes" : "No"} (active in window: {gt.is_active_mule ? "Yes" : "No"})
            </span>
            <span>
              <strong>Rent-split target:</strong> {gt.is_rent_split_target ? "Yes" : "No"}
            </span>
            <span>
              <strong>Stolen held at freeze:</strong> {fmtMoney(gt.stolen_held_at_freeze, 2)}
            </span>
            <span>
              <strong>Stolen held incl. post-freeze:</strong> {fmtMoney(gt.stolen_held_after_freeze, 2)}
            </span>
          </div>
        )}
      </section>

      {/* Score over time + Plain-English LightGBM reasons */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <section className="card p-5 lg:col-span-6" aria-labelledby="score-chart-heading">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 id="score-chart-heading" className="text-base font-semibold text-slate-900">
                Score Over Time
              </h2>
              <p className="text-xs text-slate-500">
                Calibrated <code className="font-mono">p_cal</code> vs raw <code className="font-mono">p_raw</code> against freeze threshold {data.meta.threshold.toFixed(2)}.
              </p>
            </div>
          </div>

          <div className="mt-3 h-72 w-full">
            {chartData.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">
                No scored decisions for this account in days 22–30.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 26, right: 18, left: -16, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="day"
                    type="number"
                    domain={[data.meta.window_days[0], data.meta.window_days[1]]}
                    tickFormatter={(d: number) => `D${d.toFixed(0)}`}
                    tick={{ fontSize: 11, fill: "#64748b" }}
                  />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#64748b" }} />
                  <Tooltip
                    contentStyle={{ fontSize: 12, borderRadius: 8, borderColor: "#cbd5e1" }}
                    labelFormatter={(d) => fmtSimTime(Number(d) * DAY_SEC)}
                    formatter={(val, name) => [
                      Number(val).toFixed(4),
                      name === "p_cal" ? "Calibrated p_cal" : "Raw p_raw",
                    ]}
                  />
                  <ReferenceLine
                    y={data.meta.threshold}
                    stroke="#be123c"
                    strokeDasharray="5 4"
                    label={{ value: `thr ${data.meta.threshold.toFixed(2)}`, position: "insideTopRight", fill: "#9f1239", fontSize: 11 }}
                  />
                  {acct.frozen_at_sec != null && (
                    <ReferenceLine
                      x={acct.frozen_at_sec / DAY_SEC}
                      stroke="#be123c"
                      strokeWidth={2}
                      label={{ value: "Freeze", position: "top", offset: 6, fill: "#9f1239", fontSize: 11, fontWeight: 600 }}
                    />
                  )}
                  <Line type="monotone" dataKey="p_raw" stroke="#94a3b8" strokeWidth={1.5} dot={{ r: 2 }} isAnimationActive={false} />
                  <Line type="monotone" dataKey="p_cal" stroke="#1d4ed8" strokeWidth={2.5} dot={{ r: 3 }} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
          <div className="mt-2 flex items-center gap-4 text-xs text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-0.5 w-4 bg-blue-700" aria-hidden="true" />
              Calibrated score (p_cal)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-0.5 w-4 bg-slate-400" aria-hidden="true" />
              Raw score (p_raw)
            </span>
          </div>
        </section>

        {/* Plain-English pred_contrib */}
        <section className="card p-5 lg:col-span-6" aria-labelledby="explain-heading">
          <h2 id="explain-heading" className="text-base font-semibold text-slate-900">
            Why the Model Scored It This Way
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Exact LightGBM TreeSHAP (<code className="font-mono">pred_contrib</code>) contributions to raw log-odds margin before isotonic calibration.
          </p>

          {acct.explanations.length === 0 ? (
            <div className="mt-6 rounded-lg border border-slate-200 bg-slate-50 p-4 text-sm text-slate-500">
              No exported explanation snapshots for this account.
            </div>
          ) : (
            <div className="mt-3 space-y-3">
              {acct.explanations.length > 1 && (
                <div className="flex flex-wrap gap-1.5" role="group" aria-label="Decision explanation selector">
                  {acct.explanations.map((ex, i) => (
                    <button
                      key={`${ex.label}-${ex.txn_id}`}
                      type="button"
                      onClick={() => setExplainIdx(i)}
                      aria-pressed={explainIdx === i}
                      className={
                        explainIdx === i
                          ? "rounded-md bg-slate-900 px-2.5 py-1 text-xs font-semibold text-white"
                          : "rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                      }
                    >
                      {ex.label}
                    </button>
                  ))}
                </div>
              )}

              {activeExplanation && (
                <>
                  <div className="grid grid-cols-2 gap-2 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs sm:grid-cols-4 tabular-nums">
                    <div>
                      <span className="text-slate-500">Time</span>
                      <p className="font-mono font-semibold text-slate-900">{fmtSimTime(activeExplanation.t_sec)}</p>
                    </div>
                    <div>
                      <span className="text-slate-500">Margin (base → total)</span>
                      <p className="font-mono font-semibold text-slate-900">
                        {activeExplanation.base_margin.toFixed(2)} → {activeExplanation.raw_margin.toFixed(2)}
                      </p>
                    </div>
                    <div>
                      <span className="text-slate-500">p_raw → p_cal</span>
                      <p className="font-mono font-semibold text-slate-900">
                        {fmtScore(activeExplanation.p_raw)} → {fmtScore(activeExplanation.p_cal)}
                      </p>
                    </div>
                    <div>
                      <span className="text-slate-500">Action</span>
                      <p className={activeExplanation.action === "FREEZE" ? "font-bold text-rose-800" : "font-semibold text-slate-800"}>
                        {activeExplanation.action}
                      </p>
                    </div>
                  </div>

                  <ul className="space-y-2">
                    {activeExplanation.reasons.map((r) => {
                      const raised = r.effect === "raised";
                      const barPct = Math.min(100, (Math.abs(r.contribution) / maxAbsContrib) * 100);
                      return (
                        <li key={r.feature} className="space-y-1">
                          <div className="flex items-start justify-between gap-2 text-xs">
                            <span className="text-slate-800">
                              <span
                                className={
                                  raised
                                    ? "mr-1.5 inline-flex items-center whitespace-nowrap rounded bg-rose-100 px-1 py-0.5 font-semibold text-rose-900"
                                    : "mr-1.5 inline-flex items-center whitespace-nowrap rounded bg-emerald-100 px-1 py-0.5 font-semibold text-emerald-900"
                                }
                              >
                                {raised ? (
                                  <>
                                    <ArrowUpRight className="h-3 w-3" aria-hidden="true" /> Raised
                                  </>
                                ) : (
                                  <>
                                    <ArrowDownRight className="h-3 w-3" aria-hidden="true" /> Lowered
                                  </>
                                )}
                              </span>
                              {cleanReasonFact(r.text)}
                            </span>
                            <code className="shrink-0 font-mono text-[11px] font-semibold text-slate-700 tabular-nums">
                              {r.contribution >= 0 ? "+" : ""}
                              {r.contribution.toFixed(3)}
                            </code>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100" aria-hidden="true">
                            <div
                              className={raised ? "h-full rounded-full bg-rose-500" : "h-full rounded-full bg-emerald-500"}
                              style={{ width: `${barPct}%` }}
                            />
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Ego Graph */}
      <section className="card p-5" aria-labelledby="egograph-heading">
        <h2 id="egograph-heading" className="text-base font-semibold text-slate-900">
          Money-Flow Graph
        </h2>
        <p className="mb-3 text-xs text-slate-500">
          Incoming senders (left) and outgoing destinations (right). Dashed red arrows indicate outbound transfers blocked by the freeze.
        </p>
        <EgoGraph
          accountId={acct.id}
          edges={acct.edges}
          frozen={acct.frozen}
          knownAccountIds={knownAccountIds}
        />
      </section>

      {/* Decision history table */}
      <section className="card" aria-labelledby="decisions-heading">
        <div className="border-b border-slate-200 px-4 py-3">
          <h2 id="decisions-heading" className="text-base font-semibold text-slate-900">
            Scored Decision History ({acct.scores.length})
          </h2>
        </div>
        <p className="border-b border-slate-100 bg-slate-50 px-4 py-1 text-[11px] font-medium text-slate-500 sm:hidden">
          Swipe table sideways to see Balance, scores &amp; Action →
        </p>
        <div
          ref={decisionsScrollRef}
          className="table-wrapper max-h-80"
          tabIndex={0}
          role="region"
          aria-labelledby="decisions-heading"
        >
          <table className="w-full text-left text-xs">
            <caption className="visually-hidden">All scored decisions for {acct.id} in days 22–30</caption>
            <thead className="border-b border-slate-200 text-[11px] uppercase tracking-wide text-slate-600">
              <tr>
                <th scope="col" className="px-4 py-2 font-semibold">Time</th>
                <th scope="col" className="px-3 py-2 font-semibold">Direction</th>
                <th scope="col" className="px-3 py-2 font-semibold">Rail</th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">Amount</th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">Balance</th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">p_raw</th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">p_cal</th>
                <th scope="col" className="px-4 py-2 font-semibold">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {acct.scores.map((s) => (
                <tr
                  key={`${s.txn_id}-${s.dir}`}
                  ref={s.action === "FREEZE" ? freezeRowRef : undefined}
                  className={
                    s.action === "FREEZE"
                      ? "border-l-4 border-l-rose-600 bg-rose-50 font-medium"
                      : "hover:bg-slate-50"
                  }
                >
                  <td className="whitespace-nowrap px-4 py-2 font-mono">{fmtSimTime(s.t_sec)}</td>
                  <td className="px-3 py-2 uppercase">{s.dir}</td>
                  <td className="px-3 py-2 text-slate-600">{fmtChannel(s.ch)}</td>
                  <td className="px-3 py-2 text-right">{fmtMoney(s.amt, 2)}</td>
                  <td className="px-3 py-2 text-right">{fmtMoney(s.bal, 2)}</td>
                  <td className="px-3 py-2 text-right font-mono">{fmtScore(s.p_raw, 4)}</td>
                  <td className="px-3 py-2 text-right font-mono font-semibold">{fmtScore(s.p_cal, 4)}</td>
                  <td className="px-4 py-2 font-semibold">
                    {s.action === "FREEZE" ? (
                      <span className="inline-flex items-center gap-1 rounded-full border border-rose-300 bg-rose-100 px-2 py-0.5 text-[11px] font-bold text-rose-900">
                        <ShieldBan className="h-3 w-3" aria-hidden="true" />
                        FREEZE
                      </span>
                    ) : (
                      <span className="text-slate-600">{s.action}</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
