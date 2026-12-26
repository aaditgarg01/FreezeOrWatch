"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, CheckCircle2, Info, XCircle } from "lucide-react";
import { fetchResultsData } from "@/lib/data";
import type { ResultsData } from "@/lib/types";
import { fmtMoney, fmtPct, fmtSignedMoney } from "@/lib/format";
import { SimBanner } from "./SimBanner";

const COST_MULTIPLIERS = [0.5, 1.0, 2.0, 4.0] as const;

export function ResultsView() {
  const [data, setData] = useState<ResultsData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [costMult, setCostMult] = useState<number>(1.0);

  useEffect(() => {
    fetchResultsData()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const v1Rows = useMemo(() => {
    if (!data) return [];
    return data.v1.policy_results.filter((p) => p.cost_multiplier === costMult);
  }, [data, costMult]);

  if (error) {
    return (
      <div className="card p-6 text-rose-800">
        <p className="font-semibold">Failed to load benchmark results</p>
        <p className="mt-1 text-sm">{error}</p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="space-y-4">
        <SimBanner />
        <div className="card flex h-64 items-center justify-center text-sm text-slate-500">
          Loading committed benchmark results…
        </div>
      </div>
    );
  }

  const { v2, phase0_no_go: p0, v1 } = data;
  const lc40 = v2.models.lc_40;
  const lc5 = v2.models.lc_5;
  const v1Ctx = v2.models.v1_context;
  const paired = v2.paired_lc40_minus_lc5;
  const oraclePeakCtx = v2.oracle_timing_peak_context_per_seed_ci95;

  const v2ChartData = [
    {
      name: "lc_5",
      fullName: "lc_5 (5 seeds)",
      mean: lc5.net_at_freeze_per_seed_ci95.mean,
      errLow: lc5.net_at_freeze_per_seed_ci95.mean - lc5.net_at_freeze_per_seed_ci95.ci95_low,
      errHigh: lc5.net_at_freeze_per_seed_ci95.ci95_high - lc5.net_at_freeze_per_seed_ci95.mean,
      color: "#64748b",
    },
    {
      name: "lc_40",
      fullName: "lc_40 (40 seeds)",
      mean: lc40.net_at_freeze_per_seed_ci95.mean,
      errLow: lc40.net_at_freeze_per_seed_ci95.mean - lc40.net_at_freeze_per_seed_ci95.ci95_low,
      errHigh: lc40.net_at_freeze_per_seed_ci95.ci95_high - lc40.net_at_freeze_per_seed_ci95.mean,
      color: "#1d4ed8",
    },
    {
      name: "v1_ctx",
      fullName: "v1_context (ref)",
      mean: v1Ctx.net_at_freeze_per_seed_ci95.mean,
      errLow: v1Ctx.net_at_freeze_per_seed_ci95.mean - v1Ctx.net_at_freeze_per_seed_ci95.ci95_low,
      errHigh: v1Ctx.net_at_freeze_per_seed_ci95.ci95_high - v1Ctx.net_at_freeze_per_seed_ci95.mean,
      color: "#94a3b8",
    },
    {
      name: "Oracle*",
      fullName: "Peak oracle*",
      mean: oraclePeakCtx.mean,
      errLow: oraclePeakCtx.mean - oraclePeakCtx.ci95_low,
      errHigh: oraclePeakCtx.ci95_high - oraclePeakCtx.mean,
      color: "#cbd5e1",
    },
  ];

  const v2Ordered = [
    { key: "lc_40", label: "lc_40 (1000–1039)", m: lc40 },
    { key: "lc_5", label: "lc_5 (1000–1004)", m: lc5 },
    { key: "v1_context", label: "v1_context (ref only)", m: v1Ctx },
  ];

  const v1Detectors = [
    { key: "full", label: "Full (66 features)" },
    { key: "no_graph", label: "No graph (54 features)" },
    { key: "txn_only", label: "Txn-only (11 features)" },
  ];

  return (
    <div className="space-y-8">
      <div className="space-y-1.5">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
          Benchmark Results
        </h1>
        <p className="text-sm text-slate-600">
          Loaded directly from committed repo files (<code className="font-mono text-xs">{data.sources.v2_summary}</code>,{" "}
          <code className="font-mono text-xs">{data.sources.v1_summary}</code>,{" "}
          <code className="font-mono text-xs">{data.sources.v1_csv}</code>, and{" "}
          <code className="font-mono text-xs">{data.sources.phase0}</code>). Each &ldquo;seed&rdquo; is one independently generated simulated world.
        </p>
      </div>

      <SimBanner />

      {/* 1. v2 HEADLINE */}
      <section className="space-y-4" aria-labelledby="v2-heading">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 id="v2-heading" className="text-xl font-bold text-slate-900">
              1. v2 Headline — Scaling Training Data (40 vs. 5 seeds)
            </h2>
            <p className="text-xs text-slate-600">
              20 unseen test seeds ({v2.test_seeds[0]}–{v2.test_seeds[v2.test_seeds.length - 1]}), days [{v2.window_days[0]}, {v2.window_days[1]}),{" "}
              <code className="font-mono">C = {v2.cost_multiplier.toFixed(1)}×</code>, primary metric <code className="font-mono">net_at_freeze</code>, Gate 2 limit: false freezes ≤ {fmtPct(v2.test_ff_limit, 2)}.
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-300 bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-900">
            <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
            Gate 2: {v2.gate_2.verdict}
          </span>
        </div>

        {/* KPI Cards */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="card border-blue-200 bg-blue-50/40 p-4">
            <p className="text-xs font-medium text-blue-900">lc_40 net_at_freeze / seed</p>
            <p className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">
              {fmtMoney(lc40.net_at_freeze_per_seed_ci95.mean, 2)}
            </p>
            <p className="mt-0.5 text-xs text-slate-700 tabular-nums">
              vs {fmtMoney(lc5.net_at_freeze_per_seed_ci95.mean, 2)} for lc_5 ({fmtSignedMoney(paired.net_at_freeze_diff_ci95.mean, 2)})
            </p>
            <p className="mt-1 text-[11px] text-slate-600 tabular-nums">
              95% CI diff: [{fmtSignedMoney(paired.net_at_freeze_diff_ci95.ci95_low, 2)}, {fmtSignedMoney(paired.net_at_freeze_diff_ci95.ci95_high, 2)}]
            </p>
          </div>

          <div className="card p-4">
            <p className="text-xs font-medium text-slate-600">Active mules caught / missed</p>
            <p className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">
              {lc40.active_mules_caught} / {lc40.total_active_mules}
            </p>
            <p className="mt-0.5 text-xs font-semibold text-rose-800 tabular-nums">
              {lc40.active_mules_missed} missed ({fmtPct(lc40.active_mule_miss_rate, 1)})
            </p>
            <p className="mt-1 text-[11px] text-slate-500 tabular-nums">
              +{paired.active_mules_diff} more caught than lc_5 ({lc5.active_mules_caught}/{lc5.total_active_mules})
            </p>
          </div>

          <div className="card p-4">
            <p className="text-xs font-medium text-slate-600">False-freeze rate (target ≤ {fmtPct(v2.test_ff_limit, 2)})</p>
            <p className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">
              {fmtPct(lc40.false_freeze_rate_pooled, 2)}
            </p>
            <p className="mt-0.5 text-xs text-slate-700 tabular-nums">
              {lc40.false_freezes} / {lc40.total_legit.toLocaleString()} legit accounts
            </p>
            <p className="mt-1 inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-800">
              <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
              {lc40.ff_target_status} (≤ {fmtPct(v2.test_ff_limit, 2)})
            </p>
          </div>

          <div className="card p-4">
            <p className="text-xs font-medium text-slate-600">Freeze precision (lc_40)</p>
            <p className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">
              {lc40.freeze_precision != null ? fmtPct(lc40.freeze_precision, 2) : "—"}
            </p>
            <p className="mt-0.5 text-xs text-slate-700 tabular-nums">
              {lc40.active_mules_caught} true mules / {lc40.total_frozen_for_precision} freezes
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              {lc40.active_mules_caught} catches vs {lc40.false_freezes} false freezes
            </p>
          </div>
        </div>

        <p className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs text-slate-700">
          <strong>Definition — Freeze precision:</strong>{" "}
          {data.definitions.freeze_precision_v2} (On v1: {data.definitions.freeze_precision_v1}) The v2 gain came{" "}
          <strong>purely from more training data</strong> (5 → 40 seeds) with identical features, LightGBM hyperparameters, calibration seeds, and simulator.
        </p>

        {/* Chart + Table */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="card p-4 lg:col-span-5">
            <h3 className="text-sm font-semibold text-slate-900">
              net_at_freeze per seed (95% CI)
            </h3>
            <div className="mt-2 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={v2ChartData} margin={{ top: 12, right: 12, left: -2, bottom: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#334155" }} interval={0} height={28} />
                  <YAxis tickFormatter={(v: number) => `$${(v / 1000).toFixed(0)}k`} tick={{ fontSize: 11, fill: "#64748b" }} />
                  <Tooltip
                    contentStyle={{ fontSize: 12, borderRadius: 8, borderColor: "#cbd5e1" }}
                    labelFormatter={(_label, payload) => payload?.[0]?.payload?.fullName ?? _label}
                    formatter={(val) => [fmtMoney(Number(val), 2), "Mean / seed"]}
                  />
                  <Bar dataKey="mean" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                    {v2ChartData.map((d) => (
                      <Cell key={d.name} fill={d.color} />
                    ))}
                    <ErrorBar dataKey="errHigh" width={5} strokeWidth={1.5} stroke="#0f172a" direction="y" />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[11px] text-slate-500">
              *Peak oracle ({fmtMoney(oraclePeakCtx.mean, 2)}/seed) is an evaluation-only upper bound, not achievable gain.
            </p>
          </div>

          <div className="card lg:col-span-7">
            <p className="border-b border-slate-100 bg-slate-50 px-3 py-1 text-[11px] font-medium text-slate-500 sm:hidden">
              Swipe table sideways to see all columns →
            </p>
            <div className="table-wrapper" tabIndex={0} role="region" aria-label="v2 test benchmark table">
              <table className="w-full text-left text-xs">
                <caption className="visually-hidden">v2 Gate 2 test results across seeds 400–419</caption>
                <thead className="border-b border-slate-200 text-[11px] uppercase tracking-wide text-slate-600">
                  <tr>
                    <th scope="col" className="px-3 py-2.5 font-semibold">Model</th>
                    <th scope="col" className="px-2 py-2.5 text-right font-semibold">Thr</th>
                    <th scope="col" className="px-2 py-2.5 text-right font-semibold">net_at_freeze [95% CI]</th>
                    <th scope="col" className="px-2 py-2.5 text-right font-semibold">Mules caught</th>
                    <th scope="col" className="px-2 py-2.5 text-right font-semibold">FF rate (n)</th>
                    <th scope="col" className="px-2 py-2.5 text-right font-semibold">Precision</th>
                    <th scope="col" className="px-2 py-2.5 text-right font-semibold">PR-AUC dec (r/c)</th>
                    <th scope="col" className="px-3 py-2.5 font-semibold">Gate</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {v2Ordered.map(({ key, label, m }) => (
                    <tr key={key} className={key === "lc_40" ? "bg-blue-50/40" : ""}>
                      <th scope="row" className="whitespace-nowrap px-3 py-2.5 font-semibold text-slate-900">
                        {label}
                      </th>
                      <td className="px-2 py-2.5 text-right font-mono">{m.threshold.toFixed(2)}</td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right">
                        <span className="font-semibold text-slate-900">{fmtMoney(m.net_at_freeze_per_seed_ci95.mean, 2)}</span>
                        <br />
                        <span className="text-[10px] text-slate-500">
                          [{fmtMoney(m.net_at_freeze_per_seed_ci95.ci95_low, 0)}, {fmtMoney(m.net_at_freeze_per_seed_ci95.ci95_high, 0)}]
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right">
                        {m.active_mules_caught}/{m.total_active_mules}
                        <br />
                        <span className="text-[10px] text-rose-700">{fmtPct(m.active_mule_miss_rate, 1)} missed</span>
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right">
                        {fmtPct(m.false_freeze_rate_pooled, 2)}
                        <br />
                        <span className="text-[10px] text-slate-500">({m.false_freezes})</span>
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right font-semibold">
                        {m.freeze_precision != null ? fmtPct(m.freeze_precision, 2) : "—"}
                        <br />
                        <span className="text-[10px] font-normal text-slate-500">
                          ({m.active_mules_caught}/{m.total_frozen_for_precision})
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right font-mono text-[11px]">
                        {m.detector_metrics.pr_auc_decision_raw.toFixed(4)} / {m.detector_metrics.pr_auc_decision_cal.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5">
                        <span className={m.ff_target_status === "PASS" ? "font-semibold text-emerald-800" : "font-semibold text-rose-800"}>
                          {m.ff_target_status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="border-t border-slate-200 px-3 py-2.5 text-[11px] text-slate-600">
              Paired <code className="font-mono">lc_40 − lc_5</code>: Δ <code className="font-mono">net_total</code> = {fmtSignedMoney(paired.net_total_diff_ci95.mean, 2)}/seed [{fmtSignedMoney(paired.net_total_diff_ci95.ci95_low, 2)}, {fmtSignedMoney(paired.net_total_diff_ci95.ci95_high, 2)}]; Δ <code className="font-mono">in_window_recovery</code> = +{fmtPct(paired.in_window_recovery_diff_ci95.mean, 2)}.
            </div>
          </div>
        </div>
      </section>

      {/* 2. PHASE 0 TIMING NO-GO */}
      <section className="card space-y-3 border-slate-300 p-5" aria-labelledby="phase0-heading">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 id="phase0-heading" className="text-xl font-bold text-slate-900">
              2. Why v2 Pivoted — Phase 0 Timing NO-GO
            </h2>
            <p className="text-xs text-slate-600">
              Parsed directly from <code className="font-mono">{p0.source}</code> (tuning seeds {p0.tuning_seeds}, days [{p0.window_days[0]}, {p0.window_days[1]}), <code className="font-mono">C = {p0.cost_multiplier.toFixed(1)}×</code>, ff cap ≤ {fmtPct(p0.ff_cap, 2)}).
            </p>
          </div>
          <span className="inline-flex items-center gap-1 rounded-full border border-rose-300 bg-rose-50 px-3 py-1 text-xs font-bold text-rose-900">
            <XCircle className="h-4 w-4" aria-hidden="true" />
            {p0.verdict}
          </span>
        </div>

        <p className="text-sm text-slate-700">
          Before building a survival hazard model or optimal-stopping rule, we measured how much better freeze <em>timing</em> alone could do on the exact same mules caught by the v1 detector (<code className="font-mono">threshold = {p0.baseline_threshold.toFixed(2)}</code>). The paired 95% confidence interval crossed zero, so we did <strong>not</strong> build the timing or stopping models.
        </p>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 tabular-nums">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Baseline tuned_thr_v2</p>
            <p className="text-lg font-bold text-slate-900">{fmtMoney(p0.baseline_net_at_freeze_mean, 2)}/seed</p>
            <p className="text-xs text-slate-600">
              {p0.active_mules_caught}/{p0.total_active_mules} caught ({p0.active_mules_missed} missed) · ff {fmtPct(p0.baseline_ff_rate, 3)}
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Same-mules timing oracle</p>
            <p className="text-lg font-bold text-slate-900">{fmtMoney(p0.same_mules_oracle_net_at_freeze_mean, 2)}/seed</p>
            <p className="text-xs text-slate-600">exact same {p0.active_mules_caught} mules &amp; false freezes</p>
          </div>
          <div className="rounded-lg border border-rose-200 bg-rose-50/60 p-3">
            <p className="text-xs font-medium text-rose-900">Deciding diff (n={p0.n_seeds}, t={p0.t_crit})</p>
            <p className="text-lg font-bold text-rose-950">
              {fmtSignedMoney(p0.deciding_diff_mean, 2)} (+{p0.deciding_diff_pct_of_baseline.toFixed(1)}%)
            </p>
            <p className="text-xs text-rose-800">
              95% CI: [{fmtSignedMoney(p0.deciding_diff_ci95_low, 2)}, {fmtSignedMoney(p0.deciding_diff_ci95_high, 2)}]
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <p className="text-xs text-slate-500">Peak timing oracle (upper bound*)</p>
            <p className="text-lg font-bold text-slate-900">{fmtMoney(p0.oracle_timing_peak_net_at_freeze_mean, 2)}/seed</p>
            <p className="text-xs text-slate-600">
              {fmtPct(p0.oracle_timing_peak_in_window_recovery, 2)} in-window rec · +{fmtMoney(p0.detection_gap_upper_bound_mean, 0)} gap*
            </p>
          </div>
        </div>
        <p className="text-xs text-slate-500">
          *{p0.note} Meanwhile, the threshold policy missed {p0.active_mules_missed}/{p0.total_active_mules} active mules, suggesting detection was the bigger constraint.
        </p>
      </section>

      {/* 3. v1 BASELINE */}
      <section className="space-y-4" aria-labelledby="v1-heading">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 id="v1-heading" className="text-xl font-bold text-slate-900">
              3. v1 Baseline — Policies &amp; Detector Ablation
            </h2>
            <p className="text-xs text-slate-600">
              20 unseen test seeds ({v1.seeds[0]}–{v1.seeds[v1.seeds.length - 1]}), days [{v1.window_days[0]}, {v1.window_days[1]}), primary metric <code className="font-mono">net_total</code> (includes post-freeze inflows).
            </p>
          </div>
          <div className="flex items-center gap-1 rounded-lg border border-slate-200 bg-white p-1" role="group" aria-label="v1 cost multiplier">
            <span className="px-2 text-xs font-medium text-slate-500">Cost C:</span>
            {COST_MULTIPLIERS.map((c) => (
              <button
                key={c}
                type="button"
                onClick={() => setCostMult(c)}
                aria-pressed={costMult === c}
                className={
                  costMult === c
                    ? "rounded-md bg-slate-900 px-2.5 py-1 text-xs font-semibold text-white"
                    : "rounded-md px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                }
              >
                {c.toFixed(1)}×
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2 rounded-lg border border-blue-200 bg-blue-50/70 px-3.5 py-2 text-xs text-blue-950">
          <Info className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>
            <strong>Version caveat:</strong> v1 and v2 numbers are not directly comparable by raw dollar totals because they use different unseen test seeds (<code className="font-mono">300–319</code> vs <code className="font-mono">400–419</code>) and different primary metrics (<code className="font-mono">net_total</code> vs <code className="font-mono">net_at_freeze</code>). Any policy over {fmtPct(v1.false_freeze_target, 1)} false freezes is marked FAIL regardless of net value.
          </span>
        </div>

        <div className="card">
          <p className="border-b border-slate-100 bg-slate-50 px-3 py-1 text-[11px] font-medium text-slate-500 sm:hidden">
            Swipe table sideways to see all columns →
          </p>
          <div className="table-wrapper" tabIndex={0} role="region" aria-label={`v1 policy results at C=${costMult.toFixed(1)}x`}>
            <table className="w-full text-left text-xs">
              <caption className="visually-hidden">v1 policy results across seeds 300–319 at C={costMult.toFixed(1)}x</caption>
              <thead className="border-b border-slate-200 text-[11px] uppercase tracking-wide text-slate-600">
                <tr>
                  <th scope="col" className="px-3 py-2.5 font-semibold">Policy</th>
                  <th scope="col" className="px-2 py-2.5 text-right font-semibold">Thr</th>
                  <th scope="col" className="px-2 py-2.5 text-right font-semibold">net_total [95% CI]</th>
                  <th scope="col" className="px-2 py-2.5 text-right font-semibold">net_at_freeze</th>
                  <th scope="col" className="px-2 py-2.5 text-right font-semibold">Recovery*</th>
                  <th scope="col" className="px-2 py-2.5 text-right font-semibold">Oracle share†</th>
                  <th scope="col" className="px-2 py-2.5 text-right font-semibold">FF rate (n)</th>
                  <th scope="col" className="px-2 py-2.5 text-right font-semibold">Precision</th>
                  <th scope="col" className="px-3 py-2.5 font-semibold">Target</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {v1Rows.map((row) => {
                  const isOracle = row.policy === "oracle_upper_bound";
                  return (
                    <tr key={`${row.cost_multiplier}-${row.policy}`} className={row.policy === "tuned_ff<=0.5%" ? "bg-blue-50/40" : isOracle ? "bg-slate-50/80 text-slate-600" : ""}>
                      <th scope="row" className="whitespace-nowrap px-3 py-2.5 font-mono text-xs font-semibold text-slate-900">
                        {row.policy}
                      </th>
                      <td className="px-2 py-2.5 text-right font-mono">
                        {row.never_freeze ? "never" : row.threshold != null ? row.threshold.toFixed(2) : "—"}
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right">
                        <span className="font-semibold text-slate-900">{fmtMoney(row.net_total_per_seed_ci95.mean, 2)}</span>
                        <br />
                        <span className="text-[10px] text-slate-500">
                          [{fmtMoney(row.net_total_per_seed_ci95.ci95_low, 0)}, {fmtMoney(row.net_total_per_seed_ci95.ci95_high, 0)}]
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right">
                        {fmtMoney(row.net_at_freeze_per_seed_ci95.mean, 2)}
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right">
                        {fmtPct(row.recovery_rate_per_seed_ci95.mean, 2)}
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right">
                        {row.share_of_oracle_post_hoc ? fmtPct(row.share_of_oracle_post_hoc.pooled, 2) : "—"}
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right">
                        {fmtPct(row.false_freeze_rate, 3)}
                        <br />
                        <span className="text-[10px] text-slate-500">({row.false_freezes})</span>
                      </td>
                      <td className="whitespace-nowrap px-2 py-2.5 text-right font-semibold">
                        {row.freeze_precision != null ? fmtPct(row.freeze_precision, 2) : "—"}
                        <br />
                        <span className="text-[10px] font-normal text-slate-500">
                          ({row.mules_frozen}/{row.accounts_frozen})
                        </span>
                      </td>
                      <td className="px-3 py-2.5">
                        {row.ff_target_status === "PASS" ? (
                          <span className="inline-flex items-center gap-1 font-semibold text-emerald-800">
                            <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" /> PASS
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 font-semibold text-rose-800">
                            <XCircle className="h-3.5 w-3.5" aria-hidden="true" /> FAIL
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="border-t border-slate-200 px-3 py-2 text-[11px] text-slate-500">
            *{data.definitions.recovery_rate_v1} †{data.definitions.share_of_oracle_v1}
          </div>
        </div>

        {/* Detector Ablation & Latency */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="card lg:col-span-8">
            <div className="border-b border-slate-200 px-4 py-2.5">
              <h3 className="text-sm font-semibold text-slate-900">
                v1 Detector Ablation (raw / calibrated PR-AUC on 300–319)
              </h3>
            </div>
            <p className="border-b border-slate-100 bg-slate-50 px-4 py-1 text-[11px] font-medium text-slate-500 sm:hidden">
              Swipe table sideways to see all columns →
            </p>
            <div className="table-wrapper" tabIndex={0} role="region" aria-label="v1 detector ablation table">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-[11px] uppercase tracking-wide text-slate-600">
                  <tr>
                    <th scope="col" className="whitespace-nowrap px-4 py-2 font-semibold">Variant</th>
                    <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-semibold">PR-AUC dec (r/c)</th>
                    <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-semibold">PR-AUC acct (r/c)</th>
                    <th scope="col" className="whitespace-nowrap px-4 py-2 text-right font-semibold">Brier (raw → cal)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {v1Detectors.map(({ key, label }) => {
                    const dm = v1.detector_metrics[key];
                    if (!dm) return null;
                    return (
                      <tr key={key}>
                        <th scope="row" className="whitespace-nowrap px-4 py-2 font-semibold text-slate-900">{label}</th>
                        <td className="whitespace-nowrap px-3 py-2 text-right font-mono">
                          {dm.pr_auc_decision_raw.toFixed(4)} / {dm.pr_auc_decision_cal.toFixed(4)}
                        </td>
                        <td className="whitespace-nowrap px-3 py-2 text-right font-mono">
                          {dm.pr_auc_account_raw_max.toFixed(4)} / {dm.pr_auc_account_cal_max.toFixed(4)}
                        </td>
                        <td className="whitespace-nowrap px-4 py-2 text-right font-mono">
                          {dm.brier_raw.toFixed(5)} → {dm.brier_cal.toFixed(5)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card p-4 lg:col-span-4">
            <h3 className="text-sm font-semibold text-slate-900">Decision Latency (v1 replay)</h3>
            <dl className="mt-3 grid grid-cols-2 gap-3 text-xs tabular-nums">
              <div>
                <dt className="text-slate-500">p50</dt>
                <dd className="font-mono text-base font-bold text-slate-900">{v1.decision_latency_ms.p50_ms.toFixed(3)} ms</dd>
              </div>
              <div>
                <dt className="text-slate-500">p95</dt>
                <dd className="font-mono text-base font-bold text-slate-900">{v1.decision_latency_ms.p95_ms.toFixed(3)} ms</dd>
              </div>
              <div>
                <dt className="text-slate-500">p99</dt>
                <dd className="font-mono text-base font-bold text-slate-900">{v1.decision_latency_ms.p99_ms.toFixed(3)} ms</dd>
              </div>
              <div>
                <dt className="text-slate-500">Scored decisions</dt>
                <dd className="font-mono text-base font-bold text-slate-900">{v1.decision_latency_ms.count.toLocaleString()}</dd>
              </div>
            </dl>
          </div>
        </div>
      </section>

      {/* 4. LIMITATIONS */}
      <section className="card p-5" aria-labelledby="limits-heading">
        <div className="flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 text-amber-700" aria-hidden="true" />
          <h2 id="limits-heading" className="text-lg font-bold text-slate-900">
            4. Limitations
          </h2>
        </div>
        <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-700">
          {data.limitations.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}
