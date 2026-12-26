"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertTriangle,
  Eye,
  EyeOff,
  Pause,
  Play,
  RotateCcw,
  ShieldBan,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
} from "lucide-react";
import { fetchDemoData } from "@/lib/data";
import type { AccountDetail, DemoData, NotableEvent } from "@/lib/types";
import {
  DAY_SEC,
  fmtChannel,
  fmtMoney,
  fmtScore,
  fmtSimTime,
  HOUR_SEC,
} from "@/lib/format";
import { SimBanner } from "./SimBanner";
import { OutcomeBadge } from "./OutcomeBadge";

const SPEEDS = [1, 4, 12, 48] as const;

export function ReplayView() {
  const [data, setData] = useState<DemoData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [currentSec, setCurrentSec] = useState<number>(30 * DAY_SEC);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speedHoursPerSec, setSpeedHoursPerSec] = useState<number>(12);
  const [revealTruth, setRevealTruth] = useState(false);
  const [feedFilter, setFeedFilter] = useState<"all" | "freeze" | "blocked" | "alert">("all");
  const sliderRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    fetchDemoData()
      .then((d) => {
        setData(d);
        setCurrentSec(d.meta.window_days[1] * DAY_SEC);
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const winStart = data ? data.meta.window_days[0] * DAY_SEC : 22 * DAY_SEC;
  const winEnd = data ? data.meta.window_days[1] * DAY_SEC : 30 * DAY_SEC;

  // Sync CSS custom properties for range slider fill
  useEffect(() => {
    const el = sliderRef.current;
    if (!el) return;
    el.style.setProperty("--attr-min", String(winStart));
    el.style.setProperty("--attr-max", String(winEnd));
    el.style.setProperty("--control-value", String(currentSec));
    const pct = winEnd > winStart ? ((currentSec - winStart) / (winEnd - winStart)) * 100 : 100;
    el.style.setProperty("--slider-progress", `${Math.max(0, Math.min(100, pct))}%`);
  }, [currentSec, winStart, winEnd]);

  // Playback loop
  useEffect(() => {
    if (!isPlaying || !data) return;
    let last = performance.now();
    let raf = 0;

    const tick = (now: number) => {
      const dtSec = Math.min(0.1, (now - last) / 1000);
      last = now;
      setCurrentSec((prev) => {
        const next = prev + dtSec * speedHoursPerSec * HOUR_SEC;
        if (next >= winEnd) {
          setIsPlaying(false);
          return winEnd;
        }
        return next;
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, speedHoursPerSec, winEnd, data]);

  const stats = useMemo(() => {
    if (!data) return null;
    const freezesSoFar = data.freezes.filter((f) => f.t_sec <= currentSec);
    const blockedSoFar = data.blocked_outflows.filter((b) => b.t_sec <= currentSec);
    const blockedAmount = blockedSoFar.reduce((acc, b) => acc + b.amount, 0);
    const txnsSoFar = data.timeline_buckets.reduce(
      (acc, b) => (b.t_sec + HOUR_SEC <= currentSec ? acc + b.txn_count : acc + (b.t_sec <= currentSec ? Math.round(b.txn_count * ((currentSec - b.t_sec) / HOUR_SEC)) : 0)),
      0
    );

    const visibleAccounts: { acct: AccountDetail; peakSoFar: number; frozenSoFar: boolean }[] = [];
    let caughtSoFar = 0;
    let falseFreezesSoFar = 0;

    for (const acct of Object.values(data.accounts)) {
      if (!revealTruth && !acct.visible_without_reveal) continue;
      let peak = 0;
      for (const s of acct.scores) {
        if (s.t_sec <= currentSec && s.p_cal > peak) peak = s.p_cal;
      }
      const frozenSoFar = acct.frozen && acct.frozen_at_sec !== null && acct.frozen_at_sec <= currentSec;

      if (revealTruth) {
        const gt = data.ground_truth.accounts[acct.id];
        if (frozenSoFar && gt?.outcome === "catch") caughtSoFar += 1;
        if (frozenSoFar && gt?.outcome === "false_freeze") falseFreezesSoFar += 1;
      }

      if (revealTruth || peak >= data.meta.alert_queue_min_p || frozenSoFar) {
        visibleAccounts.push({ acct, peakSoFar: peak, frozenSoFar });
      }
    }

    visibleAccounts.sort((a, b) => {
      if (a.frozenSoFar !== b.frozenSoFar) return a.frozenSoFar ? -1 : 1;
      if (b.peakSoFar !== a.peakSoFar) return b.peakSoFar - a.peakSoFar;
      return a.acct.id.localeCompare(b.acct.id);
    });

    const eventsSoFar = data.notable_events
      .filter((e) => e.t_sec <= currentSec && (feedFilter === "all" || e.kind === feedFilter))
      .slice()
      .reverse();

    const activeAlertedCount = visibleAccounts.filter((v) => v.peakSoFar >= data.meta.alert_queue_min_p || v.frozenSoFar).length;

    return {
      freezesSoFar,
      blockedSoFar,
      blockedAmount,
      txnsSoFar,
      visibleAccounts,
      eventsSoFar,
      activeAlertedCount,
      caughtSoFar,
      falseFreezesSoFar,
    };
  }, [data, currentSec, revealTruth, feedFilter]);

  const chartData = useMemo(() => {
    if (!data) return [];
    return data.timeline_buckets.map((b) => ({
      hourIdx: b.hour_idx,
      t_sec: b.t_sec,
      label: `D${Math.floor(b.t_sec / DAY_SEC)} ${String(Math.floor((b.t_sec % DAY_SEC) / HOUR_SEC)).padStart(2, "0")}h`,
      txns: b.txn_count,
      freezes: b.freeze_count,
      blocked: b.blocked_count,
      alerts: b.alert_count,
    }));
  }, [data]);

  const currentHourBucket = useMemo(() => {
    const idx = Math.floor((currentSec - winStart) / HOUR_SEC);
    return Math.max(0, Math.min(191, idx));
  }, [currentSec, winStart]);

  if (error) {
    return (
      <div className="card p-6 text-rose-800">
        <p className="font-semibold">Failed to load replay data</p>
        <p className="mt-1 text-sm">{error}</p>
      </div>
    );
  }

  if (!data || !stats) {
    return (
      <div className="space-y-4">
        <SimBanner illustration />
        <div className="card flex h-64 items-center justify-center text-sm text-slate-500">
          Loading simulated world (seed 900)…
        </div>
      </div>
    );
  }

  const atEnd = currentSec >= winEnd - 1;
  const handlePlayPause = () => {
    if (isPlaying) {
      setIsPlaying(false);
    } else {
      if (atEnd) setCurrentSec(winStart);
      setIsPlaying(true);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-3xl space-y-1.5">
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
            Simulated Account-Freeze Replay
          </h1>
          <p className="text-sm text-slate-600 sm:text-base">
            Watch the frozen <code className="rounded bg-slate-200/70 px-1.5 py-0.5 font-mono text-xs text-slate-900">lc_40</code> LightGBM detector score transactions in stream order and trigger debit freezes at threshold{" "}
            <strong className="font-semibold text-slate-900">{data.meta.threshold.toFixed(2)}</strong> (<code className="rounded bg-slate-200/70 px-1 py-0.5 font-mono text-xs">C = {data.meta.cost_multiplier.toFixed(1)}×</code>). Freezes apply live and block later outflows.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setRevealTruth((v) => !v)}
            aria-pressed={revealTruth}
            className={
              revealTruth
                ? "inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-rose-300 bg-rose-50 px-3 py-2 text-xs font-semibold text-rose-900 shadow-sm hover:bg-rose-100 sm:gap-2 sm:px-3.5 sm:text-sm"
                : "inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 shadow-sm hover:bg-slate-50 sm:gap-2 sm:px-3.5 sm:text-sm"
            }
          >
            {revealTruth ? <Eye className="h-4 w-4 shrink-0" aria-hidden="true" /> : <EyeOff className="h-4 w-4 shrink-0" aria-hidden="true" />}
            {revealTruth ? "Hide ground truth" : "Reveal ground truth"}
          </button>
          <Link
            href="/results"
            className="inline-flex items-center whitespace-nowrap rounded-lg border border-blue-200 bg-blue-50 px-3 py-2 text-xs font-semibold text-blue-800 hover:bg-blue-100 sm:px-3.5 sm:text-sm"
          >
            20-seed Results →
          </Link>
        </div>
      </div>

      <SimBanner illustration>
        Illustrative single simulated world (seed <strong>{data.meta.seed}</strong>, days {data.meta.window_days[0]}–{data.meta.window_days[1]}). Its counts are not benchmark results — see{" "}
        <Link href="/results" className="font-semibold underline underline-offset-2">
          Results
        </Link>{" "}
        for the 20 unseen test seeds.
      </SimBanner>

      {/* Playback controls + timeline scrubber */}
      <section className="card p-4" aria-label="Replay controls">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handlePlayPause}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-slate-900 px-3 py-2 text-sm font-semibold text-white hover:bg-slate-800 sm:px-3.5"
            >
              {isPlaying ? (
                <>
                  <Pause className="h-4 w-4 shrink-0" aria-hidden="true" /> Pause
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 shrink-0" aria-hidden="true" />
                  {atEnd ? (
                    <>
                      <span className="sm:hidden">Replay</span>
                      <span className="hidden sm:inline">Replay from Day 22</span>
                    </>
                  ) : (
                    "Play"
                  )}
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setCurrentSec(winStart);
              }}
              aria-label="Reset to start of day 22"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" /> Start
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setCurrentSec((s) => Math.max(winStart, s - HOUR_SEC));
              }}
              aria-label="Step back 1 hour"
              className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-2 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <SkipBack className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setCurrentSec((s) => Math.min(winEnd, s + HOUR_SEC));
              }}
              aria-label="Step forward 1 hour"
              className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-2 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <SkipForward className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1 text-xs text-slate-600" role="group" aria-label="Playback speed">
              <SlidersHorizontal className="mr-1 h-3.5 w-3.5" aria-hidden="true" />
              {SPEEDS.map((sp) => (
                <button
                  key={sp}
                  type="button"
                  onClick={() => setSpeedHoursPerSec(sp)}
                  aria-pressed={speedHoursPerSec === sp}
                  className={
                    speedHoursPerSec === sp
                      ? "rounded-md bg-blue-700 px-2 py-1 text-xs font-semibold text-white"
                      : "rounded-md border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  }
                >
                  {sp}h/s
                </button>
              ))}
            </div>
            <div className="rounded-md bg-slate-100 px-2.5 py-1 font-mono text-xs font-semibold text-slate-900 tabular-nums" aria-live="polite">
              {fmtSimTime(currentSec)}
            </div>
          </div>
        </div>

        <div className="mt-3">
          <label htmlFor="replay-scrubber" className="visually-hidden">
            Replay timestamp between day 22 and day 30
          </label>
          <input
            ref={sliderRef}
            id="replay-scrubber"
            type="range"
            className="timeline-slider"
            min={winStart}
            max={winEnd}
            step={600}
            value={currentSec}
            aria-valuetext={fmtSimTime(currentSec)}
            onChange={(e) => {
              setIsPlaying(false);
              setCurrentSec(Number(e.target.value));
            }}
          />
          <div className="flex justify-between font-mono text-[11px] text-slate-500">
            <span>Day 22</span>
            <span>Day 24</span>
            <span>Day 26</span>
            <span>Day 28</span>
            <span>Day 30</span>
          </div>
        </div>

        {/* Compact hourly activity chart */}
        <div className="mt-3 h-36 w-full" aria-label="Hourly transaction and freeze activity chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 6, right: 6, left: -18, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
              <XAxis
                dataKey="hourIdx"
                tickFormatter={(v: number) => (v % 24 === 0 ? `D${22 + v / 24}` : "")}
                tick={{ fontSize: 11, fill: "#64748b" }}
                interval={23}
                axisLine={{ stroke: "#cbd5e1" }}
                tickLine={false}
              />
              <YAxis tick={{ fontSize: 11, fill: "#64748b" }} axisLine={false} tickLine={false} />
              <Tooltip
                contentStyle={{ fontSize: 12, borderRadius: 8, borderColor: "#cbd5e1" }}
                labelFormatter={(idx) => chartData[Number(idx)]?.label ?? ""}
                formatter={(val, name) => {
                  const labels: Record<string, string> = {
                    txns: "Txns (applied+blocked)",
                    freezes: "Freezes",
                    blocked: "Blocked outflows",
                  };
                  return [val, labels[String(name)] ?? String(name)];
                }}
              />
              <Bar dataKey="txns" fill="#cbd5e1" radius={[2, 2, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="blocked" fill="#fb7185" radius={[2, 2, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="freezes" fill="#be123c" radius={[2, 2, 0, 0]} isAnimationActive={false} />
              <ReferenceLine x={currentHourBucket} stroke="#1d4ed8" strokeWidth={2} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Live operational KPI cards (no ground truth leaked) */}
      <section className="grid grid-cols-2 gap-3 lg:grid-cols-4" aria-label="Operational replay counters">
        <div className="card p-4">
          <p className="text-xs font-medium text-slate-500">Transactions replayed</p>
          <p className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">
            {stats.txnsSoFar.toLocaleString()}
          </p>
          <p className="mt-0.5 text-xs text-slate-500">
            of {data.meta.total_txns_in_window.toLocaleString()} applied + blocked
          </p>
        </div>
        <div className="card p-3.5 sm:p-4">
          <p className="text-xs font-medium text-slate-500">
            Alerted accounts{" "}
            <span className="whitespace-nowrap">(p ≥ {data.meta.alert_queue_min_p.toFixed(2)})</span>
          </p>
          <p className="mt-1 text-2xl font-bold text-amber-800 tabular-nums">
            {stats.activeAlertedCount}
          </p>
          <p className="mt-0.5 text-xs text-slate-500">
            {revealTruth
              ? "alerted/frozen by current time (queue adds hidden truth)"
              : "visible queue only (ground truth hidden)"}
          </p>
        </div>
        <div className="card p-4">
          <p className="text-xs font-medium text-slate-500">Accounts frozen</p>
          <p className="mt-1 text-2xl font-bold text-rose-800 tabular-nums">
            {stats.freezesSoFar.length}
          </p>
          <p className="mt-0.5 text-xs text-slate-500">
            threshold p ≥ {data.meta.threshold.toFixed(2)}
          </p>
        </div>
        <div className="card p-4">
          <p className="text-xs font-medium text-slate-500">Blocked outflows (post-freeze)</p>
          <p className="mt-1 text-2xl font-bold text-slate-900 tabular-nums">
            {stats.blockedSoFar.length}
          </p>
          <p className="mt-0.5 text-xs text-slate-500 tabular-nums">
            {fmtMoney(stats.blockedAmount, 0)} in outflow attempts blocked
          </p>
        </div>
      </section>

      {/* Ground truth strip (only shown when Reveal is ON) */}
      {revealTruth && (
        <section
          aria-label="Revealed simulator ground truth"
          className="space-y-3 rounded-xl border-2 border-rose-200 bg-rose-50/50 p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-bold text-rose-950">
              Ground Truth Revealed (simulator labels — hidden in production)
            </h2>
            <span className="text-xs font-medium text-rose-800">
              Illustration only (seed {data.meta.seed}, days {data.meta.window_days[0]}–{data.meta.window_days[1]})
            </span>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Group 1: Live as of current scrubber time */}
            <div className="space-y-2 lg:col-span-5">
              <h3 className="flex flex-wrap items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-rose-900">
                <span className="inline-block h-2 w-2 rounded-full bg-rose-600" aria-hidden="true" />
                Live as of {fmtSimTime(currentSec)}
              </h3>
              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-lg border border-emerald-200 bg-white p-3">
                  <p className="text-xs font-medium text-emerald-800">Caught mules</p>
                  <p className="mt-0.5 text-xl font-bold text-emerald-900 tabular-nums">
                    {stats.caughtSoFar}{" "}
                    <span className="text-xs font-normal text-slate-500">
                      / {data.ground_truth.summary.active_mules}
                    </span>
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-500">frozen so far</p>
                </div>
                <div className="rounded-lg border border-rose-200 bg-white p-3">
                  <p className="text-xs font-medium text-rose-800">False freezes</p>
                  <p className="mt-0.5 text-xl font-bold text-rose-900 tabular-nums">
                    {stats.falseFreezesSoFar}{" "}
                    <span className="text-xs font-normal text-slate-500">
                      / {stats.freezesSoFar.length} frozen
                    </span>
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-500">legit frozen so far</p>
                </div>
              </div>
            </div>

            {/* Group 2: Static full-window totals */}
            <div className="space-y-2 border-t border-rose-200/80 pt-3 lg:col-span-7 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-4">
              <h3 className="text-[11px] font-semibold uppercase tracking-wide text-slate-700">
                Full-window totals (Days {data.meta.window_days[0]}–{data.meta.window_days[1]}, fixed)
              </h3>
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                <div className="rounded-lg border border-slate-200 bg-white p-3">
                  <p className="text-xs font-medium text-slate-700">Final caught</p>
                  <p className="mt-0.5 text-xl font-bold text-emerald-900 tabular-nums">
                    {data.ground_truth.summary.caught}{" "}
                    <span className="text-xs font-normal text-slate-500">
                      / {data.ground_truth.summary.active_mules}
                    </span>
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-500">active mules</p>
                </div>
                <div className="rounded-lg border border-rose-200 bg-white p-3">
                  <p className="text-xs font-medium text-rose-800">Missed mules</p>
                  <p className="mt-0.5 text-xl font-bold text-rose-900 tabular-nums">
                    {data.ground_truth.summary.missed}{" "}
                    <span className="text-xs font-normal text-slate-500">
                      / {data.ground_truth.summary.active_mules}
                    </span>
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-500">never frozen</p>
                </div>
                <div className="col-span-2 rounded-lg border border-amber-200 bg-white p-3 sm:col-span-1">
                  <p className="text-xs font-medium text-amber-800">Rent-split targets</p>
                  <p className="mt-0.5 text-xl font-bold text-amber-900 tabular-nums">
                    {data.ground_truth.summary.rent_split_targets}
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-500">legit look-alikes</p>
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Main two-column workspace: Alert Queue + Freeze/Event Feed */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Alert Queue */}
        <section className="card flex flex-col lg:col-span-7" aria-labelledby="alert-queue-heading">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3">
            <div>
              <h2 id="alert-queue-heading" className="text-base font-semibold text-slate-900">
                Alert &amp; Freeze Queue ({stats.visibleAccounts.length})
              </h2>
              <p className="text-xs text-slate-500">
                {revealTruth
                  ? `${stats.activeAlertedCount} alerted/frozen by current time + ${Math.max(0, stats.visibleAccounts.length - stats.activeAlertedCount)} hidden ground-truth rows.`
                  : "Showing only accounts that alerted (p ≥ 0.10) or froze up to the current time."}
              </p>
            </div>
          </div>
          <p className="border-b border-slate-100 bg-slate-50 px-4 py-1 text-[11px] font-medium text-slate-500 sm:hidden">
            Swipe table sideways to see Status{revealTruth ? " & Ground truth" : ""} →
          </p>

          <div
            className="table-wrapper max-h-[520px]"
            tabIndex={0}
            role="region"
            aria-labelledby="alert-queue-heading"
          >
            <table className="w-full text-left text-xs sm:text-sm">
              <caption className="visually-hidden">
                Accounts alerted or frozen in seed 900 up to {fmtSimTime(currentSec)}
              </caption>
              <thead className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-600">
                <tr>
                  <th scope="col" className="whitespace-nowrap px-4 py-2.5 font-semibold">Account</th>
                  <th scope="col" className="whitespace-nowrap px-3 py-2.5 font-semibold">Type</th>
                  <th scope="col" className="whitespace-nowrap px-3 py-2.5 text-right font-semibold">Peak p</th>
                  <th scope="col" className="whitespace-nowrap px-3 py-2.5 font-semibold">Status</th>
                  {revealTruth && (
                    <th scope="col" className="whitespace-nowrap px-3 py-2.5 font-semibold">Ground truth</th>
                  )}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {stats.visibleAccounts.length === 0 ? (
                  <tr>
                    <td colSpan={revealTruth ? 5 : 4} className="px-4 py-8 text-center text-sm text-slate-500">
                      No alerts yet at {fmtSimTime(currentSec)}. Press Play or scrub forward.
                    </td>
                  </tr>
                ) : (
                  stats.visibleAccounts.map(({ acct, peakSoFar, frozenSoFar }) => {
                    const gt = data.ground_truth.accounts[acct.id];
                    return (
                      <tr key={acct.id} className="hover:bg-slate-50">
                        <th scope="row" className="whitespace-nowrap px-4 py-2.5 font-mono text-xs font-semibold">
                          <Link
                            href={`/account?id=${encodeURIComponent(acct.id)}`}
                            className="text-blue-700 underline decoration-blue-300 underline-offset-2 hover:text-blue-900"
                          >
                            {acct.id}
                          </Link>
                        </th>
                        <td className="whitespace-nowrap px-3 py-2.5 text-xs text-slate-600">
                          {acct.account_type.replaceAll("_", " ")}
                        </td>
                        <td className="whitespace-nowrap px-3 py-2.5 text-right font-mono text-xs font-semibold tabular-nums text-slate-900">
                          {fmtScore(peakSoFar)}
                        </td>
                        <td className="whitespace-nowrap px-3 py-2.5 text-xs">
                          {frozenSoFar ? (
                            <span className="inline-flex items-center gap-1 rounded-full border border-rose-300 bg-rose-50 px-2 py-0.5 font-semibold text-rose-900">
                              <ShieldBan className="h-3 w-3" aria-hidden="true" />
                              Frozen
                            </span>
                          ) : peakSoFar >= data.meta.notable_event_min_p ? (
                            <span className="inline-flex items-center gap-1 rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 font-medium text-amber-900">
                              <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                              Alert
                            </span>
                          ) : (
                            <span className="inline-flex items-center rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-slate-600">
                              Watch
                            </span>
                          )}
                        </td>
                        {revealTruth && gt && (
                          <td className="whitespace-nowrap px-3 py-2.5">
                            <OutcomeBadge gt={gt} />
                          </td>
                        )}
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </section>

        {/* Event Feed */}
        <section className="card flex flex-col lg:col-span-5" aria-labelledby="event-feed-heading">
          <div className="border-b border-slate-200 px-4 py-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 id="event-feed-heading" className="text-base font-semibold text-slate-900">
                Freeze & Alert Feed
              </h2>
              <div className="flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 p-0.5" role="group" aria-label="Filter event feed">
                {(
                  [
                    ["all", "All"],
                    ["freeze", "Freezes"],
                    ["blocked", "Blocked"],
                    ["alert", "Alerts"],
                  ] as const
                ).map(([k, label]) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => setFeedFilter(k)}
                    aria-pressed={feedFilter === k}
                    className={
                      feedFilter === k
                        ? "rounded bg-white px-2 py-0.5 text-xs font-semibold text-slate-900 shadow-sm"
                        : "rounded px-2 py-0.5 text-xs font-medium text-slate-600 hover:text-slate-900"
                    }
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Freezes, blocked outflows, and alerts ≥ {data.meta.notable_event_min_p.toFixed(2)} (newest first).
            </p>
          </div>

          <ul className="max-h-[520px] divide-y divide-slate-100 overflow-y-auto px-4 py-1">
            {stats.eventsSoFar.length === 0 ? (
              <li className="py-8 text-center text-sm text-slate-500">
                No matching events yet at {fmtSimTime(currentSec)}.
              </li>
            ) : (
              stats.eventsSoFar.slice(0, 80).map((e) => (
                <EventRow
                  key={`${e.kind}-${e.txn_id}-${e.account_id}`}
                  event={e}
                  revealTruth={revealTruth}
                  data={data}
                />
              ))
            )}
          </ul>
        </section>
      </div>

      <p className="text-xs text-slate-500">
        Export provenance: generated from the real <code className="font-mono">replay_events</code> feedback loop on seed{" "}
        {data.meta.seed} (<code className="font-mono">config_hash: {data.meta.config_hash}</code>,{" "}
        <code className="font-mono">{data.meta.model_version}</code>). The {data.meta.total_txns_in_window.toLocaleString()} displayed window transactions consist of 6,510 applied and 44 blocked-by-freeze events (892 insufficient-funds rejections omitted from the transaction array).
      </p>
    </div>
  );
}

function EventRow({
  event: e,
  revealTruth,
  data,
}: {
  event: NotableEvent;
  revealTruth: boolean;
  data: DemoData;
}) {
  const gt = revealTruth ? data.ground_truth.accounts[e.account_id] : undefined;
  return (
    <li className="flex flex-col gap-1 py-2.5 text-xs">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          {e.kind === "freeze" && (
            <span className="inline-flex items-center gap-1 rounded bg-rose-100 px-1.5 py-0.5 font-semibold text-rose-900">
              <ShieldBan className="h-3 w-3" aria-hidden="true" />
              FREEZE
            </span>
          )}
          {e.kind === "blocked" && (
            <span className="inline-flex items-center gap-1 rounded bg-slate-900 px-1.5 py-0.5 font-semibold text-white">
              BLOCKED
            </span>
          )}
          {e.kind === "alert" && (
            <span className="inline-flex items-center gap-1 rounded bg-amber-100 px-1.5 py-0.5 font-semibold text-amber-900">
              <AlertTriangle className="h-3 w-3" aria-hidden="true" />
              ALERT
            </span>
          )}
          <Link
            href={`/account?id=${encodeURIComponent(e.account_id)}`}
            className="font-mono font-semibold text-blue-700 underline decoration-blue-300 underline-offset-2 hover:text-blue-900"
          >
            {e.account_id}
          </Link>
        </div>
        <span className="font-mono text-[11px] text-slate-500 tabular-nums">
          {fmtSimTime(e.t_sec)}
        </span>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-slate-600">
        {e.kind === "blocked" ? (
          <span>
            Outbound <strong className="tabular-nums text-slate-900">{fmtMoney(e.amount, 2)}</strong> to{" "}
            <code className="font-mono text-[11px]">{e.counterparty_id}</code> ({fmtChannel(e.channel)}) stopped
          </span>
        ) : (
          <span>
            {fmtChannel(e.channel)} · {fmtMoney(e.amount, 2)} ·{" "}
            <strong className="tabular-nums text-slate-900">p={fmtScore(e.p_cal)}</strong>
            {e.balance != null ? ` · bal ${fmtMoney(e.balance)}` : ""}
          </span>
        )}
        {gt && e.kind === "freeze" && <OutcomeBadge gt={gt} />}
      </div>
    </li>
  );
}
