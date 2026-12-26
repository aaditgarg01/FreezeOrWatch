"""Export static JSON for the Freeze or Watch web demo (seed 900 + committed results).

Strictly read-only with respect to `results/`, `configs/`, thresholds, and models:
- Uses the frozen `lc_40` model and threshold from `configs/policy_bundle_v2.json`
  at `C = 1.0x` (verifies `config_hash` and SHA-256 strictly).
- Runs a REAL `replay_events` simulation on `seed = 900` (`window = [22, 30)`) so
  freezes block later outbound transfers and alter downstream features.
- Isolates all ground truth into top-level `ground_truth` and marks accounts as
  `visible_without_reveal` ONLY if they alerted (`peak_p_cal >= 0.10`) or froze.
- Reads all benchmark numbers from committed `results/` files (and Phase 0 NO-GO
  from `docs/DECISIONS.md` #13, failing loudly if any field is missing).
- Enforces total exported JSON size < 5 MB.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from features import PointInTimeFeatureBuilder
from features.schema import CANONICAL_CHANNELS
from models.detector import load_detector
from policy.policies import TunedThresholdPolicy
from simulator.config import compute_config_hash, load_config
from simulator.generator import generate_simulation
from simulator.runner import replay_events

DEMO_SEED = 900
ALERT_QUEUE_MIN_P = 0.10
NOTABLE_EVENT_MIN_P = 0.25
MAX_EXPORT_BYTES = 5_000_000
MAX_EXPLAIN_FEATURES = 8


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt_money(v: float) -> str:
    return f"${v:,.0f}" if abs(v) >= 100 else f"${v:,.2f}"


def _fmt_minutes(v: float) -> str:
    if v < 0:
        return "none on record"
    if v < 60:
        return f"{v:.1f} min"
    return f"{v / 60.0:.1f} h"


def _describe_feature(name: str, value: float) -> str:
    """Return a neutral, value-accurate plain-English phrase for a feature."""
    if name == "amount":
        return f"Current transaction amount was {_fmt_money(value)}"
    if name == "direction_is_in":
        return "Current transaction was incoming (credit)" if value >= 0.5 else "Current transaction was outgoing (debit)"
    if name.startswith("channel_"):
        ch = name.removeprefix("channel_").replace("_", " ")
        return f"Used the {ch} rail" if value >= 0.5 else f"Did not use the {ch} rail"
    if name.startswith("acct_type_"):
        at = name.removeprefix("acct_type_").replace("_", " ")
        return f"Account type is {at}" if value >= 0.5 else f"Account type is not {at}"
    if name == "balance":
        return f"Available account balance was {_fmt_money(value)}"
    if name == "amount_to_balance_ratio":
        return f"Transaction size was {value * 100:.0f}% of balance"
    if name == "in_sum_24h_vs_balance":
        return f"24h incoming volume was {value:.2f}× current balance"
    if name == "in_mean_24h":
        return f"Average incoming transfer (24h) was {_fmt_money(value)}"
    if name == "is_round_amount":
        return "Amount was a round multiple of $5" if value >= 0.5 else "Amount was not a round multiple of $5"
    if name == "is_external_counterparty":
        return "Counterparty was external" if value >= 0.5 else "Counterparty was internal"
    if name == "in_ext_frac_24h":
        return f"{value * 100:.0f}% of 24h inflows came from external sources"
    if name == "out_ext_frac_24h":
        return f"{value * 100:.0f}% of 24h outflows went to external destinations"
    if name == "time_since_prev_txn_min":
        return f"Time since previous transaction: {_fmt_minutes(value)}"
    if name == "time_since_prev_inflow_min":
        return f"Time since previous inflow: {_fmt_minutes(value)}"
    if name == "time_since_prev_outflow_min":
        return f"Time since previous outflow: {_fmt_minutes(value)}"
    if name == "inflow_span_24h_min":
        return f"24h inflows spanned {_fmt_minutes(value)}"
    if name == "fan_in_out_ratio_24h":
        return f"24h fan-in / (fan-out + 1) ratio was {value:.2f}"
    if name == "fan_in_out_ratio_7d":
        return f"7d fan-in / (fan-out + 1) ratio was {value:.2f}"
    if name == "counterparty_is_new_7d":
        return "Counterparty had not been seen in the prior 7 days" if value >= 0.5 else "Counterparty was seen in the prior 7 days"
    if name == "in_repeat_sender_frac_24h":
        return f"{value * 100:.0f}% of 24h inflows were from repeat senders"
    if name == "short_cycle_2_24h":
        return f"{int(round(value))} 2-step cycle(s) closed in the last 24h"
    if name == "short_cycle_3_24h":
        return f"{int(round(value))} 3-step cycle(s) closed in the last 24h"

    m = re.match(r"^(in_degree|out_degree|in_count|out_count|txn_count|in_sum|out_sum|net_flow|out_to_in_ratio|velocity_per_min)_(5m|1h|24h|7d)$", name)
    if m:
        metric, win = m.group(1), m.group(2)
        if metric == "in_degree":
            return f"Received from {int(round(value))} distinct sender(s) in {win}"
        if metric == "out_degree":
            return f"Sent to {int(round(value))} distinct recipient(s) in {win}"
        if metric == "in_count":
            return f"{int(round(value))} incoming transfer(s) in {win}"
        if metric == "out_count":
            return f"{int(round(value))} outgoing transfer(s) in {win}"
        if metric == "txn_count":
            return f"{int(round(value))} total transaction(s) in {win}"
        if metric == "in_sum":
            return f"Incoming volume in {win} was {_fmt_money(value)}"
        if metric == "out_sum":
            return f"Outgoing volume in {win} was {_fmt_money(value)}"
        if metric == "net_flow":
            sign = "+" if value >= 0 else "-"
            return f"Net flow in {win} was {sign}{_fmt_money(abs(value))}"
        if metric == "out_to_in_ratio":
            return f"Outflow-to-inflow ratio in {win} was {value:.2f}"
        if metric == "velocity_per_min":
            return f"Transaction velocity in {win} was {_fmt_money(value)}/min"
    return f"{name} was {value:.3f}"


def _format_explanation(
    feature_columns: Sequence[str],
    feature_values: Mapping[str, float],
    contribs: np.ndarray,
    p_raw: float,
    p_cal: float,
) -> Dict[str, object]:
    """Build exact LightGBM `pred_contrib` explanation with signed plain-English reasons."""
    feat_contribs = contribs[:-1]
    base_margin = float(contribs[-1])
    raw_margin = float(base_margin + float(feat_contribs.sum()))

    ranked_indices = np.argsort(np.abs(feat_contribs))[::-1][:MAX_EXPLAIN_FEATURES]
    top_reasons = []
    for idx in ranked_indices:
        c = float(feat_contribs[idx])
        if abs(c) < 1e-9:
            continue
        col = str(feature_columns[idx])
        val = float(feature_values[col])
        direction = "raised" if c > 0 else "lowered"
        desc = _describe_feature(col, val)
        sign_str = f"+{c:.3f}" if c > 0 else f"{c:.3f}"
        text = f"{desc} — {direction} raw mule score ({sign_str})"
        top_reasons.append(
            {
                "feature": col,
                "value": round(val, 4),
                "contribution": round(c, 4),
                "effect": direction,
                "text": text,
            }
        )

    return {
        "base_margin": round(base_margin, 4),
        "raw_margin": round(raw_margin, 4),
        "p_raw": round(p_raw, 5),
        "p_cal": round(p_cal, 5),
        "note": "Exact LightGBM TreeSHAP contributions to raw log-odds margin before isotonic calibration.",
        "reasons": top_reasons,
    }


def _parse_money(text: str) -> float:
    return float(text.replace(",", "").replace("$", "").replace("−", "-").strip())


def parse_phase0_no_go_from_decisions(decisions_path: Path) -> Dict[str, object]:
    """Parse Phase 0 NO-GO figures strictly from `docs/DECISIONS.md` #13; fail loudly if missing."""
    raw = decisions_path.read_text(encoding="utf-8")
    m_sec = re.search(r"13\.\s+\*\*Phase 0 NO-GO.*?(?=\n14\.|\n## |\Z)", raw, flags=re.S)
    if not m_sec:
        raise ValueError(f"Could not locate Decision #13 (Phase 0 NO-GO) in {decisions_path}")
    sec = m_sec.group(0)

    def _req(pattern: str, field: str) -> re.Match[str]:
        m = re.search(pattern, sec)
        if not m:
            raise ValueError(f"Missing required Phase 0 field '{field}' in {decisions_path} #13")
        return m

    m_base = _req(
        r"threshold=([0-9.]+).*?net_at_freeze = \$([0-9,.]+)/seed.*?net_total = \$([0-9,.]+)/seed.*?ff_rate = ([0-9.]+)%.*?`(\d+)/(\d+)` active mules caught.*?`(\d+)/(\d+)` missed",
        "baseline tuned_thr_v2",
    )
    m_same = _req(r"oracle_timing_same_mules` achieved `\$([0-9,.]+)/seed`", "oracle_timing_same_mules")
    m_diff = _req(r"Mean diff: \*\*`\+\$([0-9,.]+)/seed` \(`\+([0-9.]+)%` of baseline\)\*\*", "mean diff")
    m_ci = _req(r"Paired 95% CI \(`n=(\d+)`, `t_crit=([0-9.]+)`\): \*\*`\[([−+-]?\$[0-9,.]+),\s*([−+-]?\$[0-9,.]+)\]`\*\*", "paired 95% CI")
    m_peak = _req(r"oracle_timing_peak = \$([0-9,.]+)/seed` \(`([0-9.]+)%` in-window recovery\)", "oracle_timing_peak")
    m_wait = _req(r"wait_from_trigger − base = \+\$([0-9,.]+)/seed` \(`\[([−+-]?\$[0-9,.]+),\s*([−+-]?\$[0-9,.]+)\]`\)", "wait_from_trigger")
    m_v1o = _req(r"oracle_v1_first_inflow` `net_at_freeze = \$([0-9,.]+)/seed`", "oracle_v1_first_inflow")
    m_dgap = _req(r"\+\$([0-9,.]+)/seed` detection gap", "detection gap")

    return {
        "source": "docs/DECISIONS.md#13",
        "tuning_seeds": "500–504",
        "window_days": [22, 30],
        "cost_multiplier": 1.0,
        "ff_cap": 0.004,
        "verdict": "NO-GO",
        "baseline_threshold": float(m_base.group(1)),
        "baseline_net_at_freeze_mean": _parse_money(m_base.group(2)),
        "baseline_net_total_mean": _parse_money(m_base.group(3)),
        "baseline_ff_rate": float(m_base.group(4)) / 100.0,
        "active_mules_caught": int(m_base.group(5)),
        "total_active_mules": int(m_base.group(6)),
        "active_mules_missed": int(m_base.group(7)),
        "same_mules_oracle_net_at_freeze_mean": _parse_money(m_same.group(1)),
        "deciding_diff_mean": _parse_money(m_diff.group(1)),
        "deciding_diff_pct_of_baseline": float(m_diff.group(2)),
        "n_seeds": int(m_ci.group(1)),
        "t_crit": float(m_ci.group(2)),
        "deciding_diff_ci95_low": _parse_money(m_ci.group(3)),
        "deciding_diff_ci95_high": _parse_money(m_ci.group(4)),
        "oracle_timing_peak_net_at_freeze_mean": _parse_money(m_peak.group(1)),
        "oracle_timing_peak_in_window_recovery": float(m_peak.group(2)) / 100.0,
        "wait_from_trigger_diff_mean": _parse_money(m_wait.group(1)),
        "wait_from_trigger_ci95_low": _parse_money(m_wait.group(2)),
        "wait_from_trigger_ci95_high": _parse_money(m_wait.group(3)),
        "oracle_v1_first_inflow_net_at_freeze_mean": _parse_money(m_v1o.group(1)),
        "detection_gap_upper_bound_mean": _parse_money(m_dgap.group(1)),
        "note": "oracle_timing_peak is an evaluation-only upper bound, not achievable gain.",
    }


def _freeze_precision(true_catches: int, false_freezes: int) -> Optional[float]:
    denom = true_catches + false_freezes
    return (true_catches / denom) if denom > 0 else None


def _compute_v1_share_of_oracle(v1_csv_path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    df = pd.read_csv(v1_csv_path)
    oracle = df[(df["cost_multiplier"] == 1.0) & (df["policy"] == "oracle_upper_bound")][
        ["seed", "stolen_held_total"]
    ].rename(columns={"stolen_held_total": "oracle_held"})
    merged = df.merge(oracle, on="seed", how="left")
    merged["share"] = merged["stolen_held_total"] / merged["oracle_held"]

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mult, mgrp in merged.groupby("cost_multiplier"):
        mkey = f"{float(mult):.1f}x"
        out[mkey] = {}
        for pol, pgrp in mgrp.groupby("policy"):
            vals = pgrp["share"].to_numpy(dtype=np.float64)
            mean = float(vals.mean())
            std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            half = (2.093 if len(vals) == 20 else 1.96) * std / math.sqrt(len(vals))
            out[mkey][str(pol)] = {
                "pooled": float(pgrp["stolen_held_total"].sum() / pgrp["oracle_held"].sum()),
                "mean": mean,
                "ci95_low": mean - half,
                "ci95_high": mean + half,
            }
    return out


def export_results_json(
    v2_summary_path: Path,
    v1_summary_path: Path,
    v1_csv_path: Path,
    decisions_path: Path,
) -> Dict[str, object]:
    v2 = json.loads(v2_summary_path.read_text(encoding="utf-8"))
    v1 = json.loads(v1_summary_path.read_text(encoding="utf-8"))
    phase0 = parse_phase0_no_go_from_decisions(decisions_path)
    v1_share = _compute_v1_share_of_oracle(v1_csv_path)

    # Enrich v2 models with freeze_precision computed from committed results
    for mname, mdata in v2["models"].items():
        catches = int(mdata["active_mules_caught"])
        ff = int(mdata["false_freezes"])
        mdata["freeze_precision"] = _freeze_precision(catches, ff)
        mdata["total_frozen_for_precision"] = catches + ff
        mdata["active_mules_missed"] = int(mdata["total_active_mules"]) - catches
        mdata["active_mule_miss_rate"] = (
            (int(mdata["total_active_mules"]) - catches) / int(mdata["total_active_mules"])
        )

    # Enrich v1 policy results with freeze_precision and post-hoc share of oracle's
    for pr in v1["policy_results"]:
        mkey = f"{float(pr['cost_multiplier']):.1f}x"
        catches = int(pr["mules_frozen"])
        ff = int(pr["false_freezes"])
        pr["freeze_precision"] = _freeze_precision(catches, ff)
        pr["share_of_oracle_post_hoc"] = v1_share.get(mkey, {}).get(str(pr["policy"]))

    for hkey in ("tuned_ff_le_005", "ev_recent_inflow"):
        hp = v1["headline"][hkey]
        hp["freeze_precision"] = _freeze_precision(int(hp["mules_frozen"]), int(hp["false_freezes"]))
        hp["share_of_oracle_post_hoc"] = v1_share.get("1.0x", {}).get(str(hp["policy"]))

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "simulated": True,
        "sources": {
            "v2_summary": str(v2_summary_path),
            "v1_summary": str(v1_summary_path),
            "v1_csv": str(v1_csv_path),
            "phase0": "docs/DECISIONS.md#13",
        },
        "definitions": {
            "freeze_precision_v2": "active_mules_caught / (active_mules_caught + false_freezes) on unseen test seeds 400–419.",
            "freeze_precision_v1": "mules_frozen / (mules_frozen + false_freezes) on unseen test seeds 300–319.",
            "recovery_rate_v1": "Share of all 30-day stolen money held inside [22, 30).",
            "share_of_oracle_v1": "Post-hoc metric: stolen_held_total / oracle_upper_bound stolen_held_total.",
            "in_window_recovery_v2": "Stolen held divided by policy-independent no-freeze in-window stolen money.",
        },
        "v2": v2,
        "phase0_no_go": phase0,
        "v1": v1,
        "limitations": [
            "Synthetic data only: no real customer data; pass_through_external_payout_prob is set to 1.0 (removing internal rent-split payouts to avoid an internal-payout shortcut).",
            "One mule pattern: fan-in → cash-out only. Chains, fan-out, and laundering cycles are not yet generated (short_cycle_2_24h and short_cycle_3_24h are always 0).",
            "Post-freeze inflow assumption: debit freeze holds stolen funds arriving after an account is frozen. Both net_total and net_at_freeze are reported.",
            "Non-adaptive attackers: senders do not probe freeze thresholds or adapt timing, amounts, or hop counts.",
            "No graph gain: full and no_graph performed essentially identically in v1 (0.2868 vs 0.2897 raw decision PR-AUC); v2 did not re-run the no_graph ablation.",
            "Unanalysed lc_40 misses: rent_split overlap was the main blocker in v1-model analysis on tuning seeds (500–504), and 71% of active mules are still missed by lc_40 on 400–419, but lc_40's specific misses have not been analysed yet.",
            "Post-hoc policy note (v1): ev_recent_inflow was added after inspecting initial calibration-seed results for ev_rule (before any test seed was generated), and still fails the <= 0.5% false-freeze target at every cost multiplier on test.",
        ],
    }


def export_demo_seed900(
    config_path: Path,
    bundle_path: Path,
    seed: int = DEMO_SEED,
) -> Dict[str, object]:
    """Run real replay on `seed` with frozen `lc_40` and export compact, leak-safe JSON."""
    cfg = load_config(config_path)
    cfg_hash = compute_config_hash(cfg)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle["config_hash"] != cfg_hash:
        raise ValueError(f"config_hash mismatch: {bundle['config_hash']} != {cfg_hash}")

    spec = bundle["models"]["lc_40"]
    model_dir = Path(spec["model_dir"])
    bundle_pkl = model_dir / "bundle.pkl"
    if not bundle_pkl.is_file():
        raise FileNotFoundError(f"Missing frozen lc_40 model at {bundle_pkl}")
    got_sha = _sha256(bundle_pkl)
    if got_sha != spec["bundle_sha256"]:
        raise ValueError(f"SHA-256 mismatch for lc_40: {got_sha} != {spec['bundle_sha256']}")

    det = load_detector(model_dir)
    if not det.is_available or not det.is_calibrated:
        raise RuntimeError("Frozen lc_40 detector is unavailable or uncalibrated")
    thr = float(spec["threshold"])
    cost_map = {str(k): float(v) for k, v in cfg.costs.false_freeze_cost.items()}
    pol = TunedThresholdPolicy(thr, False, cost_map, 1.0)
    win = (float(bundle["window_days"][0]), float(bundle["window_days"][1]))

    base_ts = pd.Timestamp(cfg.sim_start_time)
    if base_ts.tzinfo is None:
        base_ts = base_ts.tz_localize("UTC")
    win_start = base_ts + pd.Timedelta(days=win[0])
    win_end = base_ts + pd.Timedelta(days=win[1])
    prior_7d = win_start - pd.Timedelta(days=7)

    sim = generate_simulation(cfg, seed=seed)
    txns_to_end = sim.transactions[sim.transactions["timestamp"] < win_end].copy()
    ch_to_idx = {ch: i for i, ch in enumerate(CANONICAL_CHANNELS)}
    acct_info = sim.accounts.set_index("account_id")
    mule_set = set(sim.labels.loc[sim.labels["is_mule"], "account_id"].astype(str))
    first_stolen_map = sim.labels.set_index("account_id")["first_stolen_inflow_at"].to_dict()
    prov_df = sim.txn_provenance.set_index("txn_id")[["is_stolen", "pattern_type"]]
    is_stolen_map = prov_df["is_stolen"].to_dict()
    pat_map = prov_df["pattern_type"].to_dict()
    internal_set = set(sim.accounts["account_id"].astype(str))

    # Real replay with live freeze feedback (freezes block later outbound transfers!)
    builder = PointInTimeFeatureBuilder(include_graph=True, txn_only=False)
    frozen_once: set[str] = set()
    frozen_at_sec: Dict[str, float] = {}
    acct_scores: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    acct_feat_snapshots: Dict[str, List[Tuple[float, str, float, float, str, Dict[str, float]]]] = defaultdict(list)
    acct_blocked_count: Dict[str, int] = defaultdict(int)
    acct_end_balance: Dict[str, float] = {}
    acct_txn_count_win: Dict[str, int] = defaultdict(int)
    compact_txns: List[List[object]] = []
    notable_events: List[Dict[str, object]] = []
    blocked_txn_ids: List[Dict[str, object]] = []
    freeze_records: List[Dict[str, object]] = []
    total_decisions = 0
    total_blocked = 0

    # Track ego-graph edges aggregated per (src, dst, is_window)
    edge_agg: Dict[Tuple[str, str, bool], Dict[str, object]] = {}
    # Also track true active mules & stolen balances inside [win_start, win_end) strictly for isolated ground_truth
    stolen_cents = {aid: 0 for aid in internal_set}
    active_mules_in_win: set[str] = set()
    rs_targets_in_win: set[str] = set()
    entered_win = False

    def _add_edge(src: str, dst: str, amt: float, ch: str, is_win: bool, blocked: bool) -> None:
        key = (src, dst, is_win)
        e = edge_agg.get(key)
        if e is None:
            e = {"src": src, "dst": dst, "total_amt": 0.0, "count": 0, "blocked_count": 0, "channels": set()}
            edge_agg[key] = e
        if blocked:
            e["blocked_count"] = int(e["blocked_count"]) + 1
            e["total_amt"] = float(e["total_amt"]) + amt
        else:
            e["total_amt"] = float(e["total_amt"]) + amt
        e["count"] = int(e["count"]) + 1
        e["channels"].add(ch)

    def _on_event(event, result, get_snapshot):
        nonlocal total_decisions, total_blocked, entered_win
        t_sec = round((event.timestamp - base_ts).total_seconds(), 1)
        is_win = event.timestamp >= win_start

        if not entered_win and is_win:
            entered_win = True
            for aid in mule_set:
                if stolen_cents[aid] > 0:
                    active_mules_in_win.add(aid)

        # Track ground-truth active mules strictly in memory (written ONLY to isolated ground_truth)
        if result.status == "applied":
            if result.source_id in internal_set:
                stolen_cents[result.source_id] -= min(stolen_cents[result.source_id], result.amount_cents)
            if result.destination_id in internal_set and is_stolen_map.get(event.txn_id, False):
                stolen_cents[result.destination_id] += result.amount_cents
                if is_win:
                    active_mules_in_win.add(result.destination_id)

        if is_win and pat_map.get(event.txn_id) == "rent_split_in":
            rs_targets_in_win.add(event.destination_id)

        # Track edges for prior 7d context + window [22, 30)
        if event.timestamp >= prior_7d and result.status in ("applied", "blocked_frozen"):
            _add_edge(event.source_id, event.destination_id, event.amount, event.channel, is_win, result.status == "blocked_frozen")

        if is_win:
            if result.source_id in internal_set:
                acct_txn_count_win[result.source_id] += 1
                ss = get_snapshot(result.source_id)
                if ss is not None:
                    acct_end_balance[result.source_id] = float(ss.balance)
            if result.destination_id in internal_set:
                acct_txn_count_win[result.destination_id] += 1
                ds = get_snapshot(result.destination_id)
                if ds is not None:
                    acct_end_balance[result.destination_id] = float(ds.balance)

            is_blk = 1 if result.status == "blocked_frozen" else 0
            if result.status in ("applied", "blocked_frozen"):
                compact_txns.append([
                    t_sec,
                    event.source_id,
                    event.destination_id,
                    round(float(event.amount), 2),
                    ch_to_idx.get(event.channel, 0),
                    is_blk,
                ])

            if is_blk:
                total_blocked += 1
                acct_blocked_count[event.source_id] += 1
                blocked_txn_ids.append({
                    "txn_id": event.txn_id,
                    "t_sec": t_sec,
                    "source_id": event.source_id,
                    "destination_id": event.destination_id,
                    "amount": round(float(event.amount), 2),
                    "channel": event.channel,
                })
                notable_events.append({
                    "kind": "blocked",
                    "t_sec": t_sec,
                    "txn_id": event.txn_id,
                    "account_id": event.source_id,
                    "counterparty_id": event.destination_id,
                    "amount": round(float(event.amount), 2),
                    "channel": event.channel,
                })

        rows = builder.observe_event(event, result, get_snapshot)
        if not rows or not is_win:
            return []

        to_freeze: List[str] = []
        for row in rows:
            aid = str(row.meta["account_id"])
            snap = get_snapshot(aid)
            if snap is None or snap.frozen or aid in frozen_once:
                continue
            total_decisions += 1
            pred = det.predict_one(row.features)
            dec = pol.decide(snapshot=snap, prediction=pred)
            p_cal = float(pred.p_mule) if pred.p_mule is not None else 0.0
            p_raw = float(pred.p_raw) if pred.p_raw is not None else 0.0
            acct_end_balance[aid] = float(snap.balance)

            acct_scores[aid].append({
                "t_sec": t_sec,
                "txn_id": event.txn_id,
                "dir": row.meta["direction"],
                "amt": round(float(event.amount), 2),
                "ch": event.channel,
                "bal": round(float(snap.balance), 2),
                "p_raw": round(p_raw, 5),
                "p_cal": round(p_cal, 5),
                "action": dec.action,
            })
            acct_feat_snapshots[aid].append((t_sec, event.txn_id, p_raw, p_cal, dec.action, dict(row.features)))

            if dec.action == "FREEZE":
                frozen_once.add(aid)
                frozen_at_sec[aid] = t_sec
                to_freeze.append(aid)
                freeze_records.append({
                    "account_id": aid,
                    "txn_id": event.txn_id,
                    "t_sec": t_sec,
                    "p_cal": round(p_cal, 5),
                    "p_raw": round(p_raw, 5),
                    "balance": round(float(snap.balance), 2),
                    "account_type": snap.account_type,
                    "false_freeze_cost": float(cost_map[snap.account_type]),
                })
                notable_events.append({
                    "kind": "freeze",
                    "t_sec": t_sec,
                    "txn_id": event.txn_id,
                    "account_id": aid,
                    "amount": round(float(event.amount), 2),
                    "balance": round(float(snap.balance), 2),
                    "p_cal": round(p_cal, 5),
                    "p_raw": round(p_raw, 5),
                    "channel": event.channel,
                })
            elif p_cal >= NOTABLE_EVENT_MIN_P:
                notable_events.append({
                    "kind": "alert",
                    "t_sec": t_sec,
                    "txn_id": event.txn_id,
                    "account_id": aid,
                    "amount": round(float(event.amount), 2),
                    "balance": round(float(snap.balance), 2),
                    "p_cal": round(p_cal, 5),
                    "p_raw": round(p_raw, 5),
                    "channel": event.channel,
                    "dir": row.meta["direction"],
                })
        return to_freeze

    replay = replay_events(sim, transactions_override=txns_to_end, on_event=_on_event)
    hid = replay.ledger.get_hidden_account_metrics().set_index("account_id")

    # Build hourly timeline histogram across [22, 30) (192 buckets)
    w0_sec = win[0] * 86400.0
    n_buckets = int(round((win[1] - win[0]) * 24))
    buckets = [
        {"hour_idx": i, "t_sec": round(w0_sec + i * 3600.0, 1), "txn_count": 0, "volume": 0.0, "alert_count": 0, "freeze_count": 0, "blocked_count": 0}
        for i in range(n_buckets)
    ]
    for t_sec, _, _, amt, _, is_blk in compact_txns:
        bi = min(n_buckets - 1, max(0, int((float(t_sec) - w0_sec) // 3600.0)))
        buckets[bi]["txn_count"] += 1
        buckets[bi]["volume"] = round(buckets[bi]["volume"] + float(amt), 2)
        if is_blk:
            buckets[bi]["blocked_count"] += 1
    for ev in notable_events:
        bi = min(n_buckets - 1, max(0, int((float(ev["t_sec"]) - w0_sec) // 3600.0)))
        if ev["kind"] == "freeze":
            buckets[bi]["freeze_count"] += 1
        elif ev["kind"] == "alert":
            buckets[bi]["alert_count"] += 1

    # Select inspectable accounts: public (alerted or frozen) + hidden-only (active mules, rent_split targets)
    alerted_accts = {
        aid for aid, sc_list in acct_scores.items() if any(float(s["p_cal"]) >= ALERT_QUEUE_MIN_P for s in sc_list)
    }
    public_visible_accts = alerted_accts | frozen_once
    inspect_accts = sorted(public_visible_accts | active_mules_in_win | rs_targets_in_win)

    # Pre-index aggregated edges per account
    edges_by_acct: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for (src, dst, is_win), e in edge_agg.items():
        rec = {
            "src": src,
            "dst": dst,
            "total_amt": round(float(e["total_amt"]), 2),
            "count": int(e["count"]),
            "blocked_count": int(e["blocked_count"]),
            "channels": sorted(e["channels"]),
            "is_window": bool(is_win),
        }
        if src in inspect_accts:
            edges_by_acct[src].append(rec)
        if dst in inspect_accts and dst != src:
            edges_by_acct[dst].append(rec)

    # Compute exact LightGBM pred_contrib explanations for notable decisions per account
    booster = det._model.booster_  # type: ignore[union-attr]
    accounts_out: Dict[str, Dict[str, object]] = {}
    ground_truth_out: Dict[str, Dict[str, object]] = {}

    for aid in inspect_accts:
        sc_list = acct_scores.get(aid, [])
        snaps = acct_feat_snapshots.get(aid, [])
        peak_cal = max((float(s["p_cal"]) for s in sc_list), default=0.0)
        peak_raw = max((float(s["p_raw"]) for s in sc_list), default=0.0)
        is_frozen = aid in frozen_once
        is_pub = aid in public_visible_accts

        # Pick public-event-only explanation points (never using hidden labels!)
        chosen_indices: List[Tuple[str, int]] = []
        seen_idx: set[int] = set()
        if snaps:
            for i, (_, _, _, _, act, _) in enumerate(snaps):
                if act == "FREEZE" and i not in seen_idx:
                    chosen_indices.append(("Freeze decision", i))
                    seen_idx.add(i)
                    break
            peak_i = int(max(range(len(snaps)), key=lambda i: (snaps[i][3], snaps[i][2])))
            if peak_i not in seen_idx:
                chosen_indices.append(("Peak score decision", peak_i))
                seen_idx.add(peak_i)
            for i, (_, _, _, pc, _, _) in enumerate(snaps):
                if pc >= NOTABLE_EVENT_MIN_P and i not in seen_idx:
                    chosen_indices.append(("First alert (≥0.25)", i))
                    seen_idx.add(i)
                    break

        explanations = []
        if chosen_indices:
            X_batch = np.asarray(
                [[float(snaps[i][5][c]) for c in det.feature_columns] for _, i in chosen_indices],
                dtype=np.float64,
            )
            contrib_batch = booster.predict(X_batch, pred_contrib=True)
            for (lbl, i), c_row in zip(chosen_indices, contrib_batch):
                t_sec, tid, p_raw, p_cal, act, feat_dict = snaps[i]
                ex = _format_explanation(det.feature_columns, feat_dict, c_row, p_raw, p_cal)
                ex.update({"label": lbl, "t_sec": t_sec, "txn_id": tid, "action": act})
                explanations.append(ex)

        atype = str(acct_info.loc[aid, "account_type"])
        accounts_out[aid] = {
            "id": aid,
            "account_type": atype,
            "bank_id": str(acct_info.loc[aid, "bank_id"]),
            "false_freeze_cost": float(cost_map[atype]),
            "visible_without_reveal": bool(is_pub),
            "frozen": is_frozen,
            "frozen_at_sec": frozen_at_sec.get(aid),
            "balance_end": round(float(acct_end_balance.get(aid, hid.loc[aid, "total_balance"])), 2),
            "blocked_outflows": int(acct_blocked_count.get(aid, 0)),
            "n_txns_window": int(acct_txn_count_win.get(aid, 0)),
            "peak_p_cal": round(peak_cal, 5),
            "peak_p_raw": round(peak_raw, 5),
            "scores": sc_list,
            "edges": sorted(edges_by_acct.get(aid, []), key=lambda e: (not e["is_window"], -e["total_amt"])),
            "explanations": explanations,
        }

        is_mule = aid in mule_set
        is_active = aid in active_mules_in_win
        if is_frozen and is_mule:
            outcome = "catch"
        elif is_frozen and not is_mule:
            outcome = "false_freeze"
        elif not is_frozen and is_active:
            outcome = "miss"
        else:
            outcome = "cleared"
        fs_ts = first_stolen_map.get(aid)
        fs_sec = round((pd.Timestamp(fs_ts) - base_ts).total_seconds(), 1) if pd.notna(fs_ts) else None
        ground_truth_out[aid] = {
            "is_mule": bool(is_mule),
            "is_active_mule": bool(is_active),
            "is_rent_split_target": bool(aid in rs_targets_in_win),
            "outcome": outcome,
            "stolen_held_at_freeze": round(float(hid.loc[aid, "stolen_held_at_freeze"]), 2),
            "stolen_held_after_freeze": round(float(hid.loc[aid, "stolen_held_after_freeze"]), 2),
            "first_stolen_inflow_sec": fs_sec,
        }

    # Include ground_truth summary strictly inside isolated ground_truth block
    n_caught = sum(1 for v in ground_truth_out.values() if v["outcome"] == "catch")
    n_ff = sum(1 for v in ground_truth_out.values() if v["outcome"] == "false_freeze")
    n_miss = sum(1 for v in ground_truth_out.values() if v["outcome"] == "miss")

    return {
        "meta": {
            "seed": int(seed),
            "simulated": True,
            "config_hash": cfg_hash,
            "model_version": det.model_version,
            "threshold": thr,
            "cost_multiplier": 1.0,
            "window_days": list(win),
            "start_time_iso": base_ts.isoformat(),
            "channels": list(CANONICAL_CHANNELS),
            "total_txns_in_window": len(compact_txns),
            "total_decisions_in_window": total_decisions,
            "total_freezes": len(freeze_records),
            "total_blocked_outflows": total_blocked,
            "alert_queue_min_p": ALERT_QUEUE_MIN_P,
            "notable_event_min_p": NOTABLE_EVENT_MIN_P,
            "public_account_count": len(public_visible_accts),
            "total_exported_accounts": len(accounts_out),
            "disclaimer": "Illustrative single simulated world (seed 900, days 22–30). Not benchmark results.",
        },
        "timeline_buckets": buckets,
        "txns": compact_txns,
        "notable_events": notable_events,
        "freezes": freeze_records,
        "blocked_outflows": blocked_txn_ids,
        "accounts": accounts_out,
        "ground_truth": {
            "summary": {
                "active_mules": len(active_mules_in_win),
                "caught": n_caught,
                "missed": n_miss,
                "false_freezes": n_ff,
                "rent_split_targets": len(rs_targets_in_win),
            },
            "accounts": ground_truth_out,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export static JSON for Freeze or Watch web demo.")
    parser.add_argument("--config", default="configs/v1_default.yaml")
    parser.add_argument("--bundle", default="configs/policy_bundle_v2.json")
    parser.add_argument("--out-dir", default="web/public/data")
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    demo_payload = export_demo_seed900(Path(args.config), Path(args.bundle), seed=args.seed)
    results_payload = export_results_json(
        v2_summary_path=Path("results/v2_benchmark_summary.json"),
        v1_summary_path=Path("results/v1_benchmark_summary.json"),
        v1_csv_path=Path("results/v1_per_seed_results.csv"),
        decisions_path=Path("docs/DECISIONS.md"),
    )

    demo_path = out_dir / "demo_seed900.json"
    results_path = out_dir / "results.json"
    demo_bytes = json.dumps(demo_payload, separators=(",", ":")).encode("utf-8")
    results_bytes = json.dumps(results_payload, separators=(",", ":")).encode("utf-8")
    total = len(demo_bytes) + len(results_bytes)
    if total >= MAX_EXPORT_BYTES:
        raise ValueError(f"Export exceeds 5 MB limit: {total} bytes")

    demo_path.write_bytes(demo_bytes)
    results_path.write_bytes(results_bytes)
    print(f"Wrote {demo_path} ({len(demo_bytes):,} bytes / {len(demo_bytes)/1024:.1f} KB)")
    print(f"Wrote {results_path} ({len(results_bytes):,} bytes / {len(results_bytes)/1024:.1f} KB)")
    print(f"Total exported JSON: {total:,} bytes ({total/1024/1024:.2f} MB < 5.00 MB limit)")


if __name__ == "__main__":
    main()
