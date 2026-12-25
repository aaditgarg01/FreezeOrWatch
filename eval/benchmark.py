"""Frozen v1 benchmark evaluator across unseen test seeds (300-319).

Loads all tuned thresholds strictly from `configs/policy_bundle_v1.json` (never
retunes on test seeds) and validates `config_hash` and `model_version`.

Pre-registered rules (docs/DECISIONS.md #11):
- Headline: C = 1.0x, `net_total`, `tuned_ff<=0.5%` vs `ev_recent_inflow`,
  shown with `net_at_freeze` and `false_freeze_rate`.
- Any policy with `false_freeze_rate > 0.005` (0.5%) on test is explicitly
  reported as FAILING the false-freeze target, regardless of its net value.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from features import PointInTimeFeatureBuilder
from models.dataset import build_labeled_split, evaluate_predictions
from models.detector import DetectorProtocol, VariantName, load_detector, variant_to_flags
from policy.policies import (
    EVPolicy,
    EVRecentInflowPolicy,
    FixedThresholdPolicy,
    OraclePolicy,
    PolicyProtocol,
    TunedThresholdPolicy,
)
from policy.replay import _aggregate_seed_metrics, run_single_seed_replay
from simulator.config import SimulatorConfig, compute_config_hash, load_config
from simulator.generator import SimulationResult, generate_simulation
from simulator.runner import replay_events

DEFAULT_BUNDLE_PATH = Path("configs/policy_bundle_v1.json")
FALSE_FREEZE_TARGET = 0.005

# Exact two-sided 95% Student-t critical values for small sample sizes
_T_CRIT_95: Dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    24: 2.064, 29: 2.045, 30: 2.042,
}


@dataclass(frozen=True)
class ThresholdEntry:
    threshold: Optional[float]
    never_freeze: bool
    cal_net_value_in_sample: float
    cal_net_value_at_freeze_in_sample: float
    cal_false_freeze_rate_in_sample: float


@dataclass(frozen=True)
class PolicyBundle:
    """Immutable thresholds frozen on calibration seeds before test evaluation."""

    frozen_before_test_seeds: bool
    frozen_at_utc: str
    variant: VariantName
    model_version: str
    config_hash: str
    cal_seeds: Tuple[int, ...]
    cal_window_days: Tuple[float, float]
    tuned_by_cost_multiplier: Dict[str, ThresholdEntry]
    tuned_ff_le_005_by_cost_multiplier: Dict[str, ThresholdEntry]
    in_sample_note: str


def _parse_entries(raw_map: Mapping[str, Mapping[str, object]]) -> Dict[str, ThresholdEntry]:
    out: Dict[str, ThresholdEntry] = {}
    for k, v in raw_map.items():
        thr = v.get("threshold")
        out[str(k)] = ThresholdEntry(
            threshold=float(thr) if thr is not None else None,
            never_freeze=bool(v["never_freeze"]),
            cal_net_value_in_sample=float(v["cal_net_value_in_sample"]),
            cal_net_value_at_freeze_in_sample=float(v["cal_net_value_at_freeze_in_sample"]),
            cal_false_freeze_rate_in_sample=float(v["cal_false_freeze_rate_in_sample"]),
        )
    return out


def load_policy_bundle(
    path: str | Path = DEFAULT_BUNDLE_PATH,
    expected_config_hash: Optional[str] = None,
    expected_model_version: Optional[str] = None,
) -> PolicyBundle:
    """Load the frozen policy bundle and verify config/model hashes."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    bundle = PolicyBundle(
        frozen_before_test_seeds=bool(raw["frozen_before_test_seeds"]),
        frozen_at_utc=str(raw["frozen_at_utc"]),
        variant=raw["variant"],
        model_version=str(raw["model_version"]),
        config_hash=str(raw["config_hash"]),
        cal_seeds=tuple(int(s) for s in raw["cal_seeds"]),
        cal_window_days=(float(raw["cal_window_days"][0]), float(raw["cal_window_days"][1])),
        tuned_by_cost_multiplier=_parse_entries(raw["tuned_by_cost_multiplier"]),
        tuned_ff_le_005_by_cost_multiplier=_parse_entries(
            raw["tuned_ff_le_005_by_cost_multiplier"]
        ),
        in_sample_note=str(raw.get("in_sample_note", "")),
    )
    if expected_config_hash is not None and bundle.config_hash != expected_config_hash:
        raise ValueError(
            f"Policy bundle config_hash mismatch: bundle={bundle.config_hash}, "
            f"expected={expected_config_hash}"
        )
    if expected_model_version is not None and bundle.model_version != expected_model_version:
        raise ValueError(
            f"Policy bundle model_version mismatch: bundle={bundle.model_version}, "
            f"expected={expected_model_version}"
        )
    return bundle


def evaluate_ff_target_status(false_freeze_rate: float, target: float = FALSE_FREEZE_TARGET) -> str:
    """Return 'PASS' iff `false_freeze_rate <= target` (0.5%), else 'FAIL'."""
    return "PASS" if false_freeze_rate <= target else "FAIL"


def _mean_ci95(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    mean = float(arr.mean())
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean}
    std = float(arr.std(ddof=1))
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    half = t_crit * std / math.sqrt(n)
    return {"mean": mean, "std": std, "ci95_low": mean - half, "ci95_high": mean + half}


def _to_per_seed_records(
    seeds: Sequence[int],
    label: str,
    cost_multiplier: float,
    seed_rows: List[Dict[str, float]],
    threshold_used: Optional[float],
    never_freeze_used: bool,
) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for seed, r in zip(seeds, seed_rows):
        held_total = r["stolen_held_at_freeze"] + r["stolen_held_after_freeze"]
        net_total = held_total - r["false_freeze_cost_total"] - r["review_cost_total"]
        net_at = r["stolen_held_at_freeze"] - r["false_freeze_cost_total"] - r["review_cost_total"]
        rec_rate = (held_total / r["total_stolen_received"]) if r["total_stolen_received"] > 0 else 0.0
        ff_rate = (r["false_freezes"] / r["total_legit"]) if r["total_legit"] > 0 else 0.0
        records.append(
            {
                "seed": int(seed),
                "cost_multiplier": float(cost_multiplier),
                "policy": label,
                "threshold": threshold_used,
                "never_freeze": bool(never_freeze_used),
                "net_total": round(net_total, 2),
                "net_at_freeze": round(net_at, 2),
                "stolen_held_total": round(held_total, 2),
                "stolen_held_at_freeze": round(r["stolen_held_at_freeze"], 2),
                "stolen_held_after_freeze": round(r["stolen_held_after_freeze"], 2),
                "total_stolen_received": round(r["total_stolen_received"], 2),
                "recovery_rate": rec_rate,
                "false_freezes": int(r["false_freezes"]),
                "total_legit": int(r["total_legit"]),
                "false_freeze_rate": ff_rate,
                "false_freeze_cost_total": round(r["false_freeze_cost_total"], 2),
                "review_count": int(r["review_count"]),
                "mules_frozen": int(r["mules_frozen"]),
                "total_mules": int(r["total_mules"]),
                "accounts_frozen": int(r["mules_frozen"] + r["false_freezes"]),
                "blocked_outflows": int(r["blocked_outflows"]),
                "decisions_made": int(r["decisions_made"]),
            }
        )
    return records


def _summarize_policy(
    label: str,
    cost_multiplier: float,
    seed_rows: List[Dict[str, float]],
    per_seed_records: List[Dict[str, object]],
    threshold_used: Optional[float] = None,
    never_freeze_used: bool = False,
) -> Dict[str, object]:
    agg = _aggregate_seed_metrics(label, cost_multiplier, seed_rows)
    per_seed_net = [float(r["net_total"]) for r in per_seed_records]  # type: ignore[arg-type]
    per_seed_net_at = [float(r["net_at_freeze"]) for r in per_seed_records]  # type: ignore[arg-type]
    per_seed_ff_rate = [float(r["false_freeze_rate"]) for r in per_seed_records]  # type: ignore[arg-type]
    per_seed_rec = [float(r["recovery_rate"]) for r in per_seed_records]  # type: ignore[arg-type]
    ff_status = evaluate_ff_target_status(agg.false_freeze_rate)
    return {
        "policy": label,
        "cost_multiplier": float(cost_multiplier),
        "threshold": threshold_used,
        "never_freeze": bool(never_freeze_used),
        "net_total_sum": agg.net_value,
        "net_at_freeze_sum": agg.net_value_at_freeze,
        "stolen_held_total": agg.stolen_held_total,
        "stolen_held_at_freeze": agg.stolen_held_at_freeze,
        "stolen_held_after_freeze": agg.stolen_held_after_freeze,
        "total_stolen_received": agg.total_stolen_received,
        "recovery_rate_pooled": agg.recovery_rate,
        "false_freezes": agg.false_freezes,
        "total_legit": agg.total_legit,
        "false_freeze_rate": agg.false_freeze_rate,
        "ff_target_status": ff_status,
        "accounts_frozen": agg.accounts_frozen,
        "mules_frozen": agg.mules_frozen,
        "total_mules": agg.total_mules,
        "per_seed_net_total": per_seed_net,
        "per_seed_net_at_freeze": per_seed_net_at,
        "per_seed_recovery_rate": per_seed_rec,
        "per_seed_ff_rate": per_seed_ff_rate,
        "net_total_per_seed_ci95": _mean_ci95(per_seed_net),
        "net_at_freeze_per_seed_ci95": _mean_ci95(per_seed_net_at),
        "recovery_rate_per_seed_ci95": _mean_ci95(per_seed_rec),
        "ff_rate_per_seed_ci95": _mean_ci95(per_seed_ff_rate),
    }


def _scale_cost(rows_1x: List[Dict[str, float]], mult: float) -> List[Dict[str, float]]:
    out = []
    for r in rows_1x:
        nr = dict(r)
        nr["false_freeze_cost_total"] = float(r["false_freeze_cost_total"]) * mult
        out.append(nr)
    return out


def _measure_decision_latency(
    config: SimulatorConfig,
    sims: Sequence[SimulationResult],
    window_days: Tuple[float, float],
    detector: DetectorProtocol,
    variant: VariantName,
) -> Dict[str, float]:
    """Measure end-to-end decision latency (feature update + predict + EV decide) in ms."""
    include_graph, txn_only = variant_to_flags(variant)
    base_ts = pd.Timestamp(config.sim_start_time)
    if base_ts.tzinfo is None:
        base_ts = base_ts.tz_localize("UTC")
    win_start = base_ts + pd.Timedelta(days=float(window_days[0]))
    win_end = base_ts + pd.Timedelta(days=float(window_days[1]))
    latencies_ns: List[int] = []

    for sim in sims:
        builder = PointInTimeFeatureBuilder(include_graph=include_graph, txn_only=txn_only)
        policy = EVRecentInflowPolicy(config.costs.false_freeze_cost, 1.0, config.costs.review_cost)
        txns = sim.transactions[sim.transactions["timestamp"] < win_end].copy()
        frozen_once: set[str] = set()

        def _on_event(event, result, get_snapshot):
            t0 = time.perf_counter_ns()
            rows = builder.observe_event(event, result, get_snapshot)
            if not rows or event.timestamp < win_start:
                return []
            to_freeze: List[str] = []
            scored_any = False
            for row in rows:
                aid = str(row.meta["account_id"])
                snap = get_snapshot(aid)
                if snap is None or snap.frozen or aid in frozen_once:
                    continue
                pred = detector.predict_one(row.features)
                dec = policy.decide(
                    snapshot=snap,
                    prediction=pred,
                    recent_inflow_24h=row.features.get("in_sum_24h"),
                )
                scored_any = True
                if dec.action == "FREEZE":
                    frozen_once.add(aid)
                    to_freeze.append(aid)
            if scored_any:
                latencies_ns.append(time.perf_counter_ns() - t0)
            return to_freeze

        replay_events(sim, transactions_override=txns, on_event=_on_event)

    if not latencies_ns:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    arr_ms = np.asarray(latencies_ns, dtype=np.float64) / 1e6
    return {
        "count": int(arr_ms.size),
        "mean_ms": float(arr_ms.mean()),
        "p50_ms": float(np.quantile(arr_ms, 0.50)),
        "p95_ms": float(np.quantile(arr_ms, 0.95)),
        "p99_ms": float(np.quantile(arr_ms, 0.99)),
        "max_ms": float(arr_ms.max()),
    }


def _compute_paired_diffs(
    policy_results: List[Dict[str, object]],
    cost_multipliers: Sequence[float],
    baseline_name: str = "tuned_ff<=0.5%",
) -> List[Dict[str, object]]:
    diffs: List[Dict[str, object]] = []
    for mult in cost_multipliers:
        base = next(
            r for r in policy_results if r["cost_multiplier"] == mult and r["policy"] == baseline_name
        )
        for r in policy_results:
            if r["cost_multiplier"] != mult or r["policy"] == baseline_name:
                continue
            d_net = [a - b for a, b in zip(r["per_seed_net_total"], base["per_seed_net_total"])]  # type: ignore[arg-type]
            d_at = [a - b for a, b in zip(r["per_seed_net_at_freeze"], base["per_seed_net_at_freeze"])]  # type: ignore[arg-type]
            d_rec = [a - b for a, b in zip(r["per_seed_recovery_rate"], base["per_seed_recovery_rate"])]  # type: ignore[arg-type]
            d_ff = [a - b for a, b in zip(r["per_seed_ff_rate"], base["per_seed_ff_rate"])]  # type: ignore[arg-type]
            diffs.append(
                {
                    "cost_multiplier": float(mult),
                    "policy": r["policy"],
                    "baseline": baseline_name,
                    "net_total_diff_ci95": _mean_ci95(d_net),
                    "net_at_freeze_diff_ci95": _mean_ci95(d_at),
                    "recovery_rate_diff_ci95": _mean_ci95(d_rec),
                    "ff_rate_diff_ci95": _mean_ci95(d_ff),
                }
            )
    return diffs


def run_benchmark(
    config: SimulatorConfig,
    bundle: PolicyBundle,
    detector: DetectorProtocol,
    variant_detectors: Optional[Mapping[VariantName, DetectorProtocol]] = None,
    seeds: Optional[Sequence[int]] = None,
    window_days: Optional[Tuple[float, float]] = None,
    measure_latency: bool = True,
) -> Dict[str, object]:
    """Evaluate frozen bundle policies on unseen seeds (zero retuning)."""
    eval_seeds = [int(s) for s in (seeds if seeds is not None else config.splits.test_seeds)]
    eval_window = window_days if window_days is not None else config.splits.test_window_days
    sims: List[SimulationResult] = [generate_simulation(config, seed=s) for s in eval_seeds]

    def _replay_all(policy_factory: Callable[[SimulationResult], PolicyProtocol], mult: float):
        return [
            run_single_seed_replay(
                sim=sim,
                detector=detector,
                policy=policy_factory(sim),
                variant=bundle.variant,
                false_freeze_cost_by_type=config.costs.false_freeze_cost,
                cost_multiplier=mult,
                review_cost=config.costs.review_cost,
                window_days=eval_window,
                sim_start_time=config.sim_start_time,
            )
            for sim in sims
        ]

    # C-independent replays run once
    fixed_rows_1x = _replay_all(
        lambda _s: FixedThresholdPolicy(0.9, config.costs.false_freeze_cost, 1.0), 1.0
    )
    oracle_rows_1x = _replay_all(
        lambda s: OraclePolicy(
            mule_account_ids=set(s.labels.loc[s.labels["is_mule"], "account_id"].astype(str)),
            stolen_txn_ids=set(
                s.txn_provenance.loc[s.txn_provenance["is_stolen"], "txn_id"].astype(str)
            ),
            false_freeze_cost_by_type=config.costs.false_freeze_cost,
            cost_multiplier=1.0,
        ),
        1.0,
    )

    policy_results: List[Dict[str, object]] = []
    per_seed_records: List[Dict[str, object]] = []

    def _record(label: str, mult: float, rows, thr: Optional[float] = None, never: bool = False):
        recs = _to_per_seed_records(eval_seeds, label, mult, rows, thr, never)
        per_seed_records.extend(recs)
        policy_results.append(_summarize_policy(label, mult, rows, recs, thr, never))

    for mult in config.costs.sensitivity_multipliers:
        key = f"{mult:.1f}x"
        if key not in bundle.tuned_by_cost_multiplier:
            raise KeyError(f"Cost multiplier {key!r} missing from policy bundle")
        if key not in bundle.tuned_ff_le_005_by_cost_multiplier:
            raise KeyError(f"Cost multiplier {key!r} missing from tuned_ff_le_005_by_cost_multiplier")
        t_entry = bundle.tuned_by_cost_multiplier[key]
        tf_entry = bundle.tuned_ff_le_005_by_cost_multiplier[key]

        _record("fixed_p>0.9", mult, _scale_cost(fixed_rows_1x, mult), thr=0.9)
        t_rows = _replay_all(
            lambda _s, e=t_entry, m=mult: TunedThresholdPolicy(
                e.threshold, e.never_freeze, config.costs.false_freeze_cost, m
            ),
            mult,
        )
        _record("tuned_thr", mult, t_rows, t_entry.threshold, t_entry.never_freeze)
        tf_rows = _replay_all(
            lambda _s, e=tf_entry, m=mult: TunedThresholdPolicy(
                e.threshold, e.never_freeze, config.costs.false_freeze_cost, m
            ),
            mult,
        )
        _record("tuned_ff<=0.5%", mult, tf_rows, tf_entry.threshold, tf_entry.never_freeze)
        ev_rows = _replay_all(
            lambda _s, m=mult: EVPolicy(config.costs.false_freeze_cost, m, config.costs.review_cost),
            mult,
        )
        _record("ev_rule", mult, ev_rows)
        evr_rows = _replay_all(
            lambda _s, m=mult: EVRecentInflowPolicy(
                config.costs.false_freeze_cost, m, config.costs.review_cost
            ),
            mult,
        )
        _record("ev_recent_inflow", mult, evr_rows)
        _record("oracle_upper_bound", mult, _scale_cost(oracle_rows_1x, mult))

    paired_diffs = _compute_paired_diffs(
        policy_results, config.costs.sensitivity_multipliers, baseline_name="tuned_ff<=0.5%"
    )

    r_tf_1x = next(r for r in policy_results if r["cost_multiplier"] == 1.0 and r["policy"] == "tuned_ff<=0.5%")
    r_evr_1x = next(r for r in policy_results if r["cost_multiplier"] == 1.0 and r["policy"] == "ev_recent_inflow")
    pair_1x = next(
        d for d in paired_diffs if d["cost_multiplier"] == 1.0 and d["policy"] == "ev_recent_inflow"
    )
    headline = {
        "cost_multiplier": 1.0,
        "primary_metric": "net_total",
        "false_freeze_target": FALSE_FREEZE_TARGET,
        "tuned_ff_le_005": r_tf_1x,
        "ev_recent_inflow": r_evr_1x,
        "ev_recent_minus_tuned_ff005_per_seed_ci95": pair_1x["net_total_diff_ci95"],
    }

    detector_metrics: Dict[str, Dict[str, object]] = {}
    if variant_detectors:
        for var_name, var_det in variant_detectors.items():
            if not var_det.is_available:
                continue
            sp = build_labeled_split(config, eval_seeds, eval_window, var_name)
            p_raw = var_det.predict_raw_proba(sp.X)  # type: ignore[attr-defined]
            p_cal = var_det.predict_proba(sp.X)  # type: ignore[attr-defined]
            detector_metrics[var_name] = evaluate_predictions(
                sp, p_raw, p_cal, cal_is_in_sample=False
            )

    latency = (
        _measure_decision_latency(config, sims, eval_window, detector, bundle.variant)
        if measure_latency
        else {}
    )

    return {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_hash": compute_config_hash(config),
        "model_version": detector.model_version,
        "bundle_frozen_at_utc": bundle.frozen_at_utc,
        "seeds": eval_seeds,
        "window_days": list(eval_window),
        "false_freeze_target": FALSE_FREEZE_TARGET,
        "headline": headline,
        "policy_results": policy_results,
        "paired_diffs_vs_tuned_ff005": paired_diffs,
        "detector_metrics": detector_metrics,
        "decision_latency_ms": latency,
        "per_seed_records": per_seed_records,
    }


def _save_per_seed_csv(records: Sequence[Mapping[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    fieldnames = list(records[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _log_to_mlflow(
    report: Dict[str, object],
    config_path: Path,
    bundle_path: Path,
    csv_path: Path,
    json_path: Path,
    tracking_uri: str = "sqlite:///mlruns/mlflow.db",
    experiment_name: str = "freeze-or-watch-v1",
) -> Optional[str]:
    try:
        import mlflow
    except ImportError:
        return None
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=f"v1_test_{report['config_hash']}") as run:
        mlflow.log_params(
            {
                "config_hash": report["config_hash"],
                "model_version": report["model_version"],
                "bundle_frozen_at_utc": report["bundle_frozen_at_utc"],
                "n_seeds": len(report["seeds"]),  # type: ignore[arg-type]
                "window_days": str(report["window_days"]),
                "false_freeze_target": report["false_freeze_target"],
            }
        )
        hl = report["headline"]  # type: ignore[assignment]
        for key in ("tuned_ff_le_005", "ev_recent_inflow"):
            r = hl[key]
            mlflow.log_metrics(
                {
                    f"headline_{key}_net_total_sum": float(r["net_total_sum"]),
                    f"headline_{key}_net_total_mean": float(r["net_total_per_seed_ci95"]["mean"]),
                    f"headline_{key}_net_at_freeze_mean": float(r["net_at_freeze_per_seed_ci95"]["mean"]),
                    f"headline_{key}_ff_rate": float(r["false_freeze_rate"]),
                }
            )
        for r in report["policy_results"]:  # type: ignore[union-attr]
            tag = f"c{r['cost_multiplier']:.1f}x_{r['policy']}".replace("<=", "le").replace(">", "gt").replace("%", "pct")
            mlflow.log_metrics(
                {
                    f"{tag}_net_total_mean": float(r["net_total_per_seed_ci95"]["mean"]),
                    f"{tag}_net_at_freeze_mean": float(r["net_at_freeze_per_seed_ci95"]["mean"]),
                    f"{tag}_recovery_mean": float(r["recovery_rate_per_seed_ci95"]["mean"]),
                    f"{tag}_ff_rate": float(r["false_freeze_rate"]),
                }
            )
        for var_name, dm in report["detector_metrics"].items():  # type: ignore[union-attr]
            mlflow.log_metrics(
                {
                    f"det_{var_name}_pr_auc_decision_raw": float(dm["pr_auc_decision_raw"]),
                    f"det_{var_name}_pr_auc_decision_cal": float(dm["pr_auc_decision_cal"]),
                    f"det_{var_name}_pr_auc_acct_raw": float(dm["pr_auc_account_raw_max"]),
                    f"det_{var_name}_pr_auc_acct_cal": float(dm["pr_auc_account_cal_max"]),
                    f"det_{var_name}_brier_raw": float(dm["brier_raw"]),
                    f"det_{var_name}_brier_cal": float(dm["brier_cal"]),
                }
            )
        lat = report.get("decision_latency_ms") or {}
        if lat.get("count", 0):
            mlflow.log_metrics(
                {
                    "decision_latency_p50_ms": float(lat["p50_ms"]),
                    "decision_latency_p95_ms": float(lat["p95_ms"]),
                    "decision_latency_p99_ms": float(lat["p99_ms"]),
                    "decision_latency_max_ms": float(lat["max_ms"]),
                }
            )
        for art_path in (config_path, bundle_path, csv_path, json_path):
            if art_path.is_file():
                mlflow.log_artifact(str(art_path))
        return run.info.run_id


def _print_report(report: Dict[str, object]) -> None:
    print(
        f"Benchmark: config_hash={report['config_hash']}, model={report['model_version']}, "
        f"n_seeds={len(report['seeds'])}, window={report['window_days']}"  # type: ignore[arg-type]
    )
    hl = report["headline"]  # type: ignore[assignment]
    tf = hl["tuned_ff_le_005"]
    evr = hl["ev_recent_inflow"]
    diff_ci = hl["ev_recent_minus_tuned_ff005_per_seed_ci95"]

    print("\n=== HEADLINE (C = 1.0x, primary = net_total, ff target <= 0.5%) ===")
    for name, r in [("tuned_ff<=0.5%", tf), ("ev_recent_inflow", evr)]:
        n_ci = r["net_total_per_seed_ci95"]
        na_ci = r["net_at_freeze_per_seed_ci95"]
        print(
            f"  {name:18s} | net_total mean/seed={n_ci['mean']:8.2f} [{n_ci['ci95_low']:8.2f}, {n_ci['ci95_high']:8.2f}] "
            f"(sum={r['net_total_sum']:10.2f}) | net_at_freeze mean/seed={na_ci['mean']:8.2f} "
            f"[{na_ci['ci95_low']:8.2f}, {na_ci['ci95_high']:8.2f}] | "
            f"ff_rate={r['false_freeze_rate']:.3%} [{r['ff_target_status']} <=0.5%]"
        )
    print(
        f"  Paired diff (ev_recent_inflow - tuned_ff<=0.5%): "
        f"mean={diff_ci['mean']:+.2f}, 95% CI [{diff_ci['ci95_low']:+.2f}, {diff_ci['ci95_high']:+.2f}]"
    )

    print("\n=== POLICY MEANS & 95% CI PER SEED (all C multipliers) ===")
    for r in report["policy_results"]:  # type: ignore[union-attr]
        lbl = f"{r['policy']}({r['threshold']:.2f})" if r["threshold"] is not None else str(r["policy"])
        nt = r["net_total_per_seed_ci95"]
        na = r["net_at_freeze_per_seed_ci95"]
        rc = r["recovery_rate_per_seed_ci95"]
        ff = r["ff_rate_per_seed_ci95"]
        print(
            f"{r['cost_multiplier']:4.1f}x | {lbl:20s} | "
            f"net={nt['mean']:8.1f}[{nt['ci95_low']:8.1f},{nt['ci95_high']:8.1f}] | "
            f"at={na['mean']:8.1f}[{na['ci95_low']:8.1f},{na['ci95_high']:8.1f}] | "
            f"rec={rc['mean']:5.1%}[{rc['ci95_low']:5.1%},{rc['ci95_high']:5.1%}] | "
            f"ff={ff['mean']:6.3%}[{ff['ci95_low']:6.3%},{ff['ci95_high']:6.3%}] {r['ff_target_status']}"
        )

    print("\n=== PAIRED PER-SEED DIFFS VS tuned_ff<=0.5% (mean [95% CI]) ===")
    for d in report["paired_diffs_vs_tuned_ff005"]:  # type: ignore[union-attr]
        nt = d["net_total_diff_ci95"]
        na = d["net_at_freeze_diff_ci95"]
        rc = d["recovery_rate_diff_ci95"]
        ff = d["ff_rate_diff_ci95"]
        print(
            f"{d['cost_multiplier']:4.1f}x | {d['policy']:18s} | "
            f"d_net={nt['mean']:+8.1f}[{nt['ci95_low']:+8.1f},{nt['ci95_high']:+8.1f}] | "
            f"d_at={na['mean']:+8.1f}[{na['ci95_low']:+8.1f},{na['ci95_high']:+8.1f}] | "
            f"d_rec={rc['mean']:+6.2%} | d_ff={ff['mean']:+7.3%}"
        )

    print("\n=== DETECTOR VARIANTS ON TEST SEEDS (OUT-OF-SAMPLE) ===")
    for var_name, dm in report["detector_metrics"].items():  # type: ignore[union-attr]
        print(
            f"  {var_name:10s} | rows={dm['rows']}, pos={dm['positives']} ({dm['positive_rate']:.3%}) | "
            f"PR-AUC dec raw={dm['pr_auc_decision_raw']:.4f} cal={dm['pr_auc_decision_cal']:.4f} | "
            f"acct(max) raw={dm['pr_auc_account_raw_max']:.4f} cal={dm['pr_auc_account_cal_max']:.4f} | "
            f"Brier {dm['brier_raw']:.6f}->{dm['brier_cal']:.6f}"
        )

    lat = report.get("decision_latency_ms") or {}
    if lat.get("count", 0):
        print(
            f"\n=== DECISION LATENCY (n={lat['count']} decisions, end-to-end) ===\n"
            f"  mean={lat['mean_ms']:.3f} ms | p50={lat['p50_ms']:.3f} ms | "
            f"p95={lat['p95_ms']:.3f} ms | p99={lat['p99_ms']:.3f} ms | max={lat['max_ms']:.3f} ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen v1 benchmark on unseen test seeds.")
    parser.add_argument("--config", default="configs/v1_default.yaml")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--models-dir", default="data/models")
    parser.add_argument("--out-json", default="results/v1_benchmark_summary.json")
    parser.add_argument("--out-csv", default="results/v1_per_seed_results.csv")
    parser.add_argument("--mlflow-uri", default="sqlite:///mlruns/mlflow.db")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument(
        "--train-if-missing",
        action="store_true",
        help="Train/calibrate models from train/cal seeds if artifacts are missing (clean clone).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg_hash = compute_config_hash(cfg)
    models_dir = Path(args.models_dir)

    if args.train_if_missing and not (models_dir / "full" / "bundle.pkl").is_file():
        from models.dataset import train_and_calibrate_variant

        for v in ("full", "no_graph", "txn_only"):
            det, tr_sp, _, cal_m = train_and_calibrate_variant(cfg, v)  # type: ignore[arg-type]
            det.save(
                models_dir / v,
                extra_metadata={
                    "train_seeds": list(cfg.splits.train_seeds),
                    "cal_seeds": list(cfg.splits.cal_seeds),
                    "train_rows": int(len(tr_sp.y)),
                    "cal_metrics": cal_m,
                },
            )

    det_full = load_detector(models_dir / "full")
    if not det_full.is_available:
        raise RuntimeError(f"Primary detector unavailable at {models_dir}/full")

    bundle = load_policy_bundle(
        args.bundle,
        expected_config_hash=cfg_hash,
        expected_model_version=det_full.model_version,
    )
    variant_dets: Dict[VariantName, DetectorProtocol] = {"full": det_full}
    for v in ("no_graph", "txn_only"):
        vd = load_detector(models_dir / v)
        if vd.is_available:
            variant_dets[v] = vd  # type: ignore[index]

    report = run_benchmark(cfg, bundle, det_full, variant_detectors=variant_dets)

    csv_path = Path(args.out_csv)
    json_path = Path(args.out_json)
    _save_per_seed_csv(report["per_seed_records"], csv_path)  # type: ignore[arg-type]

    summary_payload = {k: v for k, v in report.items() if k != "per_seed_records"}
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    _print_report(report)
    print(f"\nSaved summary JSON to {json_path}")
    print(f"Saved raw per-seed CSV to {csv_path}")

    if not args.no_mlflow:
        run_id = _log_to_mlflow(
            report=report,
            config_path=Path(args.config),
            bundle_path=Path(args.bundle),
            csv_path=csv_path,
            json_path=json_path,
            tracking_uri=args.mlflow_uri,
        )
        print(f"Logged to MLflow: uri={args.mlflow_uri}, run_id={run_id}")


if __name__ == "__main__":
    main()
