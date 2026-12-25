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
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from models.dataset import build_labeled_split, evaluate_predictions
from models.detector import DetectorProtocol, VariantName, load_detector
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

DEFAULT_BUNDLE_PATH = Path("configs/policy_bundle_v1.json")
FALSE_FREEZE_TARGET = 0.005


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
    # 95% two-sided normal-approx CI (for n=20, t_{0.975,19}=2.093; use exact table for small n)
    t_crit = 2.093 if n == 20 else 1.96
    half = t_crit * std / math.sqrt(n)
    return {"mean": mean, "std": std, "ci95_low": mean - half, "ci95_high": mean + half}


def _summarize_policy(
    label: str,
    cost_multiplier: float,
    seed_rows: List[Dict[str, float]],
    threshold_used: Optional[float] = None,
    never_freeze_used: bool = False,
) -> Dict[str, object]:
    agg = _aggregate_seed_metrics(label, cost_multiplier, seed_rows)
    per_seed_net = [
        (r["stolen_held_at_freeze"] + r["stolen_held_after_freeze"])
        - r["false_freeze_cost_total"]
        - r["review_cost_total"]
        for r in seed_rows
    ]
    per_seed_net_at = [
        r["stolen_held_at_freeze"] - r["false_freeze_cost_total"] - r["review_cost_total"]
        for r in seed_rows
    ]
    per_seed_ff_rate = [
        (r["false_freezes"] / r["total_legit"]) if r["total_legit"] > 0 else 0.0
        for r in seed_rows
    ]
    per_seed_rec = [
        ((r["stolen_held_at_freeze"] + r["stolen_held_after_freeze"]) / r["total_stolen_received"])
        if r["total_stolen_received"] > 0
        else 0.0
        for r in seed_rows
    ]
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
        "net_total_per_seed_ci95": _mean_ci95(per_seed_net),
        "net_at_freeze_per_seed_ci95": _mean_ci95(per_seed_net_at),
        "ff_rate_per_seed_ci95": _mean_ci95(per_seed_ff_rate),
        "recovery_rate_per_seed_ci95": _mean_ci95(per_seed_rec),
    }


def _scale_cost(rows_1x: List[Dict[str, float]], mult: float) -> List[Dict[str, float]]:
    out = []
    for r in rows_1x:
        nr = dict(r)
        nr["false_freeze_cost_total"] = float(r["false_freeze_cost_total"]) * mult
        out.append(nr)
    return out


def run_benchmark(
    config: SimulatorConfig,
    bundle: PolicyBundle,
    detector: DetectorProtocol,
    variant_detectors: Optional[Mapping[VariantName, DetectorProtocol]] = None,
    seeds: Optional[Sequence[int]] = None,
    window_days: Optional[Tuple[float, float]] = None,
) -> Dict[str, object]:
    """Evaluate frozen bundle policies on unseen seeds (zero retuning)."""
    eval_seeds = list(seeds) if seeds is not None else list(config.splits.test_seeds)
    eval_window = window_days if window_days is not None else config.splits.test_window_days
    sims: List[SimulationResult] = [generate_simulation(config, seed=int(s)) for s in eval_seeds]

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
    for mult in config.costs.sensitivity_multipliers:
        key = f"{mult:.1f}x"
        if key not in bundle.tuned_by_cost_multiplier:
            raise KeyError(f"Cost multiplier {key!r} missing from policy bundle")
        if key not in bundle.tuned_ff_le_005_by_cost_multiplier:
            raise KeyError(f"Cost multiplier {key!r} missing from tuned_ff_le_005_by_cost_multiplier")
        t_entry = bundle.tuned_by_cost_multiplier[key]
        tf_entry = bundle.tuned_ff_le_005_by_cost_multiplier[key]

        policy_results.append(
            _summarize_policy("fixed_p>0.9", mult, _scale_cost(fixed_rows_1x, mult), threshold_used=0.9)
        )
        t_rows = _replay_all(
            lambda _s, e=t_entry, m=mult: TunedThresholdPolicy(
                e.threshold, e.never_freeze, config.costs.false_freeze_cost, m
            ),
            mult,
        )
        policy_results.append(
            _summarize_policy("tuned_thr", mult, t_rows, t_entry.threshold, t_entry.never_freeze)
        )
        tf_rows = _replay_all(
            lambda _s, e=tf_entry, m=mult: TunedThresholdPolicy(
                e.threshold, e.never_freeze, config.costs.false_freeze_cost, m
            ),
            mult,
        )
        policy_results.append(
            _summarize_policy("tuned_ff<=0.5%", mult, tf_rows, tf_entry.threshold, tf_entry.never_freeze)
        )
        ev_rows = _replay_all(
            lambda _s, m=mult: EVPolicy(config.costs.false_freeze_cost, m, config.costs.review_cost),
            mult,
        )
        policy_results.append(_summarize_policy("ev_rule", mult, ev_rows))
        evr_rows = _replay_all(
            lambda _s, m=mult: EVRecentInflowPolicy(
                config.costs.false_freeze_cost, m, config.costs.review_cost
            ),
            mult,
        )
        policy_results.append(_summarize_policy("ev_recent_inflow", mult, evr_rows))
        policy_results.append(
            _summarize_policy("oracle_upper_bound", mult, _scale_cost(oracle_rows_1x, mult))
        )

    # Pre-registered headline (C = 1.0x, net_total, tuned_ff<=0.5% vs ev_recent_inflow)
    r_tf_1x = next(r for r in policy_results if r["cost_multiplier"] == 1.0 and r["policy"] == "tuned_ff<=0.5%")
    r_evr_1x = next(r for r in policy_results if r["cost_multiplier"] == 1.0 and r["policy"] == "ev_recent_inflow")
    paired_diff = [
        a - b
        for a, b in zip(r_evr_1x["per_seed_net_total"], r_tf_1x["per_seed_net_total"])  # type: ignore[arg-type]
    ]
    headline = {
        "cost_multiplier": 1.0,
        "primary_metric": "net_total",
        "false_freeze_target": FALSE_FREEZE_TARGET,
        "tuned_ff_le_005": r_tf_1x,
        "ev_recent_inflow": r_evr_1x,
        "ev_recent_minus_tuned_ff005_per_seed_ci95": _mean_ci95(paired_diff),
    }

    # Optional detector variant ablation metrics (full, no_graph, txn_only) on test seeds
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
        "detector_metrics": detector_metrics,
    }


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
            f"  {name:18s} | net_total sum={r['net_total_sum']:10.2f} "
            f"(mean/seed={n_ci['mean']:8.2f}, 95% CI [{n_ci['ci95_low']:8.2f}, {n_ci['ci95_high']:8.2f}]) | "
            f"net_at_freeze sum={r['net_at_freeze_sum']:10.2f} (mean/seed={na_ci['mean']:8.2f}) | "
            f"ff_rate={r['false_freeze_rate']:.3%} [{r['ff_target_status']} <=0.5% target]"
        )
    print(
        f"  Paired diff (ev_recent_inflow - tuned_ff<=0.5%) per seed: "
        f"mean={diff_ci['mean']:+.2f}, 95% CI [{diff_ci['ci95_low']:+.2f}, {diff_ci['ci95_high']:+.2f}]"
    )

    print("\n=== FULL POLICY TABLE (all C multipliers; pooled across test seeds) ===")
    header = (
        f"{'C':>5s} | {'policy':20s} | {'net_total':>10s} | {'net_at_frz':>10s} | "
        f"{'held_tot':>9s} | {'ff':>4s} | {'ff_rate':>7s} | {'target':>6s} | {'mules':>7s}"
    )
    print(header)
    print("-" * len(header))
    for r in report["policy_results"]:  # type: ignore[union-attr]
        lbl = str(r["policy"])
        if r["threshold"] is not None:
            lbl = f"{lbl}({r['threshold']:.2f})"
        print(
            f"{r['cost_multiplier']:4.1f}x | {lbl:20s} | {r['net_total_sum']:10.2f} | "
            f"{r['net_at_freeze_sum']:10.2f} | {r['stolen_held_total']:9.2f} | "
            f"{r['false_freezes']:4d} | {r['false_freeze_rate']:6.3%} | "
            f"{r['ff_target_status']:>6s} | {r['mules_frozen']:3d}/{r['total_mules']:<3d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen v1 benchmark on unseen test seeds.")
    parser.add_argument("--config", default="configs/v1_default.yaml")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--models-dir", default="data/models")
    parser.add_argument("--out", default="data/eval/v1_benchmark_results.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg_hash = compute_config_hash(cfg)
    det_full = load_detector(Path(args.models_dir) / "full")
    if not det_full.is_available:
        raise RuntimeError(f"Primary detector unavailable at {args.models_dir}/full")

    bundle = load_policy_bundle(
        args.bundle,
        expected_config_hash=cfg_hash,
        expected_model_version=det_full.model_version,
    )
    variant_dets: Dict[VariantName, DetectorProtocol] = {"full": det_full}
    for v in ("no_graph", "txn_only"):
        vd = load_detector(Path(args.models_dir) / v)
        if vd.is_available:
            variant_dets[v] = vd  # type: ignore[index]

    report = run_benchmark(cfg, bundle, det_full, variant_detectors=variant_dets)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Strip large per-seed raw arrays only? Keep them for full reproducibility!
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_report(report)
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
