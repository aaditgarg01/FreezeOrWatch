"""CLI: tune per-C thresholds (incl. ff<=0.5% cap) & compare v1 policies on cal seeds."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

from models.detector import VariantName, load_detector
from policy.policies import (
    EVPolicy,
    EVRecentInflowPolicy,
    FixedThresholdPolicy,
    OraclePolicy,
    TunedThresholdPolicy,
)
from policy.replay import (
    _aggregate_seed_metrics,
    evaluate_threshold_grid_on_cal,
    run_single_seed_replay,
    save_tuned_threshold,
    select_threshold_from_grid,
)
from simulator.config import compute_config_hash, load_config
from simulator.generator import generate_simulation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune per-C thresholds and evaluate v1 policies on calibration seeds."
    )
    parser.add_argument("--config", default="configs/v1_default.yaml")
    parser.add_argument("--variant", default="full", choices=["full", "no_graph", "txn_only"])
    parser.add_argument("--model-dir", default="data/models/full")
    parser.add_argument("--out-dir", default="data/policies/full")
    args = parser.parse_args()

    cfg = load_config(args.config)
    variant: VariantName = args.variant  # type: ignore[assignment]
    detector = load_detector(args.model_dir)
    if not detector.is_available:
        raise RuntimeError(f"Detector unavailable at {args.model_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-generate ONLY calibration seeds (test seeds 300-319 NEVER touched)
    cal_sims = [generate_simulation(cfg, seed=int(s)) for s in cfg.splits.cal_seeds]

    print(
        f"Running threshold grid once via full replay on cal_seeds={cfg.splits.cal_seeds}, "
        f"window={cfg.splits.cal_window_days}, variant={variant}"
    )
    grid_rows = evaluate_threshold_grid_on_cal(
        config=cfg,
        detector=detector,
        variant=variant,
        cal_sims=cal_sims,
    )

    # Pre-run C-independent policies once (oracle, fixed p>0.9) to save runtime
    fixed_rows_1x = [
        run_single_seed_replay(
            sim=sim,
            detector=detector,
            policy=FixedThresholdPolicy(0.9, cfg.costs.false_freeze_cost, 1.0),
            variant=variant,
            false_freeze_cost_by_type=cfg.costs.false_freeze_cost,
            cost_multiplier=1.0,
            review_cost=cfg.costs.review_cost,
            window_days=cfg.splits.cal_window_days,
            sim_start_time=cfg.sim_start_time,
        )
        for sim in cal_sims
    ]
    oracle_rows_1x = [
        run_single_seed_replay(
            sim=sim,
            detector=detector,
            policy=OraclePolicy(
                mule_account_ids=set(sim.labels.loc[sim.labels["is_mule"], "account_id"].astype(str)),
                stolen_txn_ids=set(sim.txn_provenance.loc[sim.txn_provenance["is_stolen"], "txn_id"].astype(str)),
                false_freeze_cost_by_type=cfg.costs.false_freeze_cost,
                cost_multiplier=1.0,
            ),
            variant=variant,
            false_freeze_cost_by_type=cfg.costs.false_freeze_cost,
            cost_multiplier=1.0,
            review_cost=cfg.costs.review_cost,
            window_days=cfg.splits.cal_window_days,
            sim_start_time=cfg.sim_start_time,
        )
        for sim in cal_sims
    ]

    bundle: Dict[str, object] = {
        "frozen_before_test_seeds": True,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "variant": variant,
        "model_version": detector.model_version,
        "config_hash": compute_config_hash(cfg),
        "cal_seeds": list(cfg.splits.cal_seeds),
        "cal_window_days": list(cfg.splits.cal_window_days),
        "tuned_by_cost_multiplier": {},
        "tuned_ff_le_005_by_cost_multiplier": {},
        "in_sample_note": (
            "All calibration-seed metrics are IN-SAMPLE. "
            "ev_recent_inflow was added after seeing initial calibration results for ev_rule."
        ),
    }

    print("\nCalibration-seed policy comparison (IN-SAMPLE; test seeds 300-319 untouched):")
    print("Primary = net_value (incl. post-freeze inflow); Secondary = net_at_freeze (at freeze time only).")
    header = (
        f"{'C':>5s} | {'policy':26s} | {'net_total':>10s} | {'net_at_frz':>10s} | "
        f"{'held_tot':>9s} | {'held_at':>9s} | {'held_aft':>9s} | {'ff':>3s} | {'ff_rate':>7s} | {'frz':>3s} | {'mules':>5s}"
    )
    print(header)
    print("-" * len(header))

    def _print_row(mult: float, label: str, res) -> None:
        print(
            f"{mult:4.1f}x | {label:26s} | {res.net_value:10.2f} | {res.net_value_at_freeze:10.2f} | "
            f"{res.stolen_held_total:9.2f} | {res.stolen_held_at_freeze:9.2f} | {res.stolen_held_after_freeze:9.2f} | "
            f"{res.false_freezes:3d} | {res.false_freeze_rate:6.3%} | {res.accounts_frozen:3d} | "
            f"{res.mules_frozen:2d}/{res.total_mules:<2d}"
        )

    def _scale_rows(rows_1x, mult: float):
        out = []
        for r in rows_1x:
            nr = dict(r)
            nr["false_freeze_cost_total"] = float(r["false_freeze_cost_total"]) * mult
            out.append(nr)
        return out

    for mult in cfg.costs.sensitivity_multipliers:
        key = f"{mult:.1f}x"
        tuned = select_threshold_from_grid(cfg, detector, variant, grid_rows, cost_multiplier=mult)
        tuned_ff = select_threshold_from_grid(
            cfg, detector, variant, grid_rows, cost_multiplier=mult, max_false_freeze_rate=0.005
        )
        save_tuned_threshold(tuned, out_dir / f"tuned_threshold_c{key}.json")
        save_tuned_threshold(tuned_ff, out_dir / f"tuned_threshold_ff005_c{key}.json")
        bundle["tuned_by_cost_multiplier"][key] = {  # type: ignore[index]
            "threshold": tuned.threshold,
            "never_freeze": tuned.never_freeze,
            "cal_net_value_in_sample": tuned.cal_net_value_in_sample,
            "cal_net_value_at_freeze_in_sample": tuned.cal_net_value_at_freeze_in_sample,
            "cal_false_freeze_rate_in_sample": tuned.cal_false_freeze_rate_in_sample,
        }
        bundle["tuned_ff_le_005_by_cost_multiplier"][key] = {  # type: ignore[index]
            "threshold": tuned_ff.threshold,
            "never_freeze": tuned_ff.never_freeze,
            "cal_net_value_in_sample": tuned_ff.cal_net_value_in_sample,
            "cal_net_value_at_freeze_in_sample": tuned_ff.cal_net_value_at_freeze_in_sample,
            "cal_false_freeze_rate_in_sample": tuned_ff.cal_false_freeze_rate_in_sample,
        }

        # 1. Fixed p > 0.9
        res_fixed = _aggregate_seed_metrics("fixed_p>0.9", mult, _scale_rows(fixed_rows_1x, mult))
        _print_row(mult, "fixed_p>0.9", res_fixed)

        # 2. Per-C tuned threshold (full replay)
        t_lbl = "tuned_thr(never)" if tuned.never_freeze else f"tuned_thr({tuned.threshold:.2f})"
        t_pol = TunedThresholdPolicy(tuned.threshold, tuned.never_freeze, cfg.costs.false_freeze_cost, mult)
        t_rows = [
            run_single_seed_replay(
                sim, detector, t_pol, variant, cfg.costs.false_freeze_cost, mult,
                cfg.costs.review_cost, cfg.splits.cal_window_days, cfg.sim_start_time,
            )
            for sim in cal_sims
        ]
        _print_row(mult, t_lbl, _aggregate_seed_metrics(t_lbl, mult, t_rows))

        # 3. Per-C tuned threshold with ff_rate <= 0.5%
        tf_lbl = (
            "tuned_ff<=0.5%(never)"
            if tuned_ff.never_freeze
            else f"tuned_ff<=0.5%({tuned_ff.threshold:.2f})"
        )
        tf_pol = TunedThresholdPolicy(tuned_ff.threshold, tuned_ff.never_freeze, cfg.costs.false_freeze_cost, mult)
        tf_rows = [
            run_single_seed_replay(
                sim, detector, tf_pol, variant, cfg.costs.false_freeze_cost, mult,
                cfg.costs.review_cost, cfg.splits.cal_window_days, cfg.sim_start_time,
            )
            for sim in cal_sims
        ]
        _print_row(mult, tf_lbl, _aggregate_seed_metrics(tf_lbl, mult, tf_rows))

        # 4. ev_rule (B = balance)
        ev_pol = EVPolicy(cfg.costs.false_freeze_cost, mult, cfg.costs.review_cost)
        ev_rows = [
            run_single_seed_replay(
                sim, detector, ev_pol, variant, cfg.costs.false_freeze_cost, mult,
                cfg.costs.review_cost, cfg.splits.cal_window_days, cfg.sim_start_time,
            )
            for sim in cal_sims
        ]
        _print_row(mult, "ev_rule", _aggregate_seed_metrics("ev_rule", mult, ev_rows))

        # 5. ev_recent_inflow (B = min(balance, in_sum_24h))
        evr_pol = EVRecentInflowPolicy(cfg.costs.false_freeze_cost, mult, cfg.costs.review_cost)
        evr_rows = [
            run_single_seed_replay(
                sim, detector, evr_pol, variant, cfg.costs.false_freeze_cost, mult,
                cfg.costs.review_cost, cfg.splits.cal_window_days, cfg.sim_start_time,
            )
            for sim in cal_sims
        ]
        _print_row(mult, "ev_recent_inflow", _aggregate_seed_metrics("ev_recent_inflow", mult, evr_rows))

        # 6. oracle_upper_bound
        res_orc = _aggregate_seed_metrics("oracle_upper_bound", mult, _scale_rows(oracle_rows_1x, mult))
        _print_row(mult, "oracle_upper_bound", res_orc)

    bundle_path = out_dir / "policy_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"\nSaved frozen policy bundle to {bundle_path}")


if __name__ == "__main__":
    main()
