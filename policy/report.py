"""CLI: tune threshold on cal seeds and report in-sample policy comparison across C."""

from __future__ import annotations

import argparse
from pathlib import Path

from models.detector import VariantName, load_detector
from policy.policies import EVPolicy, FixedThresholdPolicy, OraclePolicy, TunedThresholdPolicy
from policy.replay import (
    _aggregate_seed_metrics,
    run_single_seed_replay,
    save_tuned_threshold,
    tune_threshold_on_cal,
)
from simulator.config import load_config
from simulator.generator import generate_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune threshold & evaluate v1 policies on cal seeds.")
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

    # Pre-generate ONLY calibration seeds (never touch test_seeds 300-319!)
    cal_sims = [generate_simulation(cfg, seed=int(s)) for s in cfg.splits.cal_seeds]

    print(
        f"Tuning threshold on cal_seeds={cfg.splits.cal_seeds}, "
        f"window={cfg.splits.cal_window_days}, C=1.0x, variant={variant}"
    )
    tuned = tune_threshold_on_cal(
        config=cfg,
        detector=detector,
        variant=variant,
        cost_multiplier=1.0,
        cal_sims=cal_sims,
    )
    saved_path = save_tuned_threshold(tuned, Path(args.out_dir) / "tuned_threshold.json")
    print(
        f"Saved tuned threshold to {saved_path}: "
        f"threshold={tuned.threshold}, never_freeze={tuned.never_freeze}, "
        f"cal_net_value(in-sample)={tuned.cal_net_value_in_sample:.2f}"
    )

    print("\nCalibration-seed policy comparison (IN-SAMPLE; test seeds 300-319 untouched):")
    header = (
        f"{'C_mult':>6s} | {'policy':28s} | {'net_value':>11s} | {'stolen_held':>11s} | "
        f"{'held_at':>9s} | {'held_aft':>9s} | {'ff':>3s} | {'ff_rate':>7s} | {'frozen':>6s} | {'mules':>5s}"
    )
    print(header)
    print("-" * len(header))

    for mult in cfg.costs.sensitivity_multipliers:
        policies = [
            ("fixed_p>0.9", lambda _s, m=mult: FixedThresholdPolicy(0.9, cfg.costs.false_freeze_cost, m)),
            (
                "tuned_thr(1x)",
                lambda _s, m=mult: TunedThresholdPolicy(
                    tuned.threshold,
                    never_freeze=tuned.never_freeze,
                    false_freeze_cost_by_type=cfg.costs.false_freeze_cost,
                    cost_multiplier=m,
                ),
            ),
            ("ev_rule", lambda _s, m=mult: EVPolicy(cfg.costs.false_freeze_cost, m, cfg.costs.review_cost)),
            (
                "oracle_upper_bound",
                lambda s, m=mult: OraclePolicy(
                    mule_account_ids=set(s.labels.loc[s.labels["is_mule"], "account_id"].astype(str)),
                    stolen_txn_ids=set(s.txn_provenance.loc[s.txn_provenance["is_stolen"], "txn_id"].astype(str)),
                    false_freeze_cost_by_type=cfg.costs.false_freeze_cost,
                    cost_multiplier=m,
                ),
            ),
        ]
        for label, factory in policies:
            rows = [
                run_single_seed_replay(
                    sim=sim,
                    detector=detector,
                    policy=factory(sim),
                    variant=variant,
                    false_freeze_cost_by_type=cfg.costs.false_freeze_cost,
                    cost_multiplier=mult,
                    review_cost=cfg.costs.review_cost,
                    window_days=cfg.splits.cal_window_days,
                    sim_start_time=cfg.sim_start_time,
                )
                for sim in cal_sims
            ]
            res = _aggregate_seed_metrics(label, mult, rows)
            print(
                f"{mult:5.1f}x | {label:28s} | {res.net_value:11.2f} | {res.stolen_held_total:11.2f} | "
                f"{res.stolen_held_at_freeze:9.2f} | {res.stolen_held_after_freeze:9.2f} | "
                f"{res.false_freezes:3d} | {res.false_freeze_rate:6.3%} | {res.accounts_frozen:6d} | "
                f"{res.mules_frozen:2d}/{res.total_mules:<2d}"
            )


if __name__ == "__main__":
    main()
