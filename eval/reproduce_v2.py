"""Reproduce or verify the frozen v2 Gate 2 benchmark (`configs/policy_bundle_v2.json`).

Safety:
- `--verify-only` checks `config_hash`, all frozen model SHA-256 hashes, and
  recomputes Gate 2 headline stats strictly from `results/v2_per_seed_results.csv`
  without rerunning test seeds or overwriting saved files.
- Full replay writes into `--out-dir` (default: `/tmp/freeze_or_watch_v2_repro`)
  so committed `results/v2_*` are never overwritten unless explicitly requested.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from models.dataset import build_labeled_split, evaluate_predictions
from models.detector import load_detector
from policy.policies import TunedThresholdPolicy
from policy.replay import run_single_seed_replay
from simulator.config import compute_config_hash, load_config
from simulator.generator import generate_simulation
from simulator.runner import replay_events

_T_CRIT_DF19 = 2.093


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ci95(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if n > 1 else 0.0
    t_crit = _T_CRIT_DF19 if n == 20 else 1.96
    h = t_crit * s / math.sqrt(n)
    return {"mean": m, "ci95_low": m - h, "ci95_high": m + h}


def _verify_bundle_and_models(config_path: Path, bundle_path: Path) -> Dict[str, object]:
    cfg = load_config(config_path)
    cfg_hash = compute_config_hash(cfg)
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle["config_hash"] != cfg_hash:
        raise ValueError(f"config_hash mismatch: bundle={bundle['config_hash']} != {cfg_hash}")
    for key in ("lc_5", "lc_40"):
        spec = bundle["models"][key]
        p = Path(spec["model_dir"]) / "bundle.pkl"
        if not p.is_file():
            raise FileNotFoundError(f"Missing model bundle: {p}")
        got = _sha256(p)
        if got != spec["bundle_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {key}: {got} != {spec['bundle_sha256']}")
    ctx = bundle["v1_context_only"]
    ctx_p = Path(ctx["model_dir"]) / "bundle.pkl"
    if not ctx_p.is_file():
        raise FileNotFoundError(f"Missing context model bundle: {ctx_p}")
    got_ctx = _sha256(ctx_p)
    if got_ctx != ctx["bundle_sha256"]:
        raise ValueError(f"SHA-256 mismatch for v1_context: {got_ctx} != {ctx['bundle_sha256']}")
    return bundle


def _verify_from_csv(csv_path: Path, ff_limit: float) -> None:
    rows_by_model: Dict[str, List[Dict[str, str]]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows_by_model.setdefault(row["model"], []).append(row)

    for m in ("lc_5", "lc_40", "v1_context"):
        recs = sorted(rows_by_model[m], key=lambda r: int(r["seed"]))
        at = [float(r["net_at_freeze"]) for r in recs]
        tot = [float(r["net_total"]) for r in recs]
        ff = sum(int(r["false_freezes"]) for r in recs)
        leg = sum(int(r["total_legit"]) for r in recs)
        ff_rate = ff / leg
        mules = sum(int(r["active_mules_frozen"]) for r in recs)
        tot_mules = sum(int(r["total_active_mules"]) for r in recs)
        at_ci = _ci95(at)
        tot_ci = _ci95(tot)
        print(
            f"{m:10s} | net_at=${at_ci['mean']:9.2f} [{at_ci['ci95_low']:8.2f}, {at_ci['ci95_high']:9.2f}] | "
            f"net_tot=${tot_ci['mean']:9.2f} | ff={ff_rate:.3%} ({ff}/{leg}) "
            f"[{'PASS' if ff_rate <= ff_limit else 'FAIL'}] | mules={mules}/{tot_mules}"
        )

    r40 = sorted(rows_by_model["lc_40"], key=lambda r: int(r["seed"]))
    r5 = sorted(rows_by_model["lc_5"], key=lambda r: int(r["seed"]))
    d_at = _ci95([float(a["net_at_freeze"]) - float(b["net_at_freeze"]) for a, b in zip(r40, r5)])
    ff40 = sum(int(r["false_freezes"]) for r in r40) / sum(int(r["total_legit"]) for r in r40)
    ok = d_at["ci95_low"] > 0.0 and ff40 <= ff_limit
    print(
        f"Paired (lc_40 - lc_5) net_at_freeze: ${d_at['mean']:+.2f} "
        f"[${d_at['ci95_low']:+.2f}, ${d_at['ci95_high']:+.2f}] -> {'PASS' if ok else 'FAIL'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or reproduce v2 Gate 2 benchmark.")
    parser.add_argument("--config", default="configs/v1_default.yaml")
    parser.add_argument("--bundle", default="configs/policy_bundle_v2.json")
    parser.add_argument("--results-csv", default="results/v2_per_seed_results.csv")
    parser.add_argument("--out-dir", default="/tmp/freeze_or_watch_v2_repro")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify hashes & recompute summary from saved CSV without rerunning test seeds.",
    )
    args = parser.parse_args()

    bundle = _verify_bundle_and_models(Path(args.config), Path(args.bundle))
    print(f"Verified config_hash={bundle['config_hash']} and all 3 model SHA-256 hashes.")

    if args.verify_only:
        _verify_from_csv(Path(args.results_csv), float(bundle["test_ff_limit"]))
        return

    import pandas as pd

    cfg = load_config(args.config)
    seeds = [int(s) for s in bundle["test_seeds"]]
    win = (float(bundle["window_days"][0]), float(bundle["window_days"][1]))
    base_ts = pd.Timestamp(cfg.sim_start_time)
    win_start = base_ts + pd.Timedelta(days=win[0])
    win_end = base_ts + pd.Timedelta(days=win[1])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sims = [generate_simulation(cfg, seed=s) for s in seeds]
    active_mules: Dict[int, set[str]] = {}
    for sim in sims:
        prov_stolen = set(sim.txn_provenance.loc[sim.txn_provenance["is_stolen"], "txn_id"].astype(str))
        mule_set = set(sim.labels.loc[sim.labels["is_mule"], "account_id"].astype(str))
        internal_set = set(sim.accounts["account_id"].astype(str))
        sc = {aid: 0 for aid in internal_set}
        am: set[str] = set()
        rep = replay_events(sim, transactions_override=sim.transactions[sim.transactions["timestamp"] < win_end].copy())
        entered = False
        for res in rep.results:
            if not entered and res.timestamp >= win_start:
                entered = True
                am.update(aid for aid in mule_set if sc[aid] > 0)
            if res.status != "applied":
                continue
            if res.source_id in internal_set:
                sc[res.source_id] -= min(sc[res.source_id], res.amount_cents)
            if res.destination_id in internal_set and res.txn_id in prov_stolen:
                sc[res.destination_id] += res.amount_cents
                if res.timestamp >= win_start:
                    am.add(res.destination_id)
        active_mules[sim.seed] = am

    test_split = build_labeled_split(cfg, seeds, win, "full")
    out_rows: List[Dict[str, object]] = []
    for name, spec in [
        ("lc_5", bundle["models"]["lc_5"]),
        ("lc_40", bundle["models"]["lc_40"]),
        ("v1_context", bundle["v1_context_only"]),
    ]:
        det = load_detector(spec["model_dir"])
        thr = float(spec.get("threshold", spec.get("threshold_from_v1_bundle_ff_le_005_1x")))
        pol = TunedThresholdPolicy(thr, False, cfg.costs.false_freeze_cost, 1.0)
        p_raw = det.predict_raw_proba(test_split.X)
        p_cal = det.predict_proba(test_split.X)
        ev = evaluate_predictions(test_split, p_raw, p_cal, cal_is_in_sample=False)
        print(f"{name}: PR-AUC dec raw={ev['pr_auc_decision_raw']:.4f}, cal={ev['pr_auc_decision_cal']:.4f}")
        for sim in sims:
            dlog: List[Dict[str, object]] = []
            r = run_single_seed_replay(
                sim=sim, detector=det, policy=pol, variant="full",
                false_freeze_cost_by_type=cfg.costs.false_freeze_cost,
                cost_multiplier=1.0, review_cost=cfg.costs.review_cost,
                window_days=win, sim_start_time=cfg.sim_start_time, decision_log=dlog,
            )
            act_m = sum(1 for e in dlog if e["action"] == "FREEZE" and e["account_id"] in active_mules[sim.seed])
            held_tot = r["stolen_held_at_freeze"] + r["stolen_held_after_freeze"]
            out_rows.append({
                "seed": sim.seed, "model": name, "threshold": thr,
                "net_at_freeze": round(r["stolen_held_at_freeze"] - r["false_freeze_cost_total"], 2),
                "net_total": round(held_tot - r["false_freeze_cost_total"], 2),
                "false_freezes": int(r["false_freezes"]), "total_legit": int(r["total_legit"]),
                "active_mules_frozen": int(act_m), "total_active_mules": len(active_mules[sim.seed]),
            })

    out_csv = out_dir / "v2_per_seed_results.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    _verify_from_csv(out_csv, float(bundle["test_ff_limit"]))
    print(f"Wrote reproduction output to {out_csv}")


if __name__ == "__main__":
    main()
