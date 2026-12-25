"""Label-only dataset builder and calibration-split evaluation metrics.

Anti-leakage boundary:
- Feature matrices `X` are built exclusively through `features.build_feature_table`.
- Hidden provenance (`is_stolen`, `pattern_type`, `stolen_balance_after_cents`) is
  computed in a separate no-freeze ledger pass strictly to attach labels (`y`) and
  evaluation slice flags (`mule_ev_rank`, `rs_ev_rank`).
- Active-stolen exclusions (DECISIONS.md #8) apply ONLY to training, calibration,
  and PR-AUC evaluation — replay still scores every event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from features import build_feature_table
from models.detector import (
    DetectorConfig,
    MuleDetector,
    VariantName,
    variant_to_flags,
)
from simulator.config import SimulatorConfig, compute_config_hash
from simulator.generator import SimulationResult, generate_simulation
from simulator.ledger import to_cents
from simulator.runner import replay_events


@dataclass(frozen=True)
class LabeledSplit:
    """Window-filtered labeled decision rows for training, calibration, or evaluation."""

    X: pd.DataFrame
    y: np.ndarray
    meta: pd.DataFrame
    excluded_pre_inflow: int
    excluded_drained: int
    raw_window_rows: int


def _compute_stolen_balance_after_map(sim: SimulationResult) -> Dict[Tuple[str, str], int]:
    """Compute exact post-event `stolen_balance_cents` per `(txn_id, account_id)`.

    Mirrors `Ledger`'s tainted-first accounting on an unfrozen replay and asserts
    exact final agreement with `Ledger.get_hidden_account_metrics()`.
    """
    is_stolen_map: Dict[str, bool] = dict(
        zip(
            sim.txn_provenance["txn_id"].astype(str),
            sim.txn_provenance["is_stolen"].astype(bool),
        )
    )
    internal_set = set(sim.accounts["account_id"].astype(str))
    stolen_cents: Dict[str, int] = {aid: 0 for aid in internal_set}

    replay = replay_events(sim)
    after_map: Dict[Tuple[str, str], int] = {}
    for res in replay.results:
        if res.status != "applied":
            continue
        amt_c = res.amount_cents
        if res.source_id in internal_set:
            moved = min(stolen_cents[res.source_id], amt_c)
            stolen_cents[res.source_id] -= moved
            after_map[(res.txn_id, res.source_id)] = stolen_cents[res.source_id]
        if res.destination_id in internal_set:
            if is_stolen_map.get(res.txn_id, False):
                stolen_cents[res.destination_id] += amt_c
            after_map[(res.txn_id, res.destination_id)] = stolen_cents[res.destination_id]

    hidden = replay.ledger.get_hidden_account_metrics().set_index("account_id")
    for aid, sc in stolen_cents.items():
        expected = to_cents(float(hidden.loc[aid, "stolen_balance"]))
        if sc != expected:
            raise AssertionError(
                f"Stolen balance mismatch for {aid} (seed={sim.seed}): got {sc}, expected {expected}"
            )
    return after_map


def _assign_rs_burst_ranks(meta: pd.DataFrame) -> np.ndarray:
    """Assign 0-based event rank per rent-split burst (same stage as `mule_ev_rank`).

    A burst starts at a non-mule account's first applied `rent_split_in` (after a
    >10h gap from any prior `rent_split_in`) and covers decision rows for that
    account through `last_inflow + 6h`.
    """
    ranks = np.full(len(meta), -1, dtype=int)
    rs_in = meta[
        (~meta["is_mule"])
        & (meta["pattern_type"] == "rent_split_in")
        & (meta["direction"] == "in")
    ]
    if rs_in.empty:
        return ranks

    for aid, in_grp in rs_in.groupby("account_id", sort=False):
        in_grp = in_grp.sort_values("timestamp")
        gaps = in_grp["timestamp"].diff().dt.total_seconds().fillna(0.0)
        burst_ids = (gaps > 10.0 * 3600.0).cumsum()
        acct_rows = meta[meta["account_id"] == aid].sort_values(["timestamp", "event_index"])
        acct_ts = acct_rows["timestamp"]
        acct_idx = acct_rows.index.to_numpy()

        for _, b_in in in_grp.groupby(burst_ids, sort=False):
            t_start = b_in["timestamp"].min()
            t_end = b_in["timestamp"].max() + pd.Timedelta(hours=6)
            mask = ((acct_ts >= t_start) & (acct_ts <= t_end)).to_numpy()
            hit_indices = acct_idx[mask]
            for r, row_idx in enumerate(hit_indices):
                # Keep earliest rank if two rare bursts overlap on the same account
                if ranks[row_idx] == -1 or r < ranks[row_idx]:
                    ranks[row_idx] = r
    return ranks


def build_labeled_split(
    config: SimulatorConfig,
    seeds: Sequence[int],
    window_days: Tuple[float, float],
    variant: VariantName,
) -> LabeledSplit:
    """Build a labeled, window-filtered split using `features/` + isolated provenance."""
    include_graph, txn_only = variant_to_flags(variant)
    start_ts = pd.Timestamp(config.sim_start_time)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    win_start = start_ts + pd.Timedelta(days=float(window_days[0]))
    win_end = start_ts + pd.Timedelta(days=float(window_days[1]))

    X_parts: List[pd.DataFrame] = []
    y_parts: List[np.ndarray] = []
    m_parts: List[pd.DataFrame] = []
    total_pre = 0
    total_drained = 0
    total_raw_win = 0

    for seed in seeds:
        sim = generate_simulation(config, seed=int(seed))
        ft = build_feature_table(sim, include_graph=include_graph, txn_only=txn_only)
        stolen_after_map = _compute_stolen_balance_after_map(sim)
        pat_map = dict(
            zip(
                sim.txn_provenance["txn_id"].astype(str),
                sim.txn_provenance["pattern_type"].astype(str),
            )
        )

        meta = ft.meta.merge(
            sim.labels[["account_id", "is_mule", "first_stolen_inflow_at"]],
            on="account_id",
            how="left",
        )
        meta["seed"] = int(seed)
        meta["pattern_type"] = meta["txn_id"].map(pat_map)
        meta["stolen_balance_after_cents"] = [
            stolen_after_map.get((tid, aid), 0)
            for tid, aid in zip(meta["txn_id"], meta["account_id"])
        ]

        # Compute event ranks across the full stream before slicing to window
        post_inflow = meta["is_mule"] & (meta["timestamp"] >= meta["first_stolen_inflow_at"])
        meta["mule_ev_rank"] = -1
        if post_inflow.any():
            meta.loc[post_inflow, "mule_ev_rank"] = (
                meta.loc[post_inflow]
                .sort_values(["timestamp", "event_index"])
                .groupby("account_id")
                .cumcount()
            )
        meta["rs_ev_rank"] = _assign_rs_burst_ranks(meta)

        # Restrict labels strictly to [win_start, win_end)
        in_win = (meta["timestamp"] >= win_start) & (meta["timestamp"] < win_end)
        total_raw_win += int(in_win.sum())

        pre_excl = in_win & meta["is_mule"] & (~post_inflow)
        drained_excl = in_win & post_inflow & (meta["stolen_balance_after_cents"] <= 0)
        total_pre += int(pre_excl.sum())
        total_drained += int(drained_excl.sum())

        keep = in_win & ((~meta["is_mule"]) | (post_inflow & (meta["stolen_balance_after_cents"] > 0)))
        if keep.any():
            X_parts.append(ft.features.loc[keep].reset_index(drop=True))
            y_parts.append(meta.loc[keep, "is_mule"].astype(int).to_numpy())
            m_parts.append(meta.loc[keep].reset_index(drop=True))

    if not X_parts:
        raise ValueError(f"No labeled rows in window {window_days} for seeds {list(seeds)}")

    return LabeledSplit(
        X=pd.concat(X_parts, ignore_index=True),
        y=np.concatenate(y_parts),
        meta=pd.concat(m_parts, ignore_index=True),
        excluded_pre_inflow=total_pre,
        excluded_drained=total_drained,
        raw_window_rows=total_raw_win,
    )


def _safe_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def _safe_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def evaluate_predictions(
    split: LabeledSplit,
    p_raw: np.ndarray,
    p_cal: np.ndarray,
    cal_is_in_sample: bool = True,
) -> Dict[str, object]:
    """Compute decision/account PR-AUC, Brier, and first-3-event stage metrics."""
    y = split.y
    m = split.meta

    # Account-level aggregation inside the split window: max score per (seed, account_id)
    acct_df = pd.DataFrame(
        {
            "seed": m["seed"],
            "account_id": m["account_id"],
            "y": y,
            "p_raw": p_raw,
            "p_cal": p_cal,
        }
    ).groupby(["seed", "account_id"], as_index=False).agg(
        y=("y", "max"),
        p_raw=("p_raw", "max"),
        p_cal=("p_cal", "max"),
    )

    # First 3 active mule events vs. all negatives & vs. rent-split rows at same stage (0..2)
    mule_first3 = (y == 1) & (m["mule_ev_rank"].to_numpy() < 3)
    rs_first3 = (y == 0) & (m["rs_ev_rank"].to_numpy() >= 0) & (m["rs_ev_rank"].to_numpy() < 3)
    same_stage_mask = mule_first3 | rs_first3
    f3_all_mask = mule_first3 | (y == 0)

    def _recall_at(scores: np.ndarray, mask: np.ndarray, thr: float) -> float:
        return float((scores[mask] >= thr).mean()) if mask.any() else float("nan")

    metrics: Dict[str, object] = {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "positive_rate": float(y.mean()),
        "excluded_pre_inflow": int(split.excluded_pre_inflow),
        "excluded_drained": int(split.excluded_drained),
        "accounts": int(len(acct_df)),
        "positive_accounts": int(acct_df["y"].sum()),
        "cal_scores_in_sample": bool(cal_is_in_sample),
        "pr_auc_decision_raw": _safe_ap(y, p_raw),
        "pr_auc_decision_cal": _safe_ap(y, p_cal),
        "pr_auc_account_raw_max": _safe_ap(acct_df["y"].to_numpy(), acct_df["p_raw"].to_numpy()),
        "pr_auc_account_cal_max": _safe_ap(acct_df["y"].to_numpy(), acct_df["p_cal"].to_numpy()),
        "brier_raw": float(brier_score_loss(y, p_raw)),
        "brier_cal": float(brier_score_loss(y, p_cal)),
        "first3_mule_rows": int(mule_first3.sum()),
        "first3_rs_rows": int(rs_first3.sum()),
        "first3_recall_raw_p010": _recall_at(p_raw, mule_first3, 0.10),
        "first3_recall_raw_p050": _recall_at(p_raw, mule_first3, 0.50),
        "first3_recall_raw_p090": _recall_at(p_raw, mule_first3, 0.90),
        "first3_recall_cal_p010": _recall_at(p_cal, mule_first3, 0.10),
        "first3_recall_cal_p050": _recall_at(p_cal, mule_first3, 0.50),
        "first3_recall_cal_p090": _recall_at(p_cal, mule_first3, 0.90),
        "first3_rs_fpr_raw_p010": _recall_at(p_raw, rs_first3, 0.10),
        "first3_rs_fpr_raw_p050": _recall_at(p_raw, rs_first3, 0.50),
        "first3_rs_fpr_cal_p010": _recall_at(p_cal, rs_first3, 0.10),
        "first3_rs_fpr_cal_p050": _recall_at(p_cal, rs_first3, 0.50),
        "first3_vs_all_pr_auc_raw": _safe_ap(y[f3_all_mask], p_raw[f3_all_mask]),
        "first3_vs_all_pr_auc_cal": _safe_ap(y[f3_all_mask], p_cal[f3_all_mask]),
        "first3_vs_rs_pr_auc_raw": _safe_ap(y[same_stage_mask], p_raw[same_stage_mask]),
        "first3_vs_rs_pr_auc_cal": _safe_ap(y[same_stage_mask], p_cal[same_stage_mask]),
        "first3_vs_rs_roc_auc_raw": _safe_roc_auc(y[same_stage_mask], p_raw[same_stage_mask]),
        "first3_vs_rs_roc_auc_cal": _safe_roc_auc(y[same_stage_mask], p_cal[same_stage_mask]),
    }
    return metrics


def train_and_calibrate_variant(
    config: SimulatorConfig,
    variant: VariantName,
    detector_config: Optional[DetectorConfig] = None,
) -> Tuple[MuleDetector, LabeledSplit, LabeledSplit, Dict[str, object]]:
    """Train on `train_seeds` and fit isotonic calibration on `cal_seeds` (never touches test)."""
    cfg_hash = compute_config_hash(config)
    train_split = build_labeled_split(
        config=config,
        seeds=config.splits.train_seeds,
        window_days=config.splits.train_window_days,
        variant=variant,
    )
    cal_split = build_labeled_split(
        config=config,
        seeds=config.splits.cal_seeds,
        window_days=config.splits.cal_window_days,
        variant=variant,
    )

    detector = MuleDetector(
        variant=variant,
        config_hash=cfg_hash,
        detector_config=detector_config,
    )
    detector.fit(train_split.X, train_split.y)
    p_cal_raw = detector.predict_raw_proba(cal_split.X)
    p_cal_iso = detector.fit_calibrator(cal_split.X, cal_split.y)

    # Note: isotonic calibrator was fit on cal_split, so cal_scores_in_sample=True
    cal_metrics = evaluate_predictions(cal_split, p_cal_raw, p_cal_iso, cal_is_in_sample=True)
    return detector, train_split, cal_split, cal_metrics
