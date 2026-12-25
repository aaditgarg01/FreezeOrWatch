"""Event-by-event policy replay runner and calibration-seed threshold tuner (v1).

Key invariants:
- Single feature path: uses `features.PointInTimeFeatureBuilder.observe_event`.
- A freeze triggered by event `k` is applied immediately after event `k`, so it
  takes effect strictly before event `k+1` (blocking outbound transfers from `k+1`).
- Each account is frozen at most once (`Ledger.freeze_account` is idempotent).
- Features warm up on events before `window_days[0]`; policy decisions and freezes
  apply only inside `[window_days[0], window_days[1])`.
- Non-oracle policies never receive hidden provenance or `stolen_balance`.
- `OraclePolicy` is the sole evaluation-only exception.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from features import PointInTimeFeatureBuilder
from models.detector import DetectorPrediction, DetectorProtocol, VariantName, variant_to_flags
from policy.policies import (
    EVRecentInflowPolicy,
    OraclePolicy,
    PolicyDecision,
    PolicyProtocol,
    TunedThresholdPolicy,
)
from simulator.config import SimulatorConfig, compute_config_hash
from simulator.generator import SimulationResult, generate_simulation
from simulator.ledger import AccountSnapshot, LedgerResult
from simulator.runner import TransactionEvent, replay_events


@dataclass(frozen=True)
class PolicyReplayMetrics:
    """Aggregated evaluation metrics across one or more replay seeds."""

    policy_version: str
    cost_multiplier: float
    num_seeds: int
    total_stolen_received: float
    stolen_held_at_freeze: float
    stolen_held_after_freeze: float
    stolen_held_total: float
    recovery_rate: float
    false_freezes: int
    total_legit: int
    false_freeze_rate: float
    false_freeze_cost_total: float
    review_count: int
    review_cost_total: float
    mules_frozen: int
    total_mules: int
    accounts_frozen: int
    net_value: float
    net_value_at_freeze: float
    blocked_outflows: int
    decisions_made: int


@dataclass(frozen=True)
class TunedThresholdArtifact:
    """Saved calibration-seed threshold (never retuned on test seeds)."""

    threshold: Optional[float]
    never_freeze: bool
    cost_multiplier: float
    max_false_freeze_rate: Optional[float]
    variant: VariantName
    model_version: str
    config_hash: str
    cal_seeds: List[int]
    cal_window_days: List[float]
    cal_net_value_in_sample: float
    cal_net_value_at_freeze_in_sample: float
    cal_false_freeze_rate_in_sample: float
    candidate_results_in_sample: List[Dict[str, object]]
    saved_at_utc: str
    in_sample_note: str


def _aggregate_seed_metrics(
    policy_version: str,
    cost_multiplier: float,
    seed_rows: List[Dict[str, float]],
) -> PolicyReplayMetrics:
    n = len(seed_rows)
    total_stolen_received = sum(r["total_stolen_received"] for r in seed_rows)
    held_at = sum(r["stolen_held_at_freeze"] for r in seed_rows)
    held_after = sum(r["stolen_held_after_freeze"] for r in seed_rows)
    held_total = held_at + held_after
    false_freezes = int(sum(r["false_freezes"] for r in seed_rows))
    total_legit = int(sum(r["total_legit"] for r in seed_rows))
    ff_cost = sum(r["false_freeze_cost_total"] for r in seed_rows)
    rev_count = int(sum(r["review_count"] for r in seed_rows))
    rev_cost = sum(r["review_cost_total"] for r in seed_rows)
    mules_frozen = int(sum(r["mules_frozen"] for r in seed_rows))
    total_mules = int(sum(r["total_mules"] for r in seed_rows))
    blocked = int(sum(r["blocked_outflows"] for r in seed_rows))
    decisions = int(sum(r["decisions_made"] for r in seed_rows))
    net_val = held_total - ff_cost - rev_cost
    net_val_at_freeze = held_at - ff_cost - rev_cost
    return PolicyReplayMetrics(
        policy_version=policy_version,
        cost_multiplier=float(cost_multiplier),
        num_seeds=n,
        total_stolen_received=round(total_stolen_received, 2),
        stolen_held_at_freeze=round(held_at, 2),
        stolen_held_after_freeze=round(held_after, 2),
        stolen_held_total=round(held_total, 2),
        recovery_rate=(held_total / total_stolen_received) if total_stolen_received > 0 else 0.0,
        false_freezes=false_freezes,
        total_legit=total_legit,
        false_freeze_rate=(false_freezes / total_legit) if total_legit > 0 else 0.0,
        false_freeze_cost_total=round(ff_cost, 2),
        review_count=rev_count,
        review_cost_total=round(rev_cost, 2),
        mules_frozen=mules_frozen,
        total_mules=total_mules,
        accounts_frozen=mules_frozen + false_freezes,
        net_value=round(net_val, 2),
        net_value_at_freeze=round(net_val_at_freeze, 2),
        blocked_outflows=blocked,
        decisions_made=decisions,
    )


def run_single_seed_replay(
    sim: SimulationResult,
    detector: DetectorProtocol,
    policy: PolicyProtocol,
    variant: VariantName,
    false_freeze_cost_by_type: Mapping[str, float],
    cost_multiplier: float = 1.0,
    review_cost: float = 0.0,
    window_days: Optional[Tuple[float, float]] = None,
    sim_start_time: Optional[str] = None,
    decision_log: Optional[List[Dict[str, object]]] = None,
) -> Dict[str, float]:
    """Replay one simulation with live freeze feedback (features warm up before window)."""
    include_graph, txn_only = variant_to_flags(variant)
    builder = PointInTimeFeatureBuilder(include_graph=include_graph, txn_only=txn_only)

    txns = sim.transactions
    win_start_ts: Optional[pd.Timestamp] = None
    if window_days is not None:
        base_ts = pd.Timestamp(sim_start_time) if sim_start_time else pd.Timestamp(txns["timestamp"].min())
        if base_ts.tzinfo is None:
            base_ts = base_ts.tz_localize("UTC")
        win_start_ts = base_ts + pd.Timedelta(days=float(window_days[0]))
        win_end_ts = base_ts + pd.Timedelta(days=float(window_days[1]))
        # Never touch events beyond win_end_ts
        txns = txns[txns["timestamp"] < win_end_ts].copy()

    # Oracle-only hidden state tracking (never exposed to non-oracle policies)
    oracle_stolen_cents: Optional[Dict[str, int]] = None
    oracle_stolen_txns: Optional[set[str]] = None
    internal_set: set[str] = set()
    if getattr(policy, "is_oracle", False):
        internal_set = set(sim.accounts["account_id"].astype(str))
        oracle_stolen_cents = {aid: 0 for aid in internal_set}
        oracle_stolen_txns = set(
            sim.txn_provenance.loc[sim.txn_provenance["is_stolen"], "txn_id"].astype(str)
        )

    review_count = 0
    decisions_made = 0
    frozen_once: set[str] = set()

    def _on_event(
        event: TransactionEvent,
        result: LedgerResult,
        get_snapshot: Callable[[str], Optional[AccountSnapshot]],
    ) -> List[str]:
        nonlocal review_count, decisions_made

        # Maintain oracle-only hidden stolen balance mirror for exact upper bound
        if oracle_stolen_cents is not None and oracle_stolen_txns is not None and result.status == "applied":
            amt_c = result.amount_cents
            if result.source_id in internal_set:
                oracle_stolen_cents[result.source_id] -= min(
                    oracle_stolen_cents[result.source_id], amt_c
                )
            if result.destination_id in internal_set and event.txn_id in oracle_stolen_txns:
                oracle_stolen_cents[result.destination_id] += amt_c

        rows = builder.observe_event(event, result, get_snapshot)
        if not rows:
            return []
        if win_start_ts is not None and event.timestamp < win_start_ts:
            return []

        to_freeze: List[str] = []
        for row in rows:
            aid = str(row.meta["account_id"])
            snap = get_snapshot(aid)
            if snap is None or snap.frozen or aid in frozen_once:
                continue

            decisions_made += 1
            if getattr(policy, "is_oracle", False) and isinstance(policy, OraclePolicy):
                has_stolen = (oracle_stolen_cents or {}).get(aid, 0) > 0
                decision = policy.decide_oracle(
                    snapshot=snap,
                    txn_id=event.txn_id,
                    direction=row.meta["direction"],  # type: ignore[arg-type]
                    has_stolen_balance=has_stolen,
                )
                pred_p = decision.p_mule
            else:
                pred: DetectorPrediction = detector.predict_one(row.features)
                if isinstance(policy, EVRecentInflowPolicy):
                    decision = policy.decide(
                        snapshot=snap,
                        prediction=pred,
                        recent_inflow_24h=row.features.get("in_sum_24h"),
                    )
                else:
                    decision = policy.decide(snapshot=snap, prediction=pred)
                pred_p = pred.p_mule

            if decision.action == "REVIEW":
                review_count += 1
            elif decision.action == "FREEZE":
                frozen_once.add(aid)
                to_freeze.append(aid)

            if decision_log is not None:
                decision_log.append(
                    {
                        "seed": sim.seed,
                        "txn_id": event.txn_id,
                        "account_id": aid,
                        "timestamp": event.timestamp,
                        "p_mule": pred_p,
                        "balance": decision.balance_at_risk,
                        "action": decision.action,
                        "expected_value": decision.expected_value,
                        "reason": decision.reason,
                        "policy_version": decision.policy_version,
                        "model_version": detector.model_version,
                    }
                )
        return to_freeze

    replay = replay_events(sim, transactions_override=txns, on_event=_on_event)

    # Compute exact evaluation-only stolen money & per-customer false-freeze costs
    hidden = replay.ledger.get_hidden_account_metrics()
    merged = hidden.merge(
        sim.labels[["account_id", "is_mule"]], on="account_id", how="left"
    )
    mules = merged[merged["is_mule"] == True]  # noqa: E712
    legit = merged[merged["is_mule"] == False]  # noqa: E712
    frozen_legit = legit[legit["frozen"] == True]  # noqa: E712
    ff_cost_total = sum(
        float(false_freeze_cost_by_type[str(t)]) * float(cost_multiplier)
        for t in frozen_legit["account_type"]
    )
    return {
        "total_stolen_received": float(mules["stolen_total_received"].sum()),
        "stolen_held_at_freeze": float(mules["stolen_held_at_freeze"].sum()),
        "stolen_held_after_freeze": float(mules["stolen_held_after_freeze"].sum()),
        "false_freezes": float(len(frozen_legit)),
        "total_legit": float(len(legit)),
        "false_freeze_cost_total": float(ff_cost_total),
        "review_count": float(review_count),
        "review_cost_total": float(review_count * review_cost),
        "mules_frozen": float(mules["frozen"].sum()),
        "total_mules": float(len(mules)),
        "blocked_outflows": float(replay.blocked_count),
        "decisions_made": float(decisions_made),
    }


def evaluate_policy_on_seeds(
    config: SimulatorConfig,
    seeds: Sequence[int],
    window_days: Tuple[float, float],
    detector: DetectorProtocol,
    policy_factory: Callable[[SimulationResult], PolicyProtocol],
    variant: VariantName,
    cost_multiplier: float = 1.0,
) -> PolicyReplayMetrics:
    """Evaluate a policy across multiple seeds on identical scenarios."""
    seed_rows: List[Dict[str, float]] = []
    policy_version = "unknown"
    for seed in seeds:
        sim = generate_simulation(config, seed=int(seed))
        policy = policy_factory(sim)
        policy_version = policy.policy_version
        seed_rows.append(
            run_single_seed_replay(
                sim=sim,
                detector=detector,
                policy=policy,
                variant=variant,
                false_freeze_cost_by_type=config.costs.false_freeze_cost,
                cost_multiplier=cost_multiplier,
                review_cost=config.costs.review_cost,
                window_days=window_days,
                sim_start_time=config.sim_start_time,
            )
        )
    return _aggregate_seed_metrics(policy_version, cost_multiplier, seed_rows)


DEFAULT_THRESHOLD_GRID: Tuple[float, ...] = (
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
)


def evaluate_threshold_grid_on_cal(
    config: SimulatorConfig,
    detector: DetectorProtocol,
    variant: VariantName,
    threshold_grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
    cal_sims: Optional[Sequence[SimulationResult]] = None,
) -> List[Dict[str, object]]:
    """Run full replay ONCE per threshold at C=1.0x (sufficient for all C multipliers)."""
    sims = (
        list(cal_sims)
        if cal_sims is not None
        else [generate_simulation(config, seed=int(s)) for s in config.splits.cal_seeds]
    )
    grid_rows: List[Dict[str, object]] = [
        {
            "threshold": None,
            "never_freeze": True,
            "stolen_held_at_freeze": 0.0,
            "stolen_held_after_freeze": 0.0,
            "stolen_held_total": 0.0,
            "false_freezes": 0,
            "total_legit": int(
                sum(int((~s.labels["is_mule"]).sum()) for s in sims)
            ),
            "false_freeze_rate": 0.0,
            "false_freeze_cost_at_1x": 0.0,
            "review_cost_total": 0.0,
            "accounts_frozen": 0,
            "mules_frozen": 0,
            "total_mules": int(sum(int(s.labels["is_mule"].sum()) for s in sims)),
        }
    ]
    for thr in sorted({float(t) for t in threshold_grid}, reverse=True):
        pol = TunedThresholdPolicy(
            threshold=thr,
            never_freeze=False,
            false_freeze_cost_by_type=config.costs.false_freeze_cost,
            cost_multiplier=1.0,
        )
        rows = [
            run_single_seed_replay(
                sim=sim,
                detector=detector,
                policy=pol,
                variant=variant,
                false_freeze_cost_by_type=config.costs.false_freeze_cost,
                cost_multiplier=1.0,
                review_cost=config.costs.review_cost,
                window_days=config.splits.cal_window_days,
                sim_start_time=config.sim_start_time,
            )
            for sim in sims
        ]
        m = _aggregate_seed_metrics(pol.policy_version, 1.0, rows)
        grid_rows.append(
            {
                "threshold": thr,
                "never_freeze": False,
                "stolen_held_at_freeze": m.stolen_held_at_freeze,
                "stolen_held_after_freeze": m.stolen_held_after_freeze,
                "stolen_held_total": m.stolen_held_total,
                "false_freezes": m.false_freezes,
                "total_legit": m.total_legit,
                "false_freeze_rate": m.false_freeze_rate,
                "false_freeze_cost_at_1x": m.false_freeze_cost_total,
                "review_cost_total": m.review_cost_total,
                "accounts_frozen": m.accounts_frozen,
                "mules_frozen": m.mules_frozen,
                "total_mules": m.total_mules,
            }
        )
    return grid_rows


def select_threshold_from_grid(
    config: SimulatorConfig,
    detector: DetectorProtocol,
    variant: VariantName,
    grid_rows: Sequence[Dict[str, object]],
    cost_multiplier: float = 1.0,
    max_false_freeze_rate: Optional[float] = None,
) -> TunedThresholdArtifact:
    """Pick the best threshold for `cost_multiplier` (and optional `ff_rate` cap)."""
    best_net = 0.0
    best_net_at_freeze = 0.0
    best_ff_rate = 0.0
    best_never_freeze = True
    best_threshold: Optional[float] = None
    candidates: List[Dict[str, object]] = []

    for r in grid_rows:
        ff_rate = float(r["false_freeze_rate"])
        ff_cost = float(r["false_freeze_cost_at_1x"]) * float(cost_multiplier)
        rev_cost = float(r["review_cost_total"])
        net_val = float(r["stolen_held_total"]) - ff_cost - rev_cost
        net_at = float(r["stolen_held_at_freeze"]) - ff_cost - rev_cost
        eligible = max_false_freeze_rate is None or ff_rate <= max_false_freeze_rate
        candidates.append(
            {
                "threshold": r["threshold"],
                "never_freeze": bool(r["never_freeze"]),
                "net_value": round(net_val, 2),
                "net_value_at_freeze": round(net_at, 2),
                "stolen_held_total": float(r["stolen_held_total"]),
                "false_freezes": int(r["false_freezes"]),
                "false_freeze_rate": ff_rate,
                "accounts_frozen": int(r["accounts_frozen"]),
                "eligible": eligible,
            }
        )
        if not eligible or bool(r["never_freeze"]):
            continue
        # Strict > prefers never_freeze (0.0) or higher (more conservative) threshold on ties
        if net_val > best_net:
            best_net = net_val
            best_net_at_freeze = net_at
            best_ff_rate = ff_rate
            best_never_freeze = False
            best_threshold = float(r["threshold"])  # type: ignore[arg-type]

    return TunedThresholdArtifact(
        threshold=best_threshold,
        never_freeze=best_never_freeze,
        cost_multiplier=float(cost_multiplier),
        max_false_freeze_rate=max_false_freeze_rate,
        variant=variant,
        model_version=detector.model_version,
        config_hash=compute_config_hash(config),
        cal_seeds=[int(s) for s in config.splits.cal_seeds],
        cal_window_days=[float(x) for x in config.splits.cal_window_days],
        cal_net_value_in_sample=round(best_net, 2),
        cal_net_value_at_freeze_in_sample=round(best_net_at_freeze, 2),
        cal_false_freeze_rate_in_sample=best_ff_rate,
        candidate_results_in_sample=candidates,
        saved_at_utc=datetime.now(timezone.utc).isoformat(),
        in_sample_note=(
            "Threshold tuned via full replay on cal_seeds/cal_window_days; "
            "metrics on calibration seeds are IN-SAMPLE. Never retune on test seeds."
        ),
    )


def tune_threshold_on_cal(
    config: SimulatorConfig,
    detector: DetectorProtocol,
    variant: VariantName,
    threshold_grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
    cost_multiplier: float = 1.0,
    max_false_freeze_rate: Optional[float] = None,
    cal_sims: Optional[Sequence[SimulationResult]] = None,
) -> TunedThresholdArtifact:
    """Tune threshold for net value via full replay on `cal_seeds` (never touches test)."""
    grid_rows = evaluate_threshold_grid_on_cal(
        config=config,
        detector=detector,
        variant=variant,
        threshold_grid=threshold_grid,
        cal_sims=cal_sims,
    )
    return select_threshold_from_grid(
        config=config,
        detector=detector,
        variant=variant,
        grid_rows=grid_rows,
        cost_multiplier=cost_multiplier,
        max_false_freeze_rate=max_false_freeze_rate,
    )


def save_tuned_threshold(artifact: TunedThresholdArtifact, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(asdict(artifact), indent=2), encoding="utf-8")
    return dest


def load_tuned_threshold(path: str | Path) -> TunedThresholdArtifact:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return TunedThresholdArtifact(**raw)
