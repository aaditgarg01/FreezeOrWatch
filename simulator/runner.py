"""Time-ordered event replay runner with freeze feedback hooks.

The EventStream yields ONLY public `TransactionEvent` fields — hidden provenance
(`is_stolen`, `scenario_id`, `pattern_type`) is passed exclusively to the Ledger
internally so downstream feature builders and policies can never see labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence

import pandas as pd

from simulator.generator import SimulationResult
from simulator.ledger import AccountSnapshot, Ledger, LedgerResult


@dataclass(frozen=True)
class TransactionEvent:
    """Public event yielded by the event stream (no hidden simulator fields)."""

    txn_id: str
    timestamp: pd.Timestamp
    source_id: str
    destination_id: str
    amount: float
    channel: str
    event_index: int


class EventStream:
    """Deterministic time-ordered stream of public TransactionEvents."""

    def __init__(self, transactions: pd.DataFrame) -> None:
        required = {"txn_id", "timestamp", "source_id", "destination_id", "amount", "channel"}
        missing = required - set(transactions.columns)
        if missing:
            raise ValueError(f"transactions missing required columns: {sorted(missing)}")
        # Preserve original index as stable tie-breaker after sorting by timestamp
        ordered = transactions.copy()
        ordered["_orig_idx"] = range(len(ordered))
        ordered = ordered.sort_values(["timestamp", "_orig_idx"], kind="mergesort").reset_index(
            drop=True
        )
        self._df = ordered.drop(columns=["_orig_idx"])

    def __len__(self) -> int:
        return len(self._df)

    def __iter__(self) -> Iterator[TransactionEvent]:
        for idx, row in enumerate(self._df.itertuples(index=False)):
            yield TransactionEvent(
                txn_id=str(row.txn_id),
                timestamp=pd.Timestamp(row.timestamp),
                source_id=str(row.source_id),
                destination_id=str(row.destination_id),
                amount=float(row.amount),
                channel=str(row.channel),
                event_index=idx,
            )


FreezeCallback = Callable[
    [TransactionEvent, LedgerResult, Callable[[str], Optional[AccountSnapshot]]],
    Sequence[str],
]


@dataclass
class ReplayResult:
    """Result of replaying a simulation stream through a Ledger."""

    ledger: Ledger
    results: List[LedgerResult]
    duplicate_count: int
    blocked_count: int
    insufficient_funds_count: int
    applied_count: int

    def stolen_summary(self, labels: pd.DataFrame) -> Dict[str, float]:
        """Compute evaluation-only stolen money summary (before vs. after freeze)."""
        metrics = self.ledger.get_hidden_account_metrics()
        merged = metrics.merge(
            labels[["account_id", "is_mule", "scenario_id"]], on="account_id", how="left"
        )
        mules = merged[merged["is_mule"] == True]  # noqa: E712
        legit = merged[merged["is_mule"] == False]  # noqa: E712
        return {
            "total_stolen_received": float(mules["stolen_total_received"].sum()),
            "stolen_held_at_freeze": float(mules["stolen_held_at_freeze"].sum()),
            "stolen_held_after_freeze": float(mules["stolen_held_after_freeze"].sum()),
            "stolen_held_total": float(mules["stolen_held_total"].sum()),
            "stolen_outflow": float(mules["stolen_outflow"].sum()),
            "mules_frozen": int(mules["frozen"].sum()),
            "total_mules": int(len(mules)),
            "false_freezes": int(legit["frozen"].sum()),
            "total_legit": int(len(legit)),
        }


def replay_events(
    sim: SimulationResult,
    transactions_override: Optional[pd.DataFrame] = None,
    on_event: Optional[FreezeCallback] = None,
) -> ReplayResult:
    """Replay a simulation's events in time order against a fresh Ledger.

    `transactions_override` lets tests or fault-injection inject duplicate or
    perturbed public events while reusing the same accounts and provenance map.
    """
    ledger = Ledger(sim.accounts, sim.initial_balances_cents)
    stolen_map: Dict[str, bool] = dict(
        zip(
            sim.txn_provenance["txn_id"].astype(str),
            sim.txn_provenance["is_stolen"].astype(bool),
        )
    )

    txns_df = sim.transactions if transactions_override is None else transactions_override
    stream = EventStream(txns_df)

    def get_snapshot(account_id: str) -> Optional[AccountSnapshot]:
        if not ledger.is_internal(account_id):
            return None
        return ledger.get_snapshot(account_id)

    results: List[LedgerResult] = []
    dup_count = 0
    blocked_count = 0
    insuff_count = 0
    applied_count = 0

    for event in stream:
        is_stolen = stolen_map.get(event.txn_id, False)
        res = ledger.apply_transaction(
            txn_id=event.txn_id,
            timestamp=event.timestamp,
            source_id=event.source_id,
            destination_id=event.destination_id,
            amount=event.amount,
            is_stolen=is_stolen,
        )
        results.append(res)
        if res.status == "duplicate":
            dup_count += 1
        elif res.status == "blocked_frozen":
            blocked_count += 1
        elif res.status == "rejected_insufficient_funds":
            insuff_count += 1
        else:
            applied_count += 1

        if on_event is not None and res.status != "duplicate":
            to_freeze = on_event(event, res, get_snapshot)
            for aid in to_freeze:
                if ledger.is_internal(aid):
                    ledger.freeze_account(aid, event.timestamp)

    ledger.assert_invariants()
    return ReplayResult(
        ledger=ledger,
        results=results,
        duplicate_count=dup_count,
        blocked_count=blocked_count,
        insufficient_funds_count=insuff_count,
        applied_count=applied_count,
    )
