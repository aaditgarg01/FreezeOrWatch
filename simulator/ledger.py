"""Exact-cent accounting ledger with idempotency, debit freeze, and hidden provenance.

Key invariants (recorded in docs/DECISIONS.md):
- Duplicate `txn_id` events are no-ops and never mutate balances twice.
- Full-account debit freeze: inbound transfers are accepted and held; outbound
  transfers are blocked. Stolen money held at freeze time and received after
  freeze are tracked separately.
- Outflows consume stolen funds first (tainted-first accounting): sending `a`
  from an account with stolen balance `S` reduces `S` by `min(S, a)`.
- Internal balance arithmetic uses integer cents to eliminate float drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Set

import pandas as pd

TxnStatus = Literal[
    "applied",
    "duplicate",
    "blocked_frozen",
    "rejected_insufficient_funds",
]


def to_cents(amount: float) -> int:
    """Convert a dollar amount to integer cents."""
    cents = int(round(amount * 100))
    if cents < 0:
        raise ValueError(f"Transaction amount must be non-negative, got {amount}")
    return cents


def from_cents(cents: int) -> float:
    """Convert integer cents to a dollar float rounded to 2 decimal places."""
    return round(cents / 100.0, 2)


@dataclass(frozen=True)
class AccountSnapshot:
    """Public, leak-free snapshot of an account's state (safe for policy/features)."""

    account_id: str
    account_type: str
    bank_id: str
    opened_at: pd.Timestamp
    balance: float
    frozen: bool
    frozen_at: Optional[pd.Timestamp]


@dataclass
class _AccountState:
    """Internal mutable ledger state including hidden stolen-fund provenance."""

    account_id: str
    account_type: str
    bank_id: str
    opened_at: pd.Timestamp
    initial_balance_cents: int
    balance_cents: int
    frozen: bool = False
    frozen_at: Optional[pd.Timestamp] = None
    # Hidden provenance (NEVER exposed to features/ or models/)
    stolen_balance_cents: int = 0
    stolen_received_before_freeze_cents: int = 0
    stolen_received_after_freeze_cents: int = 0
    stolen_held_at_freeze_cents: int = 0
    total_held_at_freeze_cents: int = 0
    stolen_outflow_cents: int = 0
    total_outflow_blocked_cents: int = 0
    stolen_outflow_blocked_cents: int = 0
    first_stolen_inflow_at: Optional[pd.Timestamp] = None


@dataclass(frozen=True)
class LedgerResult:
    """Outcome of attempting to apply one transaction to the ledger."""

    txn_id: str
    timestamp: pd.Timestamp
    source_id: str
    destination_id: str
    amount_cents: int
    status: TxnStatus
    source_balance_after: Optional[float]
    dest_balance_after: Optional[float]


class Ledger:
    """Single-process double-entry-consistent ledger for internal accounts.

    External source/destination IDs (anything not present in `accounts`) act as
    explicit external inflows/outflows so conservation of internal money holds:
        sum(balance_cents) == sum(initial_balance_cents)
                              + external_inflows_cents
                              - external_outflows_cents
    """

    def __init__(
        self,
        accounts: pd.DataFrame,
        initial_balances_cents: Dict[str, int],
    ) -> None:
        self._initial_balances_cents = dict(initial_balances_cents)
        self._accounts: Dict[str, _AccountState] = {}
        for row in accounts.itertuples(index=False):
            init_c = int(initial_balances_cents[row.account_id])
            if init_c < 0:
                raise ValueError(f"Negative initial balance for {row.account_id}: {init_c}")
            self._accounts[row.account_id] = _AccountState(
                account_id=str(row.account_id),
                account_type=str(row.account_type),
                bank_id=str(row.bank_id),
                opened_at=pd.Timestamp(row.opened_at),
                initial_balance_cents=init_c,
                balance_cents=init_c,
            )
        self._seen_txn_ids: Set[str] = set()
        self._external_inflows_cents: int = 0
        self._external_outflows_cents: int = 0

    def is_internal(self, account_id: str) -> bool:
        return account_id in self._accounts

    def has_seen(self, txn_id: str) -> bool:
        return txn_id in self._seen_txn_ids

    def get_snapshot(self, account_id: str) -> AccountSnapshot:
        """Return a leak-free public snapshot for an internal account."""
        st = self._accounts[account_id]
        return AccountSnapshot(
            account_id=st.account_id,
            account_type=st.account_type,
            bank_id=st.bank_id,
            opened_at=st.opened_at,
            balance=from_cents(st.balance_cents),
            frozen=st.frozen,
            frozen_at=st.frozen_at,
        )

    def freeze_account(self, account_id: str, timestamp: pd.Timestamp) -> bool:
        """Apply a full-account debit freeze (idempotent).

        Returns True if this call transitioned the account from active to frozen,
        or False if it was already frozen.
        """
        st = self._accounts[account_id]
        if st.frozen:
            return False
        st.frozen = True
        st.frozen_at = pd.Timestamp(timestamp)
        st.stolen_held_at_freeze_cents = st.stolen_balance_cents
        st.total_held_at_freeze_cents = st.balance_cents
        return True

    def apply_transaction(
        self,
        txn_id: str,
        timestamp: pd.Timestamp,
        source_id: str,
        destination_id: str,
        amount: float,
        is_stolen: bool = False,
    ) -> LedgerResult:
        """Apply a transaction with deduplication, debit-freeze, and taint tracking."""
        ts = pd.Timestamp(timestamp)
        amount_cents = to_cents(amount)

        src = self._accounts.get(source_id)
        dst = self._accounts.get(destination_id)

        if txn_id in self._seen_txn_ids:
            return LedgerResult(
                txn_id=txn_id,
                timestamp=ts,
                source_id=source_id,
                destination_id=destination_id,
                amount_cents=amount_cents,
                status="duplicate",
                source_balance_after=from_cents(src.balance_cents) if src else None,
                dest_balance_after=from_cents(dst.balance_cents) if dst else None,
            )

        # Record txn_id once seen (even if blocked/rejected, redelivering it is a duplicate)
        self._seen_txn_ids.add(txn_id)

        if amount_cents == 0:
            return LedgerResult(
                txn_id=txn_id,
                timestamp=ts,
                source_id=source_id,
                destination_id=destination_id,
                amount_cents=0,
                status="applied",
                source_balance_after=from_cents(src.balance_cents) if src else None,
                dest_balance_after=from_cents(dst.balance_cents) if dst else None,
            )

        # Debit freeze blocks ALL outbound transfers from a frozen account.
        if src is not None and src.frozen:
            src.total_outflow_blocked_cents += amount_cents
            src.stolen_outflow_blocked_cents += min(src.stolen_balance_cents, amount_cents)
            return LedgerResult(
                txn_id=txn_id,
                timestamp=ts,
                source_id=source_id,
                destination_id=destination_id,
                amount_cents=amount_cents,
                status="blocked_frozen",
                source_balance_after=from_cents(src.balance_cents),
                dest_balance_after=from_cents(dst.balance_cents) if dst else None,
            )

        # Prevent negative balances on internal accounts.
        if src is not None and src.balance_cents < amount_cents:
            return LedgerResult(
                txn_id=txn_id,
                timestamp=ts,
                source_id=source_id,
                destination_id=destination_id,
                amount_cents=amount_cents,
                status="rejected_insufficient_funds",
                source_balance_after=from_cents(src.balance_cents),
                dest_balance_after=from_cents(dst.balance_cents) if dst else None,
            )

        # Apply debit (stolen-first taint accounting).
        if src is not None:
            stolen_moved = min(src.stolen_balance_cents, amount_cents)
            src.balance_cents -= amount_cents
            src.stolen_balance_cents -= stolen_moved
            src.stolen_outflow_cents += stolen_moved
        else:
            self._external_inflows_cents += amount_cents

        # Apply credit (accepted and held even if dst is frozen).
        if dst is not None:
            dst.balance_cents += amount_cents
            if is_stolen:
                dst.stolen_balance_cents += amount_cents
                if dst.first_stolen_inflow_at is None:
                    dst.first_stolen_inflow_at = ts
                if dst.frozen:
                    dst.stolen_received_after_freeze_cents += amount_cents
                else:
                    dst.stolen_received_before_freeze_cents += amount_cents
        else:
            self._external_outflows_cents += amount_cents

        return LedgerResult(
            txn_id=txn_id,
            timestamp=ts,
            source_id=source_id,
            destination_id=destination_id,
            amount_cents=amount_cents,
            status="applied",
            source_balance_after=from_cents(src.balance_cents) if src else None,
            dest_balance_after=from_cents(dst.balance_cents) if dst else None,
        )

    def assert_invariants(self) -> None:
        """Verify money conservation and stolen-fund accounting invariants."""
        total_initial = sum(self._initial_balances_cents.values())
        total_current = 0
        for st in self._accounts.values():
            if st.balance_cents < 0:
                raise AssertionError(f"Negative balance for {st.account_id}: {st.balance_cents}")
            if not (0 <= st.stolen_balance_cents <= st.balance_cents):
                raise AssertionError(
                    f"Stolen balance out of bounds for {st.account_id}: "
                    f"stolen={st.stolen_balance_cents}, total={st.balance_cents}"
                )
            if st.frozen:
                expected_stolen = (
                    st.stolen_held_at_freeze_cents + st.stolen_received_after_freeze_cents
                )
                if st.stolen_balance_cents != expected_stolen:
                    raise AssertionError(
                        f"Frozen stolen mismatch for {st.account_id}: "
                        f"stolen_balance={st.stolen_balance_cents} != "
                        f"held_at_freeze({st.stolen_held_at_freeze_cents}) + "
                        f"received_after({st.stolen_received_after_freeze_cents})"
                    )
            total_current += st.balance_cents

        expected_total = total_initial + self._external_inflows_cents - self._external_outflows_cents
        if total_current != expected_total:
            raise AssertionError(
                f"Conservation violated: total_current={total_current} != expected={expected_total} "
                f"(init={total_initial}, ext_in={self._external_inflows_cents}, "
                f"ext_out={self._external_outflows_cents})"
            )

    def get_frozen_accounts(self) -> Set[str]:
        return {aid for aid, st in self._accounts.items() if st.frozen}

    def get_hidden_account_metrics(self) -> pd.DataFrame:
        """Evaluation-only table of stolen-fund provenance per account.

        NEVER pass this table into features/ or models/.
        """
        rows = []
        for st in self._accounts.values():
            rows.append(
                {
                    "account_id": st.account_id,
                    "account_type": st.account_type,
                    "frozen": st.frozen,
                    "frozen_at": st.frozen_at,
                    "total_balance": from_cents(st.balance_cents),
                    "total_held_at_freeze": from_cents(st.total_held_at_freeze_cents),
                    "stolen_balance": from_cents(st.stolen_balance_cents),
                    "stolen_received_before_freeze": from_cents(
                        st.stolen_received_before_freeze_cents
                    ),
                    "stolen_received_after_freeze": from_cents(
                        st.stolen_received_after_freeze_cents
                    ),
                    "stolen_held_at_freeze": from_cents(st.stolen_held_at_freeze_cents),
                    "stolen_held_after_freeze": from_cents(st.stolen_received_after_freeze_cents),
                    "stolen_held_total": from_cents(
                        st.stolen_held_at_freeze_cents + st.stolen_received_after_freeze_cents
                    ),
                    "stolen_outflow": from_cents(st.stolen_outflow_cents),
                    "stolen_total_received": from_cents(
                        st.stolen_received_before_freeze_cents
                        + st.stolen_received_after_freeze_cents
                    ),
                    "total_outflow_blocked": from_cents(st.total_outflow_blocked_cents),
                    "stolen_outflow_blocked": from_cents(st.stolen_outflow_blocked_cents),
                    "first_stolen_inflow_at": st.first_stolen_inflow_at,
                }
            )
        return pd.DataFrame(rows)
