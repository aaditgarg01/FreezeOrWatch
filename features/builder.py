"""Single-path incremental point-in-time feature builder (v1).

Used identically for both offline training table generation (`build_feature_table`)
and online event-by-event replay (`PointInTimeFeatureBuilder.observe_event`).

Anti-leakage invariants:
- Processes only public `TransactionEvent` + `LedgerResult` + `AccountSnapshot`.
- Never accepts or accesses `labels`, `txn_provenance`, or hidden ledger fields.
- Uses strictly events up to and including the current event in stream order.
- Deduplicates by `txn_id` internally (in addition to `Ledger` deduplication).
- Rejects out-of-order timestamps (`event.timestamp < last_ts`).
- Exposes only the explicit `FEATURE_COLUMNS` allowlist in `FeatureTable.features`.
- Maintains rolling windows, degrees, and 2-/3-cycle counts incrementally in
  amortized O(1) (plus tiny 24h local out-degree for 3-cycles) — never rebuilds
  the full graph per event.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

import pandas as pd

from features.schema import (
    CANONICAL_ACCOUNT_TYPES,
    CANONICAL_CHANNELS,
    META_COLUMNS,
    ROLLING_WINDOWS,
    get_feature_columns,
)
from simulator.generator import SimulationResult
from simulator.ledger import AccountSnapshot, LedgerResult
from simulator.runner import TransactionEvent, replay_events

_NS_PER_MIN = 60_000_000_000.0
_NS_PER_HOUR = 3_600_000_000_000.0
_MAX_GAP_MIN = 7.0 * 1440.0
_WIN_5M_NS = ROLLING_WINDOWS[0][1]
_WIN_1H_NS = ROLLING_WINDOWS[1][1]
_WIN_24H_NS = ROLLING_WINDOWS[2][1]
_WIN_7D_NS = ROLLING_WINDOWS[3][1]

_CHANNEL_INDEX: Dict[str, int] = {ch: i for i, ch in enumerate(CANONICAL_CHANNELS)}
_ACCT_TYPE_INDEX: Dict[str, int] = {t: i for i, t in enumerate(CANONICAL_ACCOUNT_TYPES)}

# Compact tuple stored in per-account rolling deques:
# (ts_ns, is_in, amount, is_external, counterparty_id)
_WinEntry = Tuple[int, bool, float, bool, str]


@dataclass
class _WindowState:
    """Incrementally maintained rolling window with O(1) amortized updates."""

    cutoff_ns: int
    entries: Deque[_WinEntry] = field(default_factory=deque)
    in_count: int = 0
    out_count: int = 0
    in_sum: float = 0.0
    out_sum: float = 0.0
    in_ext_count: int = 0
    out_ext_count: int = 0
    in_cp_counts: Optional[Dict[str, int]] = None
    out_cp_counts: Optional[Dict[str, int]] = None

    def add(self, entry: _WinEntry) -> None:
        _, is_in, amt, is_ext, cp_id = entry
        self.entries.append(entry)
        if is_in:
            self.in_count += 1
            self.in_sum += amt
            if is_ext:
                self.in_ext_count += 1
            if self.in_cp_counts is not None:
                self.in_cp_counts[cp_id] = self.in_cp_counts.get(cp_id, 0) + 1
        else:
            self.out_count += 1
            self.out_sum += amt
            if is_ext:
                self.out_ext_count += 1
            if self.out_cp_counts is not None:
                self.out_cp_counts[cp_id] = self.out_cp_counts.get(cp_id, 0) + 1

    def prune(self, now_ns: int) -> None:
        min_ts = now_ns - self.cutoff_ns
        entries = self.entries
        while entries and entries[0][0] < min_ts:
            _, is_in, amt, is_ext, cp_id = entries.popleft()
            if is_in:
                self.in_count -= 1
                self.in_sum -= amt
                if is_ext:
                    self.in_ext_count -= 1
                if self.in_cp_counts is not None:
                    cnt = self.in_cp_counts[cp_id] - 1
                    if cnt <= 0:
                        del self.in_cp_counts[cp_id]
                    else:
                        self.in_cp_counts[cp_id] = cnt
                if self.in_count == 0:
                    self.in_sum = 0.0
            else:
                self.out_count -= 1
                self.out_sum -= amt
                if is_ext:
                    self.out_ext_count -= 1
                if self.out_cp_counts is not None:
                    cnt = self.out_cp_counts[cp_id] - 1
                    if cnt <= 0:
                        del self.out_cp_counts[cp_id]
                    else:
                        self.out_cp_counts[cp_id] = cnt
                if self.out_count == 0:
                    self.out_sum = 0.0


@dataclass
class _AccountRollingState:
    """Mutable point-in-time state for a single internal account (bounded to 7d)."""

    win_5m: _WindowState = field(default_factory=lambda: _WindowState(_WIN_5M_NS))
    win_1h: _WindowState = field(
        default_factory=lambda: _WindowState(_WIN_1H_NS, in_cp_counts={}, out_cp_counts={})
    )
    win_24h: _WindowState = field(
        default_factory=lambda: _WindowState(_WIN_24H_NS, in_cp_counts={}, out_cp_counts={})
    )
    win_7d: _WindowState = field(
        default_factory=lambda: _WindowState(_WIN_7D_NS, in_cp_counts={}, out_cp_counts={})
    )
    # Strictly chronological inflow timestamps within 24h for inflow_span_24h_min
    inflow_ts_24h: Deque[int] = field(default_factory=deque)
    # Last-seen timestamps (ns); gaps capped at 7d
    last_txn_ns: Optional[int] = None
    last_in_ns: Optional[int] = None
    last_out_ns: Optional[int] = None
    # Rolling 24h short-cycle event timestamps (ns)
    cycles_2_24h: Deque[int] = field(default_factory=deque)
    cycles_3_24h: Deque[int] = field(default_factory=deque)

    def prune_all(self, now_ns: int) -> None:
        self.win_5m.prune(now_ns)
        self.win_1h.prune(now_ns)
        self.win_24h.prune(now_ns)
        self.win_7d.prune(now_ns)
        min_24h = now_ns - _WIN_24H_NS
        while self.inflow_ts_24h and self.inflow_ts_24h[0] < min_24h:
            self.inflow_ts_24h.popleft()
        while self.cycles_2_24h and self.cycles_2_24h[0] < min_24h:
            self.cycles_2_24h.popleft()
        while self.cycles_3_24h and self.cycles_3_24h[0] < min_24h:
            self.cycles_3_24h.popleft()


@dataclass(frozen=True)
class FeatureRow:
    """One decision-time feature row paired with separate metadata."""

    meta: Dict[str, object]
    features: Dict[str, float]


@dataclass(frozen=True)
class FeatureTable:
    """Batch feature table with strictly separated allowlisted features and metadata."""

    feature_columns: Tuple[str, ...]
    features: pd.DataFrame
    meta: pd.DataFrame

    def __len__(self) -> int:
        return len(self.features)


def _ts_to_ns(ts: pd.Timestamp) -> int:
    """Convert a pandas Timestamp to UTC integer nanoseconds."""
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.value)


class PointInTimeFeatureBuilder:
    """Incremental, leak-free point-in-time feature builder.

    Both offline training table generation and online event replay call
    `observe_event(...)` on this exact class so feature definitions cannot drift.
    """

    def __init__(
        self,
        include_graph: bool = True,
        txn_only: bool = False,
    ) -> None:
        self.include_graph = bool(include_graph)
        self.txn_only = bool(txn_only)
        self.feature_columns: Tuple[str, ...] = get_feature_columns(
            include_graph=self.include_graph,
            txn_only=self.txn_only,
        )
        self._seen_txn_ids: Set[str] = set()
        self._last_ts_ns: Optional[int] = None
        self._acct_states: Dict[str, _AccountRollingState] = {}
        # Incremental graph state (bounded to 7d/24h windows; updated only for applied events)
        self._recent_edge_7d_ts: Dict[Tuple[str, str], int] = {}
        self._recent_edge_7d_prune_queue: Deque[Tuple[int, str, str]] = deque()
        self._recent_edge_ts: Dict[Tuple[str, str], int] = {}
        # Maps node -> {out_neighbor: last_ts_ns} for fast 24h 3-cycle checks
        self._recent_out_24h: Dict[str, Dict[str, int]] = {}
        self._recent_out_prune_queue: Deque[Tuple[int, str, str]] = deque()

    def _get_state(self, account_id: str) -> _AccountRollingState:
        st = self._acct_states.get(account_id)
        if st is None:
            st = _AccountRollingState()
            self._acct_states[account_id] = st
        return st

    def _prune_global_graph(self, now_ns: int) -> None:
        min_24h = now_ns - _WIN_24H_NS
        q = self._recent_out_prune_queue
        recent_out = self._recent_out_24h
        recent_edge = self._recent_edge_ts
        while q and q[0][0] < min_24h:
            ev_ns, u, v = q.popleft()
            edge_key = (u, v)
            cur_ts = recent_edge.get(edge_key)
            if cur_ts is not None and cur_ts <= ev_ns and cur_ts < min_24h:
                del recent_edge[edge_key]
                nbrs = recent_out.get(u)
                if nbrs is not None:
                    nbrs.pop(v, None)
                    if not nbrs:
                        del recent_out[u]

        min_7d = now_ns - _WIN_7D_NS
        q7 = self._recent_edge_7d_prune_queue
        edge7 = self._recent_edge_7d_ts
        while q7 and q7[0][0] < min_7d:
            ev_ns, u, v = q7.popleft()
            edge_key = (u, v)
            cur_ts = edge7.get(edge_key)
            if cur_ts is not None and cur_ts <= ev_ns and cur_ts < min_7d:
                del edge7[edge_key]

    def _record_short_cycles(self, now_ns: int, src: str, dst: str) -> None:
        if src == dst:
            return
        min_24h = now_ns - _WIN_24H_NS
        # 2-cycle: src -> dst closes dst -> src within 24h
        rev_ts = self._recent_edge_ts.get((dst, src))
        if rev_ts is not None and rev_ts >= min_24h:
            for aid in (src, dst):
                if aid in self._acct_states:
                    self._acct_states[aid].cycles_2_24h.append(now_ns)

        # 3-cycle: src -> dst closes dst -> mid -> src within 24h
        dst_out = self._recent_out_24h.get(dst)
        if dst_out:
            recent_edge = self._recent_edge_ts
            for mid, dm_ts in dst_out.items():
                if mid == src or mid == dst or dm_ts < min_24h:
                    continue
                ms_ts = recent_edge.get((mid, src))
                if ms_ts is not None and ms_ts >= min_24h:
                    for aid in (src, dst, mid):
                        st = self._acct_states.get(aid)
                        if st is not None:
                            st.cycles_3_24h.append(now_ns)

    def _extract_txn_only(
        self,
        event: TransactionEvent,
        snapshot: AccountSnapshot,
        is_in: bool,
        now_ns: int,
    ) -> Dict[str, float]:
        opened_ns = _ts_to_ns(snapshot.opened_at)
        age_hours = max(0.0, (now_ns - opened_ns) / _NS_PER_HOUR)
        ch_idx = _CHANNEL_INDEX.get(event.channel, -1)
        at_idx = _ACCT_TYPE_INDEX.get(snapshot.account_type, -1)

        feats: Dict[str, float] = {
            "amount": float(event.amount),
            "direction_is_in": 1.0 if is_in else 0.0,
        }
        for i, ch in enumerate(CANONICAL_CHANNELS):
            feats[f"channel_{ch}"] = 1.0 if i == ch_idx else 0.0
        for i, at in enumerate(CANONICAL_ACCOUNT_TYPES):
            feats[f"acct_type_{at}"] = 1.0 if i == at_idx else 0.0
        feats["balance"] = float(snapshot.balance)
        feats["account_age_hours"] = float(age_hours)
        return feats

    def _extract_full(
        self,
        event: TransactionEvent,
        snapshot: AccountSnapshot,
        st: _AccountRollingState,
        is_in: bool,
        is_external_cp: bool,
        counterparty_is_new_7d: bool,
        time_since_prev_txn_min: float,
        time_since_prev_inflow_min: float,
        time_since_prev_outflow_min: float,
        now_ns: int,
    ) -> Dict[str, float]:
        feats = self._extract_txn_only(event, snapshot, is_in, now_ns)
        amt = float(event.amount)
        bal = float(snapshot.balance)

        # Rolling windows (inclusive of current event)
        for w_name, w_state, w_minutes in (
            ("5m", st.win_5m, 5.0),
            ("1h", st.win_1h, 60.0),
            ("24h", st.win_24h, 1440.0),
            ("7d", st.win_7d, 10080.0),
        ):
            in_c = w_state.in_count
            out_c = w_state.out_count
            in_s = max(0.0, w_state.in_sum)
            out_s = max(0.0, w_state.out_sum)
            feats[f"in_count_{w_name}"] = float(in_c)
            feats[f"out_count_{w_name}"] = float(out_c)
            feats[f"txn_count_{w_name}"] = float(in_c + out_c)
            feats[f"in_sum_{w_name}"] = in_s
            feats[f"out_sum_{w_name}"] = out_s
            feats[f"net_flow_{w_name}"] = in_s - out_s
            feats[f"out_to_in_ratio_{w_name}"] = (out_s / in_s) if in_s > 0.0 else 0.0
            feats[f"velocity_per_min_{w_name}"] = (in_s + out_s) / w_minutes

        # Timing, balance ratios & bounded history
        in_c_24 = st.win_24h.in_count
        out_c_24 = st.win_24h.out_count
        in_s_24 = max(0.0, st.win_24h.in_sum)
        feats["amount_to_balance_ratio"] = amt / (bal + 1.0)
        feats["in_sum_24h_vs_balance"] = in_s_24 / (bal + 1.0)
        feats["in_mean_24h"] = (in_s_24 / in_c_24) if in_c_24 > 0 else 0.0
        feats["is_round_amount"] = 1.0 if abs(amt % 5.0) < 1e-6 else 0.0
        feats["is_external_counterparty"] = 1.0 if is_external_cp else 0.0
        feats["in_ext_frac_24h"] = (st.win_24h.in_ext_count / in_c_24) if in_c_24 > 0 else 0.0
        feats["out_ext_frac_24h"] = (st.win_24h.out_ext_count / out_c_24) if out_c_24 > 0 else 0.0
        feats["time_since_prev_txn_min"] = time_since_prev_txn_min
        feats["time_since_prev_inflow_min"] = time_since_prev_inflow_min
        feats["time_since_prev_outflow_min"] = time_since_prev_outflow_min
        if len(st.inflow_ts_24h) >= 2:
            feats["inflow_span_24h_min"] = (
                st.inflow_ts_24h[-1] - st.inflow_ts_24h[0]
            ) / _NS_PER_MIN
        else:
            feats["inflow_span_24h_min"] = 0.0

        if self.include_graph:
            in_deg_1h = len(st.win_1h.in_cp_counts) if st.win_1h.in_cp_counts else 0
            out_deg_1h = len(st.win_1h.out_cp_counts) if st.win_1h.out_cp_counts else 0
            in_deg_24h = len(st.win_24h.in_cp_counts) if st.win_24h.in_cp_counts else 0
            out_deg_24h = len(st.win_24h.out_cp_counts) if st.win_24h.out_cp_counts else 0
            in_deg_7d = len(st.win_7d.in_cp_counts) if st.win_7d.in_cp_counts else 0
            out_deg_7d = len(st.win_7d.out_cp_counts) if st.win_7d.out_cp_counts else 0
            feats["in_degree_1h"] = float(in_deg_1h)
            feats["out_degree_1h"] = float(out_deg_1h)
            feats["in_degree_24h"] = float(in_deg_24h)
            feats["out_degree_24h"] = float(out_deg_24h)
            feats["in_degree_7d"] = float(in_deg_7d)
            feats["out_degree_7d"] = float(out_deg_7d)
            feats["fan_in_out_ratio_24h"] = in_deg_24h / (out_deg_24h + 1.0)
            feats["fan_in_out_ratio_7d"] = in_deg_7d / (out_deg_7d + 1.0)
            feats["counterparty_is_new_7d"] = 1.0 if counterparty_is_new_7d else 0.0
            feats["in_repeat_sender_frac_24h"] = (
                max(0.0, 1.0 - (in_deg_24h / in_c_24)) if in_c_24 > 0 else 0.0
            )
            feats["short_cycle_2_24h"] = float(len(st.cycles_2_24h))
            feats["short_cycle_3_24h"] = float(len(st.cycles_3_24h))

        return feats

    def observe_event(
        self,
        event: TransactionEvent,
        ledger_result: LedgerResult,
        get_snapshot: Callable[[str], Optional[AccountSnapshot]],
    ) -> List[FeatureRow]:
        """Consume one public event in stream order and return affected feature rows.

        Returns an empty list for duplicate, blocked, or rejected transactions so
        rolling windows, graph counts, and duplicate replays stay exact.
        """
        if ledger_result.status != "applied":
            return []
        if event.txn_id in self._seen_txn_ids:
            return []

        now_ns = _ts_to_ns(event.timestamp)
        if self._last_ts_ns is not None and now_ns < self._last_ts_ns:
            raise ValueError(
                f"Out-of-order event {event.txn_id}: timestamp {event.timestamp} "
                f"precedes previous event timestamp"
            )
        self._last_ts_ns = now_ns
        self._seen_txn_ids.add(event.txn_id)

        src = event.source_id
        dst = event.destination_id
        amt = float(event.amount)

        src_snap = get_snapshot(src)
        dst_snap = get_snapshot(dst)
        src_internal = src_snap is not None
        dst_internal = dst_snap is not None

        if self.txn_only:
            rows: List[FeatureRow] = []
            for is_in, snap in ((False, src_snap), (True, dst_snap)):
                if snap is None:
                    continue
                feats = self._extract_txn_only(event, snap, is_in, now_ns)
                rows.append(
                    FeatureRow(
                        meta={
                            "txn_id": event.txn_id,
                            "account_id": snap.account_id,
                            "timestamp": event.timestamp,
                            "event_index": event.event_index,
                            "direction": "in" if is_in else "out",
                            "balance": float(snap.balance),
                            "account_type": snap.account_type,
                        },
                        features=feats,
                    )
                )
            return rows

        # Capture strictly-prior stats for affected internal account(s) before mutating state
        affected: List[Tuple[bool, AccountSnapshot, str, bool]] = []
        if src_snap is not None:
            affected.append((False, src_snap, dst, not dst_internal))
        if dst_snap is not None:
            affected.append((True, dst_snap, src, not src_internal))

        pre_stats: List[Tuple[_AccountRollingState, float, float, float]] = []
        for _, snap, _, _ in affected:
            st = self._get_state(snap.account_id)
            st.prune_all(now_ns)
            t_prev = (
                min(_MAX_GAP_MIN, (now_ns - st.last_txn_ns) / _NS_PER_MIN)
                if st.last_txn_ns is not None
                else -1.0
            )
            t_in = (
                min(_MAX_GAP_MIN, (now_ns - st.last_in_ns) / _NS_PER_MIN)
                if st.last_in_ns is not None
                else -1.0
            )
            t_out = (
                min(_MAX_GAP_MIN, (now_ns - st.last_out_ns) / _NS_PER_MIN)
                if st.last_out_ns is not None
                else -1.0
            )
            pre_stats.append((st, t_prev, t_in, t_out))

        counterparty_is_new_7d = False
        if self.include_graph:
            self._prune_global_graph(now_ns)
            edge_key = (src, dst)
            counterparty_is_new_7d = edge_key not in self._recent_edge_7d_ts
            # Record short cycles closed by this edge (using strictly prior 24h edges)
            self._record_short_cycles(now_ns, src, dst)
            self._recent_edge_7d_ts[edge_key] = now_ns
            self._recent_edge_7d_prune_queue.append((now_ns, src, dst))
            self._recent_edge_ts[edge_key] = now_ns
            nbrs = self._recent_out_24h.get(src)
            if nbrs is None:
                self._recent_out_24h[src] = {dst: now_ns}
            else:
                nbrs[dst] = now_ns
            self._recent_out_prune_queue.append((now_ns, src, dst))

        # Mutate per-account rolling windows once for this event
        for (is_in, _, cp_id, is_ext), (st, _, _, _) in zip(affected, pre_stats):
            entry: _WinEntry = (now_ns, is_in, amt, is_ext, cp_id)
            st.win_5m.add(entry)
            st.win_1h.add(entry)
            st.win_24h.add(entry)
            st.win_7d.add(entry)
            st.last_txn_ns = now_ns
            if is_in:
                st.last_in_ns = now_ns
                st.inflow_ts_24h.append(now_ns)
            else:
                st.last_out_ns = now_ns

        # Extract feature rows for affected internal account(s)
        rows = []
        for (is_in, snap, _, is_ext), (st, t_prev, t_in, t_out) in zip(affected, pre_stats):
            feats = self._extract_full(
                event=event,
                snapshot=snap,
                st=st,
                is_in=is_in,
                is_external_cp=is_ext,
                counterparty_is_new_7d=counterparty_is_new_7d,
                time_since_prev_txn_min=t_prev,
                time_since_prev_inflow_min=t_in,
                time_since_prev_outflow_min=t_out,
                now_ns=now_ns,
            )
            rows.append(
                FeatureRow(
                    meta={
                        "txn_id": event.txn_id,
                        "account_id": snap.account_id,
                        "timestamp": event.timestamp,
                        "event_index": event.event_index,
                        "direction": "in" if is_in else "out",
                        "balance": float(snap.balance),
                        "account_type": snap.account_type,
                    },
                    features=feats,
                )
            )
        return rows


def build_feature_table(
    sim: SimulationResult,
    include_graph: bool = True,
    txn_only: bool = False,
    transactions_override: Optional[pd.DataFrame] = None,
) -> FeatureTable:
    """Build a leak-free FeatureTable by replaying `sim` through `PointInTimeFeatureBuilder`.

    Uses the exact same `replay_events` + `PointInTimeFeatureBuilder.observe_event`
    code path as online policy evaluation (no freezes applied during feature extraction).
    """
    builder = PointInTimeFeatureBuilder(include_graph=include_graph, txn_only=txn_only)
    feat_rows: List[Dict[str, float]] = []
    meta_rows: List[Dict[str, object]] = []

    def _on_event(
        event: TransactionEvent,
        result: LedgerResult,
        get_snapshot: Callable[[str], Optional[AccountSnapshot]],
    ) -> List[str]:
        for row in builder.observe_event(event, result, get_snapshot):
            feat_rows.append(row.features)
            meta_rows.append(row.meta)
        return []

    replay_events(sim, transactions_override=transactions_override, on_event=_on_event)

    cols = list(builder.feature_columns)
    if feat_rows:
        features_df = pd.DataFrame(feat_rows, columns=cols, dtype=float)
        meta_df = pd.DataFrame(meta_rows, columns=list(META_COLUMNS))
    else:
        features_df = pd.DataFrame(columns=cols, dtype=float)
        meta_df = pd.DataFrame(columns=list(META_COLUMNS))

    return FeatureTable(
        feature_columns=builder.feature_columns,
        features=features_df,
        meta=meta_df,
    )
