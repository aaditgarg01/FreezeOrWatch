"""Explicit feature allowlist and canonical vocabularies for Freeze or Watch (v1).

No identifiers (`account_id`, `txn_id`, counterparty IDs), raw timestamps,
labels, or hidden simulator provenance fields are permitted in any feature set.
"""

from __future__ import annotations

from typing import Tuple

CANONICAL_CHANNELS: Tuple[str, ...] = (
    "ach",
    "instant_transfer",
    "card_transfer",
    "wire",
    "bill_pay",
)

CANONICAL_ACCOUNT_TYPES: Tuple[str, ...] = (
    "consumer",
    "student",
    "small_business",
)

CHANNEL_COLUMNS: Tuple[str, ...] = tuple(f"channel_{ch}" for ch in CANONICAL_CHANNELS)
ACCOUNT_TYPE_COLUMNS: Tuple[str, ...] = tuple(f"acct_type_{t}" for t in CANONICAL_ACCOUNT_TYPES)

# Single-transaction baseline features (DECISIONS.md #6, #9):
# amount, direction, channel, account_type, balance.
# (`account_age_hours` dropped after train-seed LOSO ablation; DECISIONS.md #9.)
TXN_ONLY_FEATURE_COLUMNS: Tuple[str, ...] = (
    "amount",
    "direction_is_in",
    *CHANNEL_COLUMNS,
    *ACCOUNT_TYPE_COLUMNS,
    "balance",
)

# Rolling window features (inclusive [t - W, t]) over 5m, 1h, 24h, and 7d.
ROLLING_WINDOWS: Tuple[Tuple[str, int], ...] = (
    ("5m", 5 * 60 * 1_000_000_000),
    ("1h", 60 * 60 * 1_000_000_000),
    ("24h", 24 * 60 * 60 * 1_000_000_000),
    ("7d", 7 * 24 * 60 * 60 * 1_000_000_000),
)

ROLLING_WINDOW_FEATURE_COLUMNS: Tuple[str, ...] = tuple(
    col
    for w_name, _ in ROLLING_WINDOWS
    for col in (
        f"in_count_{w_name}",
        f"out_count_{w_name}",
        f"txn_count_{w_name}",
        f"in_sum_{w_name}",
        f"out_sum_{w_name}",
        f"net_flow_{w_name}",
        f"out_to_in_ratio_{w_name}",
        f"velocity_per_min_{w_name}",
    )
)

TIMING_AND_HISTORY_FEATURE_COLUMNS: Tuple[str, ...] = (
    "amount_to_balance_ratio",
    "in_sum_24h_vs_balance",
    "in_mean_24h",
    "is_round_amount",
    "is_external_counterparty",
    "in_ext_frac_24h",
    "out_ext_frac_24h",
    "time_since_prev_txn_min",
    "time_since_prev_inflow_min",
    "time_since_prev_outflow_min",
    "inflow_span_24h_min",
)

# All non-graph features (transaction + rolling + timing/history).
NON_GRAPH_FEATURE_COLUMNS: Tuple[str, ...] = (
    *TXN_ONLY_FEATURE_COLUMNS,
    *ROLLING_WINDOW_FEATURE_COLUMNS,
    *TIMING_AND_HISTORY_FEATURE_COLUMNS,
)

# Incremental directed-graph features (fixed 7d / 24h / 1h windows; no cumulative history).
GRAPH_FEATURE_COLUMNS: Tuple[str, ...] = (
    "in_degree_1h",
    "out_degree_1h",
    "in_degree_24h",
    "out_degree_24h",
    "in_degree_7d",
    "out_degree_7d",
    "fan_in_out_ratio_24h",
    "fan_in_out_ratio_7d",
    "counterparty_is_new_7d",
    "in_repeat_sender_frac_24h",
    "short_cycle_2_24h",
    "short_cycle_3_24h",
)

# Full allowlist (default: include_graph=True).
FEATURE_COLUMNS: Tuple[str, ...] = (
    *NON_GRAPH_FEATURE_COLUMNS,
    *GRAPH_FEATURE_COLUMNS,
)

# Columns that must never appear in any feature matrix.
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "account_id",
        "txn_id",
        "source_id",
        "destination_id",
        "timestamp",
        "opened_at",
        "frozen",
        "frozen_at",
        "event_index",
        "direction",
        "channel",
        "account_type",
        "bank_id",
        "is_mule",
        "is_stolen",
        "scenario_id",
        "known_at",
        "first_stolen_inflow_at",
        "pattern_type",
        "stolen_balance",
        "stolen_outflow",
    }
)

# Metadata columns kept strictly separate from feature matrices for joins/logging.
META_COLUMNS: Tuple[str, ...] = (
    "txn_id",
    "account_id",
    "timestamp",
    "event_index",
    "direction",
    "balance",
    "account_type",
)


def get_feature_columns(
    include_graph: bool = True,
    txn_only: bool = False,
) -> Tuple[str, ...]:
    """Return the explicit allowlist of feature column names for the chosen mode."""
    if txn_only:
        return TXN_ONLY_FEATURE_COLUMNS
    if include_graph:
        return FEATURE_COLUMNS
    return NON_GRAPH_FEATURE_COLUMNS
