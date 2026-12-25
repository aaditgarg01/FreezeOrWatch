"""Seeded, config-driven transaction stream generator (v1).

Generates:
- Normal behaviour: salaries, bills, merchant spend, peer transfers, normal
  external transfers, and legitimate fast pass-through (rent splitting / shared
  pools / freelance payouts) overlapping with mule activity.
- One mule pattern: fan-in then cash-out.

Anti-shortcut design (docs/DECISIONS.md):
- Zero mule-only channels or external destinations/sources.
- Mule accounts are sampled uniformly from the internal account pool (no ID or
  account-age shortcut).
- Overlapping amount rounding, channel weights, sender counts, and dwell times
  between normal fast pass-through and mule scenarios.
- `labels` and `txn_provenance` are returned in separate tables isolated from
  the public `transactions` stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from simulator.config import SimulatorConfig, compute_config_hash
from simulator.ledger import Ledger, from_cents, to_cents


@dataclass(frozen=True)
class SimulationResult:
    """Output of a single seeded simulation world."""

    seed: int
    config_hash: str
    accounts: pd.DataFrame
    transactions: pd.DataFrame
    labels: pd.DataFrame
    txn_provenance: pd.DataFrame
    initial_balances_cents: Dict[str, int]
    external_sources: Tuple[str, ...]
    external_dests: Tuple[str, ...]


def _sample_amount(
    rng: np.random.Generator,
    low: float,
    high: float,
    round_prob: float = 0.35,
) -> float:
    """Sample a positive USD amount with a realistic mix of round & non-round cents."""
    # Log-uniform draw gives more natural payment-size skew than pure uniform.
    val = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    if rng.random() < round_prob:
        step = 5.0 if rng.random() < 0.6 else 10.0
        val = max(low, round(val / step) * step)
    return from_cents(max(100, to_cents(val)))


def _split_amount_cents(rng: np.random.Generator, total_cents: int, legs: int) -> List[int]:
    """Split an integer cent amount into `legs` positive parts summing to `total_cents`."""
    if legs <= 1 or total_cents < legs:
        return [total_cents]
    raw_weights = rng.dirichlet(np.ones(legs) * 2.0)
    parts = [max(1, int(round(w * total_cents))) for w in raw_weights]
    diff = total_cents - sum(parts)
    parts[0] += diff
    if parts[0] <= 0:
        base, rem = divmod(total_cents, legs)
        parts = [base + (1 if i < rem else 0) for i in range(legs)]
    return parts


def _normalize_weights(weights: Dict[str, float], channels: List[str]) -> np.ndarray:
    arr = np.array([weights.get(ch, 0.0) for ch in channels], dtype=float)
    return arr / arr.sum()


def generate_simulation(config: SimulatorConfig, seed: int) -> SimulationResult:
    """Generate a deterministic simulated world fixed by `(config, seed)`."""
    rng = np.random.default_rng(seed)
    config_hash = compute_config_hash(config)

    start_ts = pd.Timestamp(config.sim_start_time)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    horizon_seconds = float(config.horizon_days * 86400)

    pop = config.population
    norm = config.normal
    mule_cfg = config.mule

    channels = list(pop.channels)
    ext_sources = tuple(f"ext_src_{i:03d}" for i in range(pop.num_external_sources))
    ext_dests = tuple(f"ext_dst_{i:03d}" for i in range(pop.num_external_dests))

    # --- 1. Generate internal accounts ---
    acct_types = list(pop.account_type_weights.keys())
    acct_type_probs = np.array([pop.account_type_weights[t] for t in acct_types], dtype=float)
    acct_type_probs = acct_type_probs / acct_type_probs.sum()

    account_ids = [f"acct_{i:05d}" for i in range(pop.num_accounts)]
    chosen_types = rng.choice(acct_types, size=pop.num_accounts, p=acct_type_probs)
    chosen_banks = rng.choice(pop.bank_ids, size=pop.num_accounts)
    age_days = rng.integers(
        pop.account_age_days_min, pop.account_age_days_max + 1, size=pop.num_accounts
    )
    opened_at_list = [start_ts - pd.Timedelta(days=int(d)) for d in age_days]

    initial_balances_cents: Dict[str, int] = {}
    for aid, atype in zip(account_ids, chosen_types):
        mu, sigma = pop.initial_balance_params[str(atype)]
        bal = float(rng.lognormal(mean=mu, sigma=sigma))
        initial_balances_cents[aid] = to_cents(max(100.0, bal))

    accounts_df = pd.DataFrame(
        {
            "account_id": account_ids,
            "opened_at": opened_at_list,
            "account_type": [str(t) for t in chosen_types],
            "bank_id": [str(b) for b in chosen_banks],
        }
    )

    # Tuple layout before assigning txn_id:
    # (timestamp_ns_offset, tiebreak, source_id, dest_id, amount, channel, is_stolen, scenario_id, pattern_type)
    events: List[Tuple[float, int, str, str, float, str, bool, Optional[str], str]] = []
    tie_counter = 0

    def add_event(
        offset_sec: float,
        src: str,
        dst: str,
        amount: float,
        channel: str,
        is_stolen: bool,
        scenario_id: Optional[str],
        pattern_type: str,
    ) -> None:
        nonlocal tie_counter
        if offset_sec < 0 or offset_sec >= horizon_seconds:
            return
        amt_cents = to_cents(amount)
        if amt_cents <= 0:
            return
        events.append(
            (offset_sec, tie_counter, src, dst, from_cents(amt_cents), channel, is_stolen, scenario_id, pattern_type)
        )
        tie_counter += 1

    # Shared channel weight mixes across normal flows (every channel used by normal & mule)
    salary_ch_probs = _normalize_weights(
        {"ach": 0.65, "wire": 0.15, "instant_transfer": 0.12, "card_transfer": 0.05, "bill_pay": 0.03},
        channels,
    )
    bill_ch_probs = _normalize_weights(
        {"bill_pay": 0.50, "ach": 0.30, "card_transfer": 0.12, "instant_transfer": 0.05, "wire": 0.03},
        channels,
    )
    merchant_ch_probs = _normalize_weights(
        {"card_transfer": 0.62, "instant_transfer": 0.22, "ach": 0.08, "bill_pay": 0.06, "wire": 0.02},
        channels,
    )
    peer_ch_probs = _normalize_weights(
        {"instant_transfer": 0.45, "card_transfer": 0.25, "ach": 0.20, "wire": 0.07, "bill_pay": 0.03},
        channels,
    )
    ext_out_ch_probs = _normalize_weights(
        {"ach": 0.30, "instant_transfer": 0.30, "wire": 0.20, "card_transfer": 0.14, "bill_pay": 0.06},
        channels,
    )
    mule_fanin_ch_probs = _normalize_weights(mule_cfg.fanin_channel_weights, channels)
    mule_cashout_ch_probs = _normalize_weights(mule_cfg.cashout_channel_weights, channels)

    # Sparse social graph per account for realistic repeated peer counterparties
    peer_neighbors: Dict[str, List[str]] = {}
    acct_arr = np.array(account_ids)
    for i, aid in enumerate(account_ids):
        k = int(rng.integers(3, 9))
        choices = rng.choice(pop.num_accounts - 1, size=k, replace=False)
        neighbors = [account_ids[int(c) if int(c) < i else int(c) + 1] for c in choices]
        peer_neighbors[aid] = neighbors

    # --- 2. Normal background behaviour (generated for ALL accounts incl. future mules) ---
    for aid, atype in zip(account_ids, chosen_types):
        atype_str = str(atype)

        # 2a. Salaries / revenue deposits (biweekly)
        if rng.random() < norm.salary_prob_by_type.get(atype_str, 0.7):
            mu, sigma = norm.salary_amount_params[atype_str]
            base_day = float(rng.uniform(0.0, 14.0))
            while base_day < config.horizon_days:
                amt = from_cents(max(5000, to_cents(float(rng.lognormal(mu, sigma)))))
                src = str(ext_sources[int(rng.integers(0, len(ext_sources)))])
                ch = str(rng.choice(channels, p=salary_ch_probs))
                add_event(base_day * 86400.0, src, aid, amt, ch, False, None, "salary")
                base_day += 14.0 + float(rng.uniform(-0.5, 0.5))

        # 2b. Bills (to shared external destinations)
        n_bills = int(rng.poisson(norm.bill_rate_per_day * config.horizon_days))
        for _ in range(n_bills):
            t_sec = float(rng.uniform(0.0, horizon_seconds))
            dst = str(ext_dests[int(rng.integers(0, len(ext_dests)))])
            amt = _sample_amount(rng, 25.0, 650.0, round_prob=0.25)
            ch = str(rng.choice(channels, p=bill_ch_probs))
            add_event(t_sec, aid, dst, amt, ch, False, None, "bill")

        # 2c. Merchant spend (to shared external destinations)
        n_merch = int(rng.poisson(norm.merchant_rate_per_day * config.horizon_days))
        for _ in range(n_merch):
            t_sec = float(rng.uniform(0.0, horizon_seconds))
            dst = str(ext_dests[int(rng.integers(0, len(ext_dests)))])
            amt = _sample_amount(rng, 8.0, 260.0, round_prob=0.15)
            ch = str(rng.choice(channels, p=merchant_ch_probs))
            add_event(t_sec, aid, dst, amt, ch, False, None, "merchant")

        # 2d. Normal external outbound transfers (same ext_dest pool & channels as cash-out)
        n_ext_out = int(rng.poisson(norm.normal_external_out_rate_per_day * config.horizon_days))
        for _ in range(n_ext_out):
            t_sec = float(rng.uniform(0.0, horizon_seconds))
            dst = str(ext_dests[int(rng.integers(0, len(ext_dests)))])
            amt = _sample_amount(rng, 80.0, 2200.0, round_prob=0.35)
            ch = str(rng.choice(channels, p=ext_out_ch_probs))
            add_event(t_sec, aid, dst, amt, ch, False, None, "normal_external")

        # 2e. Peer-to-peer transfers (internal-to-internal)
        n_peer = int(rng.poisson(norm.peer_rate_per_day * config.horizon_days))
        neighbors = peer_neighbors[aid]
        for _ in range(n_peer):
            t_sec = float(rng.uniform(0.0, horizon_seconds))
            dst = neighbors[int(rng.integers(0, len(neighbors)))]
            amt = _sample_amount(rng, 15.0, 600.0, round_prob=0.40)
            ch = str(rng.choice(channels, p=peer_ch_probs))
            add_event(t_sec, aid, dst, amt, ch, False, None, "peer")

    # --- 3. Select mule accounts uniformly at random (no ID or age shortcut) ---
    scale_factor = config.horizon_days / 30.0
    num_mules = min(
        pop.num_accounts // 5,
        int(round(mule_cfg.num_scenarios_per_30d * scale_factor)),
    )
    mule_indices = rng.choice(pop.num_accounts, size=num_mules, replace=False)
    mule_account_set = {account_ids[int(i)] for i in mule_indices}
    non_mule_ids = [aid for aid in account_ids if aid not in mule_account_set]

    # --- 4. Legitimate fast pass-through (rent splitting / shared pools / freelance payouts) ---
    num_pass_through = int(round(norm.pass_through_events_per_30d * scale_factor))
    for _ in range(num_pass_through):
        target = non_mule_ids[int(rng.integers(0, len(non_mule_ids)))]
        start_sec = float(rng.uniform(0.1 * 86400.0, max(0.2 * 86400.0, horizon_seconds - 12 * 3600.0)))
        n_senders = int(rng.integers(norm.pass_through_senders_min, norm.pass_through_senders_max + 1))
        span_sec = float(
            rng.uniform(
                norm.pass_through_inflow_span_minutes_min,
                norm.pass_through_inflow_span_minutes_max,
            )
            * 60.0
        )
        # Pick distinct internal senders when possible
        internal_candidates = [a for a in non_mule_ids if a != target]
        chosen_internal = rng.choice(internal_candidates, size=n_senders, replace=False)

        inflow_offsets = np.sort(rng.uniform(0.0, span_sec, size=n_senders))
        total_in_cents = 0
        for s_idx, dt_sec in enumerate(inflow_offsets):
            if rng.random() < norm.pass_through_external_sender_prob:
                src = str(ext_sources[int(rng.integers(0, len(ext_sources)))])
            else:
                src = str(chosen_internal[s_idx])
            amt = _sample_amount(rng, norm.pass_through_amount_min, norm.pass_through_amount_max, round_prob=0.35)
            ch = str(rng.choice(channels, p=mule_fanin_ch_probs))
            add_event(start_sec + float(dt_sec), src, target, amt, ch, False, None, "rent_split_in")
            total_in_cents += to_cents(amt)

        dwell_sec = float(
            rng.uniform(norm.pass_through_dwell_minutes_min, norm.pass_through_dwell_minutes_max) * 60.0
        )
        payout_frac = float(rng.uniform(norm.pass_through_payout_frac_min, norm.pass_through_payout_frac_max))
        payout_total_cents = max(100, int(round(total_in_cents * payout_frac)))
        legs = int(rng.integers(norm.pass_through_payout_legs_min, norm.pass_through_payout_legs_max + 1))
        leg_amounts = _split_amount_cents(rng, payout_total_cents, legs)
        payout_base_sec = start_sec + float(inflow_offsets[-1]) + dwell_sec
        for l_idx, leg_c in enumerate(leg_amounts):
            if rng.random() < norm.pass_through_external_payout_prob:
                dst = str(ext_dests[int(rng.integers(0, len(ext_dests)))])
            else:
                dst = str(internal_candidates[int(rng.integers(0, len(internal_candidates)))])
            ch = str(rng.choice(channels, p=mule_cashout_ch_probs))
            leg_sec = payout_base_sec + l_idx * float(rng.uniform(60.0, 900.0))
            add_event(leg_sec, target, dst, from_cents(leg_c), ch, False, None, "rent_split_out")

    # --- 5. Mule scenarios (v1: fan-in then cash-out) ---
    # Stratified across the horizon so train / cal / test windows each get healthy prevalence.
    label_rows: Dict[str, Dict[str, object]] = {
        aid: {
            "account_id": aid,
            "is_mule": False,
            "scenario_id": None,
            "known_at": pd.NaT,
            "first_stolen_inflow_at": pd.NaT,
        }
        for aid in account_ids
    }

    mule_list = [account_ids[int(i)] for i in mule_indices]
    rng.shuffle(mule_list)
    if num_mules > 0:
        min_start_sec = 0.25 * 86400.0
        max_start_sec = max(min_start_sec + 3600.0, horizon_seconds - 16 * 3600.0)
        slot_width = (max_start_sec - min_start_sec) / num_mules

        for s_idx, mule_aid in enumerate(mule_list):
            scenario_id = f"mule_fanin_{s_idx:04d}"
            slot_low = min_start_sec + s_idx * slot_width
            slot_high = slot_low + slot_width
            start_sec = float(rng.uniform(slot_low, slot_high))

            n_senders = int(rng.integers(mule_cfg.senders_min, mule_cfg.senders_max + 1))
            span_sec = float(
                rng.uniform(mule_cfg.inflow_span_minutes_min, mule_cfg.inflow_span_minutes_max) * 60.0
            )
            feeder_candidates = [a for a in non_mule_ids if a != mule_aid]
            chosen_feeders = rng.choice(feeder_candidates, size=n_senders, replace=False)

            inflow_offsets = np.sort(rng.uniform(0.0, span_sec, size=n_senders))
            first_stolen_ts: Optional[pd.Timestamp] = None
            total_stolen_cents = 0

            for f_idx, dt_sec in enumerate(inflow_offsets):
                ev_sec = start_sec + float(dt_sec)
                if rng.random() < mule_cfg.external_sender_prob:
                    src = str(ext_sources[int(rng.integers(0, len(ext_sources)))])
                else:
                    src = str(chosen_feeders[f_idx])
                amt = _sample_amount(rng, mule_cfg.amount_min, mule_cfg.amount_max, round_prob=0.35)
                ch = str(rng.choice(channels, p=mule_fanin_ch_probs))
                add_event(ev_sec, src, mule_aid, amt, ch, True, scenario_id, "mule_fanin")
                total_stolen_cents += to_cents(amt)
                ev_ts = start_ts + pd.Timedelta(seconds=ev_sec)
                if first_stolen_ts is None or ev_ts < first_stolen_ts:
                    first_stolen_ts = ev_ts

            dwell_sec = float(rng.uniform(mule_cfg.dwell_minutes_min, mule_cfg.dwell_minutes_max) * 60.0)
            cashout_frac = float(rng.uniform(mule_cfg.cashout_frac_min, mule_cfg.cashout_frac_max))
            cashout_total_cents = max(100, int(round(total_stolen_cents * cashout_frac)))
            legs = int(rng.integers(mule_cfg.cashout_legs_min, mule_cfg.cashout_legs_max + 1))
            leg_amounts = _split_amount_cents(rng, cashout_total_cents, legs)
            cashout_base_sec = start_sec + float(inflow_offsets[-1]) + dwell_sec

            for l_idx, leg_c in enumerate(leg_amounts):
                # Shared external destinations — never mule-only sinks!
                dst = str(ext_dests[int(rng.integers(0, len(ext_dests)))])
                ch = str(rng.choice(channels, p=mule_cashout_ch_probs))
                leg_sec = cashout_base_sec + l_idx * float(rng.uniform(60.0, 900.0))
                add_event(leg_sec, mule_aid, dst, from_cents(leg_c), ch, False, scenario_id, "mule_cashout")

            known_at = (
                first_stolen_ts + pd.Timedelta(hours=mule_cfg.label_delay_hours)
                if first_stolen_ts is not None
                else pd.NaT
            )
            label_rows[mule_aid] = {
                "account_id": mule_aid,
                "is_mule": True,
                "scenario_id": scenario_id,
                "known_at": known_at,
                "first_stolen_inflow_at": first_stolen_ts,
            }

    # --- 6. Sort strictly in time order and assign non-leaking sequential txn_ids ---
    events.sort(key=lambda e: (e[0], e[1]))

    txn_rows = []
    prov_rows = []
    for idx, (offset_sec, _, src, dst, amt, ch, is_stolen, scenario_id, pattern_type) in enumerate(events):
        txn_id = f"txn_{seed}_{idx:07d}"
        ts = start_ts + pd.Timedelta(seconds=offset_sec)
        txn_rows.append(
            {
                "txn_id": txn_id,
                "timestamp": ts,
                "source_id": src,
                "destination_id": dst,
                "amount": amt,
                "channel": ch,
            }
        )
        prov_rows.append(
            {
                "txn_id": txn_id,
                "is_stolen": is_stolen,
                "scenario_id": scenario_id,
                "pattern_type": pattern_type,
            }
        )

    transactions_df = pd.DataFrame(txn_rows)
    provenance_df = pd.DataFrame(prov_rows)

    # Sync each mule's first_stolen_inflow_at to the ACTUAL first *applied*
    # stolen inflow on an unfrozen reference ledger (so rejected underfunded
    # feeder attempts never prematurely mark a mule as positive).
    ref_ledger = Ledger(accounts_df, initial_balances_cents)
    for txn_row, prov_row in zip(txn_rows, prov_rows):
        ref_ledger.apply_transaction(
            txn_id=txn_row["txn_id"],
            timestamp=txn_row["timestamp"],
            source_id=txn_row["source_id"],
            destination_id=txn_row["destination_id"],
            amount=txn_row["amount"],
            is_stolen=prov_row["is_stolen"],
        )
    ref_ledger.assert_invariants()
    ref_metrics = ref_ledger.get_hidden_account_metrics().set_index("account_id")
    label_delay = pd.Timedelta(hours=mule_cfg.label_delay_hours)
    for aid, row in label_rows.items():
        if row["is_mule"]:
            actual_first = ref_metrics.loc[aid, "first_stolen_inflow_at"]
            row["first_stolen_inflow_at"] = actual_first
            row["known_at"] = actual_first + label_delay if pd.notna(actual_first) else pd.NaT

    labels_df = pd.DataFrame([label_rows[aid] for aid in account_ids])
    labels_df["known_at"] = pd.to_datetime(labels_df["known_at"], utc=True)
    labels_df["first_stolen_inflow_at"] = pd.to_datetime(
        labels_df["first_stolen_inflow_at"], utc=True
    )

    return SimulationResult(
        seed=seed,
        config_hash=config_hash,
        accounts=accounts_df,
        transactions=transactions_df,
        labels=labels_df,
        txn_provenance=provenance_df,
        initial_balances_cents=initial_balances_cents,
        external_sources=ext_sources,
        external_dests=ext_dests,
    )
