"""Unit tests for features.schema and features.builder (anti-leakage & correctness)."""

from __future__ import annotations

import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from features import (
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    GRAPH_FEATURE_COLUMNS,
    NON_GRAPH_FEATURE_COLUMNS,
    TXN_ONLY_FEATURE_COLUMNS,
    PointInTimeFeatureBuilder,
    build_feature_table,
    get_feature_columns,
)
from simulator.config import SimulatorConfig, load_config
from simulator.generator import SimulationResult, generate_simulation
from simulator.runner import replay_events

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "v1_default.yaml"


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cfg = load_config(CONFIG_PATH)
        raw = cfg.model_dump()
        raw["population"]["num_accounts"] = 200
        raw["normal"]["pass_through_events_per_30d"] = 30
        raw["mule"]["num_scenarios_per_30d"] = 16
        cls.small_cfg = SimulatorConfig.model_validate(raw)
        cls.sim = generate_simulation(cls.small_cfg, seed=100)

    def test_allowlists_exclude_forbidden_fields_and_values_are_finite(self) -> None:
        for cols in (
            FEATURE_COLUMNS,
            NON_GRAPH_FEATURE_COLUMNS,
            TXN_ONLY_FEATURE_COLUMNS,
            GRAPH_FEATURE_COLUMNS,
        ):
            self.assertEqual(len(cols), len(set(cols)), "Duplicate column name in allowlist")
            self.assertTrue(
                set(cols).isdisjoint(FORBIDDEN_FEATURE_COLUMNS),
                f"Forbidden columns leaked: {set(cols) & FORBIDDEN_FEATURE_COLUMNS}",
            )
            # Ensure no cumulative count/degree/edge features remain
            cum_cols = [c for c in cols if c.endswith("_cum") or c.startswith("prior_")]
            self.assertEqual(cum_cols, [], f"Cumulative features found: {cum_cols}")
            self.assertNotIn("counterparty_is_new", cols)
            # Dropped after LOSO ablation (DECISIONS.md #9)
            self.assertNotIn("account_age_hours", cols)

        ft = build_feature_table(self.sim, include_graph=True)
        self.assertEqual(tuple(ft.features.columns), FEATURE_COLUMNS)
        self.assertTrue(set(ft.features.columns).isdisjoint(FORBIDDEN_FEATURE_COLUMNS))
        self.assertGreater(len(ft.features), 0)
        self.assertTrue(np.isfinite(ft.features.to_numpy(dtype=float)).all())
        self.assertTrue(
            set(ft.features.columns).isdisjoint({"account_id", "txn_id", "timestamp", "is_mule"})
        )

    def test_future_events_changed_or_added_leave_past_features_identical(self) -> None:
        full_ft = build_feature_table(self.sim, include_graph=True)
        txns = self.sim.transactions.sort_values("timestamp").reset_index(drop=True)
        cut_idx = len(txns) // 2
        cut_ts = txns.loc[cut_idx, "timestamp"]

        # 1. Truncated stream ending strictly at cut_ts
        trunc_txns = txns[txns["timestamp"] <= cut_ts].copy()
        trunc_ft = build_feature_table(
            self.sim, include_graph=True, transactions_override=trunc_txns
        )

        # 2. Mutated future events + synthetic future burst appended after cut_ts
        mutated_txns = txns.copy()
        future_mask = mutated_txns["timestamp"] > cut_ts
        mutated_txns.loc[future_mask, "amount"] = mutated_txns.loc[future_mask, "amount"] * 3.7 + 50.0
        mutated_txns.loc[future_mask, "channel"] = "wire"

        accts = list(self.sim.accounts["account_id"].iloc[:10])
        extra_rows = []
        for i in range(100):
            extra_rows.append(
                {
                    "txn_id": f"future_inj_{i:04d}",
                    "timestamp": cut_ts + pd.Timedelta(seconds=60 + i * 30),
                    "source_id": accts[i % len(accts)],
                    "destination_id": accts[(i + 1) % len(accts)],
                    "amount": 500.0 + i,
                    "channel": "instant_transfer",
                }
            )
        mutated_plus_extra = pd.concat(
            [mutated_txns, pd.DataFrame(extra_rows)], ignore_index=True
        )
        mutated_ft = build_feature_table(
            self.sim, include_graph=True, transactions_override=mutated_plus_extra
        )

        def _past_slice(ft):
            mask = ft.meta["timestamp"] <= cut_ts
            return ft.features.loc[mask].reset_index(drop=True), ft.meta.loc[mask].reset_index(
                drop=True
            )

        full_x, full_m = _past_slice(full_ft)
        trunc_x, trunc_m = _past_slice(trunc_ft)
        mut_x, mut_m = _past_slice(mutated_ft)

        pd.testing.assert_frame_equal(full_x, trunc_x, rtol=0.0, atol=0.0)
        pd.testing.assert_frame_equal(full_x, mut_x, rtol=0.0, atol=0.0)
        pd.testing.assert_frame_equal(full_m, trunc_m)
        pd.testing.assert_frame_equal(full_m, mut_m)

    def test_duplicate_events_do_not_change_features(self) -> None:
        base_ft = build_feature_table(self.sim, include_graph=True)

        # Duplicate 100 events scattered across the stream (both same-time and later copies)
        txns = self.sim.transactions
        dups_same_ts = txns.iloc[:: max(1, len(txns) // 50)].copy()
        dups_later_ts = txns.iloc[1 :: max(1, len(txns) // 50)].copy()
        dups_later_ts["timestamp"] = dups_later_ts["timestamp"] + pd.Timedelta(minutes=15)
        with_dups = pd.concat([txns, dups_same_ts, dups_later_ts], ignore_index=True)

        dup_ft = build_feature_table(
            self.sim, include_graph=True, transactions_override=with_dups
        )

        pd.testing.assert_frame_equal(base_ft.features, dup_ft.features, rtol=0.0, atol=0.0)
        # Join keys, timestamps, directions, balances must match (event_index shifts with dups)
        meta_cols = [c for c in base_ft.meta.columns if c != "event_index"]
        pd.testing.assert_frame_equal(base_ft.meta[meta_cols], dup_ft.meta[meta_cols])

    def test_same_seed_gives_identical_output(self) -> None:
        sim_a = generate_simulation(self.small_cfg, seed=101)
        sim_b = generate_simulation(self.small_cfg, seed=101)
        ft_a = build_feature_table(sim_a, include_graph=True)
        ft_b = build_feature_table(sim_b, include_graph=True)

        pd.testing.assert_frame_equal(ft_a.features, ft_b.features, rtol=0.0, atol=0.0)
        pd.testing.assert_frame_equal(ft_a.meta, ft_b.meta)

    def test_graph_toggle_and_txn_only_modes(self) -> None:
        ft_full = build_feature_table(self.sim, include_graph=True, txn_only=False)
        ft_nograph = build_feature_table(self.sim, include_graph=False, txn_only=False)
        ft_txn = build_feature_table(self.sim, include_graph=True, txn_only=True)

        self.assertEqual(tuple(ft_nograph.features.columns), get_feature_columns(False, False))
        self.assertEqual(tuple(ft_txn.features.columns), get_feature_columns(True, True))
        self.assertTrue(set(ft_nograph.features.columns).isdisjoint(GRAPH_FEATURE_COLUMNS))
        self.assertEqual(tuple(ft_txn.features.columns), TXN_ONLY_FEATURE_COLUMNS)

        pd.testing.assert_frame_equal(
            ft_nograph.features,
            ft_full.features[list(NON_GRAPH_FEATURE_COLUMNS)],
            rtol=0.0,
            atol=0.0,
        )
        pd.testing.assert_frame_equal(
            ft_txn.features,
            ft_full.features[list(TXN_ONLY_FEATURE_COLUMNS)],
            rtol=0.0,
            atol=0.0,
        )

    def test_single_code_path_online_replay_matches_batch(self) -> None:
        batch_ft = build_feature_table(self.sim, include_graph=True)

        builder = PointInTimeFeatureBuilder(include_graph=True)
        online_feats = []
        online_meta = []

        def on_event(event, result, get_snapshot):
            for row in builder.observe_event(event, result, get_snapshot):
                online_feats.append(row.features)
                online_meta.append(row.meta)
            return []

        replay_events(self.sim, on_event=on_event)
        online_x = pd.DataFrame(online_feats, columns=list(FEATURE_COLUMNS), dtype=float)
        online_m = pd.DataFrame(online_meta)

        pd.testing.assert_frame_equal(batch_ft.features, online_x, rtol=0.0, atol=0.0)
        pd.testing.assert_frame_equal(batch_ft.meta, online_m)

    def test_incremental_graph_matches_networkx_reference(self) -> None:
        t0 = pd.Timestamp("2026-01-01T00:00:00Z")
        accounts = pd.DataFrame(
            [
                {"account_id": aid, "opened_at": t0 - pd.Timedelta(days=30), "account_type": "consumer", "bank_id": "bank_a"}
                for aid in ("A", "B", "C", "D")
            ]
        )
        init_bal = {aid: 100_000 for aid in ("A", "B", "C", "D")}
        # Edge sequence with a 2-cycle (A->B->A), 3-cycle (B->C->D->B), >24h expiry, and >7d expiry
        edges = [
            ("t1", 0, "A", "B", 100.0),
            ("t2", 10, "B", "A", 90.0),   # closes 2-cycle A<->B
            ("t3", 20, "B", "C", 80.0),
            ("t4", 30, "C", "D", 70.0),
            ("t5", 40, "D", "B", 60.0),   # closes 3-cycle B->C->D->B
            ("t6", 50, "A", "B", 50.0),   # repeated edge (not new in 7d; closes 2-cycle with t2)
            ("t7", 25 * 60, "A", "B", 40.0),  # >24h later: 24h cycles expired; still in 7d window
            ("t8", 9 * 24 * 60, "A", "B", 30.0),  # >7d later: 7d degree/edge expired -> new again
        ]
        txns = pd.DataFrame(
            [
                {
                    "txn_id": tid,
                    "timestamp": t0 + pd.Timedelta(minutes=m),
                    "source_id": s,
                    "destination_id": d,
                    "amount": amt,
                    "channel": "instant_transfer",
                }
                for tid, m, s, d, amt in edges
            ]
        )
        prov = pd.DataFrame(
            [
                {"txn_id": tid, "is_stolen": False, "scenario_id": None, "pattern_type": "peer"}
                for tid, *_ in edges
            ]
        )
        labels = pd.DataFrame(
            [
                {"account_id": aid, "is_mule": False, "scenario_id": None, "known_at": pd.NaT, "first_stolen_inflow_at": pd.NaT}
                for aid in ("A", "B", "C", "D")
            ]
        )
        syn_sim = SimulationResult(
            seed=0,
            config_hash="synthetic",
            accounts=accounts,
            transactions=txns,
            labels=labels,
            txn_provenance=prov,
            initial_balances_cents=init_bal,
            external_sources=(),
            external_dests=(),
        )
        ft = build_feature_table(syn_sim, include_graph=True)

        # Reference NetworkX checks over events <= t (7d and 24h rolling windows)
        seen_history = []
        cycles2_ts: dict[str, list[pd.Timestamp]] = {aid: [] for aid in ("A", "B", "C", "D")}
        cycles3_ts: dict[str, list[pd.Timestamp]] = {aid: [] for aid in ("A", "B", "C", "D")}

        for tid, m, u, v, _ in edges:
            ts = t0 + pd.Timedelta(minutes=m)
            cutoff_24h = ts - pd.Timedelta(hours=24)
            cutoff_7d = ts - pd.Timedelta(days=7)
            # Build 24h and 7d prior graphs from strictly earlier events
            win_prior_24h = nx.DiGraph()
            win_prior_7d = nx.DiGraph()
            for p_ts, pu, pv in seen_history:
                if p_ts >= cutoff_24h:
                    win_prior_24h.add_edge(pu, pv)
                if p_ts >= cutoff_7d:
                    win_prior_7d.add_edge(pu, pv)
            if win_prior_24h.has_edge(v, u):
                cycles2_ts[u].append(ts)
                cycles2_ts[v].append(ts)
            if win_prior_24h.has_node(v) and win_prior_24h.has_node(u):
                for mid in win_prior_24h.successors(v):
                    if mid not in (u, v) and win_prior_24h.has_edge(mid, u):
                        for aid in (u, v, mid):
                            cycles3_ts[aid].append(ts)

            is_new_7d = not win_prior_7d.has_edge(u, v)
            seen_history.append((ts, u, v))
            win_now_24h = nx.DiGraph()
            win_now_7d = nx.DiGraph()
            for p_ts, pu, pv in seen_history:
                if p_ts >= cutoff_24h:
                    win_now_24h.add_edge(pu, pv)
                if p_ts >= cutoff_7d:
                    win_now_7d.add_edge(pu, pv)

            for aid in (u, v):
                idx = ft.meta.index[(ft.meta["txn_id"] == tid) & (ft.meta["account_id"] == aid)][0]
                row = ft.features.loc[idx]
                self.assertEqual(row["in_degree_7d"], float(win_now_7d.in_degree(aid)))
                self.assertEqual(row["out_degree_7d"], float(win_now_7d.out_degree(aid)))
                self.assertAlmostEqual(
                    row["fan_in_out_ratio_7d"],
                    win_now_7d.in_degree(aid) / (win_now_7d.out_degree(aid) + 1.0),
                )
                self.assertEqual(row["in_degree_24h"], float(win_now_24h.in_degree(aid)))
                self.assertEqual(row["out_degree_24h"], float(win_now_24h.out_degree(aid)))
                self.assertEqual(row["counterparty_is_new_7d"], 1.0 if is_new_7d else 0.0)
                exp_c2 = sum(1 for c_ts in cycles2_ts[aid] if c_ts >= cutoff_24h)
                exp_c3 = sum(1 for c_ts in cycles3_ts[aid] if c_ts >= cutoff_24h)
                self.assertEqual(row["short_cycle_2_24h"], float(exp_c2))
                self.assertEqual(row["short_cycle_3_24h"], float(exp_c3))

        # Check dwell time on t2 (B sends 10m after receiving from A in t1)
        b_t2_idx = ft.meta.index[(ft.meta["txn_id"] == "t2") & (ft.meta["account_id"] == "B")][0]
        self.assertAlmostEqual(ft.features.loc[b_t2_idx, "time_since_prev_inflow_min"], 10.0)
        # First event for A has no prior txn sentinel (-1.0) and txn_count_7d == 1 (inclusive)
        a_t1_idx = ft.meta.index[(ft.meta["txn_id"] == "t1") & (ft.meta["account_id"] == "A")][0]
        self.assertEqual(ft.features.loc[a_t1_idx, "time_since_prev_txn_min"], -1.0)
        self.assertEqual(ft.features.loc[a_t1_idx, "txn_count_7d"], 1.0)
        # Gap on t8 (>7d after t7) is capped at 7d (10080.0 min)
        a_t8_idx = ft.meta.index[(ft.meta["txn_id"] == "t8") & (ft.meta["account_id"] == "A")][0]
        self.assertEqual(ft.features.loc[a_t8_idx, "time_since_prev_txn_min"], 10080.0)
        self.assertEqual(ft.features.loc[a_t8_idx, "txn_count_7d"], 1.0)
        self.assertEqual(ft.features.loc[a_t8_idx, "counterparty_is_new_7d"], 1.0)

    def test_out_of_order_event_raises(self) -> None:
        from simulator.ledger import LedgerResult
        from simulator.runner import TransactionEvent

        t1 = pd.Timestamp("2026-01-02T10:00:00Z")
        t0 = pd.Timestamp("2026-01-02T09:59:59Z")
        builder = PointInTimeFeatureBuilder(include_graph=True)

        def _noop_snap(_):
            return None

        ev1 = TransactionEvent("e1", t1, "ext_src_000", "ext_dst_000", 10.0, "ach", 0)
        res1 = LedgerResult("e1", t1, "ext_src_000", "ext_dst_000", 1000, "applied", None, None)
        ev0 = TransactionEvent("e0", t0, "ext_src_000", "ext_dst_000", 10.0, "ach", 1)
        res0 = LedgerResult("e0", t0, "ext_src_000", "ext_dst_000", 1000, "applied", None, None)

        builder.observe_event(ev1, res1, _noop_snap)
        with self.assertRaises(ValueError):
            builder.observe_event(ev0, res0, _noop_snap)


if __name__ == "__main__":
    unittest.main()
