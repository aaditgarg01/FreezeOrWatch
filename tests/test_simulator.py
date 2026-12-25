"""Unit tests for simulator config, generator, and replay runner."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import pandas as pd

from simulator.config import SimulatorConfig, compute_config_hash, load_config
from simulator.generator import generate_simulation
from simulator.runner import EventStream, replay_events

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "v1_default.yaml"


class TestSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config(CONFIG_PATH)
        # Smaller population keeps unit tests snappy while exercising every pattern.
        raw = cls.cfg.model_dump()
        raw["population"]["num_accounts"] = 250
        raw["normal"]["pass_through_events_per_30d"] = 45
        raw["mule"]["num_scenarios_per_30d"] = 24
        cls.small_cfg = SimulatorConfig.model_validate(raw)
        cls.sim = generate_simulation(cls.small_cfg, seed=42)

    def test_config_validation_rejects_bad_splits_and_channels(self) -> None:
        raw = self.small_cfg.model_dump()
        bad_overlap = copy.deepcopy(raw)
        bad_overlap["splits"]["cal_window_days"] = [10, 20]
        with self.assertRaises(ValueError):
            SimulatorConfig.model_validate(bad_overlap)

        bad_seed = copy.deepcopy(raw)
        bad_seed["splits"]["cal_seeds"] = [raw["splits"]["train_seeds"][0], 999]
        with self.assertRaises(ValueError):
            SimulatorConfig.model_validate(bad_seed)

        bad_channel = copy.deepcopy(raw)
        bad_channel["mule"]["cashout_channel_weights"] = {
            "external_cashout": 1.0,
        }
        with self.assertRaises(ValueError):
            SimulatorConfig.model_validate(bad_channel)

    def test_same_seed_and_config_are_identical(self) -> None:
        sim_a = generate_simulation(self.small_cfg, seed=123)
        sim_b = generate_simulation(self.small_cfg, seed=123)
        sim_c = generate_simulation(self.small_cfg, seed=124)

        self.assertEqual(compute_config_hash(self.small_cfg), sim_a.config_hash)
        pd.testing.assert_frame_equal(sim_a.accounts, sim_b.accounts)
        pd.testing.assert_frame_equal(sim_a.transactions, sim_b.transactions)
        pd.testing.assert_frame_equal(sim_a.labels, sim_b.labels)
        pd.testing.assert_frame_equal(sim_a.txn_provenance, sim_b.txn_provenance)
        self.assertFalse(sim_a.transactions["amount"].equals(sim_c.transactions["amount"]))

    def test_public_stream_excludes_hidden_fields_and_is_time_ordered(self) -> None:
        expected_cols = {"txn_id", "timestamp", "source_id", "destination_id", "amount", "channel"}
        self.assertEqual(set(self.sim.transactions.columns), expected_cols)
        forbidden = {"is_mule", "scenario_id", "known_at", "is_stolen", "pattern_type"}
        self.assertTrue(expected_cols.isdisjoint(forbidden))

        stream = EventStream(self.sim.transactions)
        prev_ts = None
        for idx, ev in enumerate(stream):
            self.assertEqual(ev.event_index, idx)
            if prev_ts is not None:
                self.assertGreaterEqual(ev.timestamp, prev_ts)
            prev_ts = ev.timestamp

    def test_no_mule_only_channels_or_external_endpoints(self) -> None:
        merged = self.sim.transactions.merge(self.sim.txn_provenance, on="txn_id", how="inner")
        mule_txns = merged[merged["pattern_type"].isin(["mule_fanin", "mule_cashout"])]
        norm_txns = merged[~merged["pattern_type"].isin(["mule_fanin", "mule_cashout"])]

        self.assertGreater(len(mule_txns), 0)
        self.assertGreater(len(norm_txns), 0)

        # Every channel used by mules must also be used by normal accounts.
        mule_only_channels = set(mule_txns["channel"]) - set(norm_txns["channel"])
        self.assertEqual(mule_only_channels, set())

        # Every external source/dest used by mules must also be used by normal accounts.
        ext_src_set = set(self.sim.external_sources)
        ext_dst_set = set(self.sim.external_dests)
        mule_ext_src = set(mule_txns["source_id"]) & ext_src_set
        norm_ext_src = set(norm_txns["source_id"]) & ext_src_set
        mule_ext_dst = set(mule_txns["destination_id"]) & ext_dst_set
        norm_ext_dst = set(norm_txns["destination_id"]) & ext_dst_set

        self.assertEqual(mule_ext_src - norm_ext_src, set())
        self.assertEqual(mule_ext_dst - norm_ext_dst, set())
        # Ensure normal accounts actually generate fast pass-through traffic too
        self.assertGreater((norm_txns["pattern_type"] == "rent_split_in").sum(), 0)
        self.assertGreater((norm_txns["pattern_type"] == "rent_split_out").sum(), 0)

    def test_mule_labels_record_first_stolen_inflow_and_cover_all_windows(self) -> None:
        base_replay = replay_events(self.sim)
        hidden = base_replay.ledger.get_hidden_account_metrics().set_index("account_id")
        mules = self.sim.labels[self.sim.labels["is_mule"] == True]  # noqa: E712
        self.assertGreater(len(mules), 0)

        start = pd.Timestamp(self.small_cfg.sim_start_time)
        t_win = self.small_cfg.splits.train_window_days
        c_win = self.small_cfg.splits.cal_window_days
        e_win = self.small_cfg.splits.test_window_days
        counts = {"train": 0, "cal": 0, "test": 0}

        for row in mules.itertuples(index=False):
            actual_first = hidden.loc[row.account_id, "first_stolen_inflow_at"]
            self.assertTrue(pd.notna(actual_first))
            # Label must match the ACTUAL first *applied* stolen inflow, not a bounced attempt.
            self.assertEqual(row.first_stolen_inflow_at, actual_first)
            self.assertGreater(row.known_at, row.first_stolen_inflow_at)
            day = (row.first_stolen_inflow_at - start).total_seconds() / 86400.0
            if t_win[0] <= day < t_win[1]:
                counts["train"] += 1
            elif c_win[0] <= day < c_win[1]:
                counts["cal"] += 1
            elif e_win[0] <= day < e_win[1]:
                counts["test"] += 1

        self.assertGreater(counts["train"], 0)
        self.assertGreater(counts["cal"], 0)
        self.assertGreater(counts["test"], 0)

    def test_reference_ledger_label_timestamps_match_no_freeze_replay_across_seeds(self) -> None:
        label_delay = pd.Timedelta(hours=self.small_cfg.mule.label_delay_hours)
        for seed in (1, 17, 42, 100, 200, 300):
            with self.subTest(seed=seed):
                sim = generate_simulation(self.small_cfg, seed=seed)
                replay = replay_events(sim)
                hidden = replay.ledger.get_hidden_account_metrics().set_index("account_id")

                for row in sim.labels.itertuples(index=False):
                    actual_first = hidden.loc[row.account_id, "first_stolen_inflow_at"]
                    if row.is_mule:
                        if pd.isna(actual_first):
                            self.assertTrue(pd.isna(row.first_stolen_inflow_at))
                            self.assertTrue(pd.isna(row.known_at))
                        else:
                            self.assertEqual(row.first_stolen_inflow_at, actual_first)
                            self.assertEqual(row.known_at, actual_first + label_delay)
                    else:
                        self.assertTrue(pd.isna(actual_first))
                        self.assertTrue(pd.isna(row.first_stolen_inflow_at))
                        self.assertTrue(pd.isna(row.known_at))

                # Ensure every seed's first_stolen_inflow_at matches earliest applied stolen inflow
                applied_ids = {r.txn_id for r in replay.results if r.status == "applied"}
                stolen_applied = sim.transactions.merge(
                    sim.txn_provenance[["txn_id", "is_stolen"]], on="txn_id", how="inner"
                )
                stolen_applied = stolen_applied[
                    stolen_applied["is_stolen"] & stolen_applied["txn_id"].isin(applied_ids)
                ]
                earliest_by_acct = stolen_applied.groupby("destination_id")["timestamp"].min()
                mules_with_inflow = sim.labels[
                    sim.labels["is_mule"] & sim.labels["first_stolen_inflow_at"].notna()
                ]
                self.assertEqual(len(mules_with_inflow), len(earliest_by_acct))
                for row in mules_with_inflow.itertuples(index=False):
                    self.assertEqual(row.first_stolen_inflow_at, earliest_by_acct.loc[row.account_id])

    def test_replay_with_duplicates_and_freeze_feedback(self) -> None:
        base_replay = replay_events(self.sim)
        self.assertEqual(base_replay.duplicate_count, 0)
        base_summary = base_replay.stolen_summary(self.sim.labels)
        self.assertGreater(base_summary["total_stolen_received"], 0)

        # Inject 50 duplicate rows and verify identical balances and stolen totals.
        dups = self.sim.transactions.iloc[:50].copy()
        txns_with_dups = pd.concat([self.sim.transactions, dups], ignore_index=True)
        dup_replay = replay_events(self.sim, transactions_override=txns_with_dups)
        self.assertEqual(dup_replay.duplicate_count, 50)
        self.assertEqual(dup_replay.stolen_summary(self.sim.labels), base_summary)

        # Oracle-like freeze callback: freeze a mule on its second transaction inside a
        # scenario (using hidden provenance only inside this test callback to verify ledger).
        mule_set = set(self.sim.labels.loc[self.sim.labels["is_mule"], "account_id"])
        seen_in: dict[str, int] = {}

        def freeze_on_first_stolen(event, result, get_snapshot):
            if event.destination_id in mule_set:
                seen_in[event.destination_id] = seen_in.get(event.destination_id, 0) + 1
                if seen_in[event.destination_id] == 1:
                    return [event.destination_id]
            return []

        frozen_replay = replay_events(self.sim, on_event=freeze_on_first_stolen)
        frozen_summary = frozen_replay.stolen_summary(self.sim.labels)
        self.assertGreater(frozen_replay.blocked_count, 0)
        self.assertGreater(frozen_summary["stolen_held_total"], 0)
        self.assertGreater(frozen_summary["stolen_held_after_freeze"], 0)
        self.assertAlmostEqual(
            frozen_summary["stolen_held_total"],
            frozen_summary["stolen_held_at_freeze"] + frozen_summary["stolen_held_after_freeze"],
            places=2,
        )


if __name__ == "__main__":
    unittest.main()
