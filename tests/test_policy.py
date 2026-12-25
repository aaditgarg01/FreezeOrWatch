"""Unit tests for policy.policies and policy.replay."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from features import FEATURE_COLUMNS
from models.detector import DetectorPrediction, MuleDetector, load_detector
from policy import (
    EVPolicy,
    EVRecentInflowPolicy,
    FixedThresholdPolicy,
    OraclePolicy,
    TunedThresholdPolicy,
    load_tuned_threshold,
    run_single_seed_replay,
    save_tuned_threshold,
    tune_threshold_on_cal,
)
from simulator.config import SimulatorConfig, load_config
from simulator.generator import SimulationResult
from simulator.ledger import AccountSnapshot

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "v1_default.yaml"
COSTS = {"consumer": 500.0, "student": 200.0, "small_business": 1500.0}


def _snap(account_id: str, account_type: str, balance: float, frozen: bool = False) -> AccountSnapshot:
    t0 = pd.Timestamp("2026-01-01T00:00:00Z")
    return AccountSnapshot(
        account_id=account_id,
        account_type=account_type,
        bank_id="bank_a",
        opened_at=t0 - pd.Timedelta(days=60),
        balance=balance,
        frozen=frozen,
        frozen_at=t0 if frozen else None,
    )


def _ok_pred(p: float) -> DetectorPrediction:
    return DetectorPrediction(status="OK", p_mule=p, p_raw=p, model_version="test-v1")


class _StubDetector:
    def __init__(self, score_fn) -> None:
        self._score_fn = score_fn
        self.model_version = "stub-v1"
        self.feature_columns = FEATURE_COLUMNS
        self.is_available = True
        self.seen_feature_keys: set[str] = set()

    def predict_one(self, features):
        self.seen_feature_keys.update(features.keys())
        return _ok_pred(float(self._score_fn(features)))

    def predict_batch(self, X):
        return [self.predict_one(row.to_dict()) for _, row in X.iterrows()]


def _make_synthetic_sim() -> SimulationResult:
    """Tiny 3-account stream: A (mule), B (legit consumer), C (legit student)."""
    t0 = pd.Timestamp("2026-01-16T00:00:00Z")
    accounts = pd.DataFrame(
        [
            {"account_id": "A", "opened_at": t0 - pd.Timedelta(days=30), "account_type": "consumer", "bank_id": "bank_a"},
            {"account_id": "B", "opened_at": t0 - pd.Timedelta(days=30), "account_type": "consumer", "bank_id": "bank_a"},
            {"account_id": "C", "opened_at": t0 - pd.Timedelta(days=30), "account_type": "student", "bank_id": "bank_b"},
        ]
    )
    init = {"A": 10_000, "B": 100_000, "C": 50_000}
    txns = pd.DataFrame(
        [
            # Event 0: stolen inflow of 1000 into A (triggers freeze if scored high!)
            {"txn_id": "t0", "timestamp": t0, "source_id": "ext_src_000", "destination_id": "A", "amount": 1000.0, "channel": "instant_transfer"},
            # Event 1: A immediately tries to cash out 900 -> MUST be blocked_frozen if event 0 froze A!
            {"txn_id": "t1", "timestamp": t0 + pd.Timedelta(minutes=1), "source_id": "A", "destination_id": "ext_dst_000", "amount": 900.0, "channel": "wire"},
            # Event 2: post-freeze stolen inflow of 500 into A -> accepted & held separately
            {"txn_id": "t2", "timestamp": t0 + pd.Timedelta(minutes=2), "source_id": "ext_src_000", "destination_id": "A", "amount": 500.0, "channel": "instant_transfer"},
            # Event 3: legit transfer to B (triggers false freeze if threshold is low)
            {"txn_id": "t3", "timestamp": t0 + pd.Timedelta(minutes=3), "source_id": "ext_src_000", "destination_id": "B", "amount": 100.0, "channel": "ach"},
            # Event 4: legit student outflow from C
            {"txn_id": "t4", "timestamp": t0 + pd.Timedelta(minutes=4), "source_id": "C", "destination_id": "ext_dst_000", "amount": 50.0, "channel": "card_transfer"},
        ]
    )
    prov = pd.DataFrame(
        [
            {"txn_id": "t0", "is_stolen": True, "scenario_id": "s1", "pattern_type": "mule_fanin"},
            {"txn_id": "t1", "is_stolen": False, "scenario_id": "s1", "pattern_type": "mule_cashout"},
            {"txn_id": "t2", "is_stolen": True, "scenario_id": "s1", "pattern_type": "mule_fanin"},
            {"txn_id": "t3", "is_stolen": False, "scenario_id": None, "pattern_type": "salary"},
            {"txn_id": "t4", "is_stolen": False, "scenario_id": None, "pattern_type": "merchant"},
        ]
    )
    labels = pd.DataFrame(
        [
            {"account_id": "A", "is_mule": True, "scenario_id": "s1", "known_at": t0 + pd.Timedelta(hours=24), "first_stolen_inflow_at": t0},
            {"account_id": "B", "is_mule": False, "scenario_id": None, "known_at": pd.NaT, "first_stolen_inflow_at": pd.NaT},
            {"account_id": "C", "is_mule": False, "scenario_id": None, "known_at": pd.NaT, "first_stolen_inflow_at": pd.NaT},
        ]
    )
    return SimulationResult(
        seed=200,
        config_hash="syn",
        accounts=accounts,
        transactions=txns,
        labels=labels,
        txn_provenance=prov,
        initial_balances_cents=init,
        external_sources=("ext_src_000",),
        external_dests=("ext_dst_000",),
    )


class TestPolicy(unittest.TestCase):
    def test_ev_boundary_cases_and_per_customer_cost(self) -> None:
        ev = EVPolicy(COSTS, cost_multiplier=1.0)
        # Consumer: C = 500, B = 500 -> breakeven at p = 0.5 -> EV == 0 must NOT freeze
        self.assertEqual(ev.decide(_snap("a", "consumer", 500.0), _ok_pred(0.5)).action, "CLEAR")
        self.assertEqual(ev.decide(_snap("a", "consumer", 500.0), _ok_pred(0.5001)).action, "FREEZE")
        self.assertEqual(ev.decide(_snap("a", "consumer", 500.0), _ok_pred(0.4999)).action, "CLEAR")

        # Zero available balance: even p == 1.0 gives EV == 0.0 -> must NOT freeze
        self.assertEqual(ev.decide(_snap("a", "consumer", 0.0), _ok_pred(1.0)).action, "CLEAR")

        # Per-customer C: at p=0.4, B=500 -> EV = 0.4*500 - 0.6*C = 200 - 0.6*C
        #   student (C=200): 200 - 120 = +80 > 0 -> FREEZE
        #   consumer (C=500): 200 - 300 = -100 <= 0 -> CLEAR
        #   small_business (C=1500): 200 - 900 = -700 <= 0 -> CLEAR
        self.assertEqual(ev.decide(_snap("s", "student", 500.0), _ok_pred(0.4)).action, "FREEZE")
        self.assertEqual(ev.decide(_snap("c", "consumer", 500.0), _ok_pred(0.4)).action, "CLEAR")
        self.assertEqual(ev.decide(_snap("b", "small_business", 500.0), _ok_pred(0.4)).action, "CLEAR")

        # Cost multiplier 2x: student C becomes 400 -> 200 - 240 = -40 <= 0 -> CLEAR
        ev_2x = EVPolicy(COSTS, cost_multiplier=2.0)
        self.assertEqual(ev_2x.decide(_snap("s", "student", 500.0), _ok_pred(0.4)).action, "CLEAR")
        # Cost multiplier 0.5x: consumer C becomes 250 -> 200 - 150 = +50 > 0 -> FREEZE
        ev_half = EVPolicy(COSTS, cost_multiplier=0.5)
        self.assertEqual(ev_half.decide(_snap("c", "consumer", 500.0), _ok_pred(0.4)).action, "FREEZE")

    def test_ev_recent_inflow_uses_min_balance_and_24h_inflow(self) -> None:
        evr = EVRecentInflowPolicy(COSTS, cost_multiplier=1.0)
        self.assertFalse(evr.is_oracle)
        # Consumer C=500, balance=5000, in_sum_24h=500 -> B=500 (not 5000!)
        # At p=0.4: EV = 0.4*500 - 0.6*500 = -100 -> CLEAR (whereas raw ev_rule would freeze!)
        self.assertEqual(
            evr.decide(_snap("c", "consumer", 5000.0), _ok_pred(0.4), recent_inflow_24h=500.0).action,
            "CLEAR",
        )
        # At p=0.5: EV == 0 -> CLEAR (strict >)
        self.assertEqual(
            evr.decide(_snap("c", "consumer", 5000.0), _ok_pred(0.5), recent_inflow_24h=500.0).action,
            "CLEAR",
        )
        # At p=0.51: EV = +10 > 0 -> FREEZE
        dec = evr.decide(_snap("c", "consumer", 5000.0), _ok_pred(0.51), recent_inflow_24h=500.0)
        self.assertEqual(dec.action, "FREEZE")
        self.assertAlmostEqual(dec.balance_at_risk, 500.0)
        # When balance < in_sum_24h, caps at balance
        dec_cap = evr.decide(_snap("c", "consumer", 200.0), _ok_pred(0.8), recent_inflow_24h=5000.0)
        self.assertAlmostEqual(dec_cap.balance_at_risk, 200.0)
        # Missing in_sum_24h returns REVIEW and never freezes
        dec_miss = evr.decide(_snap("c", "consumer", 5000.0), _ok_pred(0.99), recent_inflow_24h=None)
        self.assertEqual(dec_miss.action, "REVIEW")

    def test_net_value_at_freeze_and_ff_rate_cap(self) -> None:
        from policy.replay import _aggregate_seed_metrics

        agg = _aggregate_seed_metrics(
            "test",
            1.0,
            [
                {
                    "total_stolen_received": 1500.0,
                    "stolen_held_at_freeze": 1000.0,
                    "stolen_held_after_freeze": 500.0,
                    "false_freezes": 1,
                    "total_legit": 100,
                    "false_freeze_cost_total": 500.0,
                    "review_count": 0,
                    "review_cost_total": 0.0,
                    "mules_frozen": 1,
                    "total_mules": 1,
                    "blocked_outflows": 1,
                    "decisions_made": 5,
                }
            ],
        )
        self.assertAlmostEqual(agg.net_value, 1000.0)  # 1500 - 500
        self.assertAlmostEqual(agg.net_value_at_freeze, 500.0)  # 1000 - 500

        # When only a high-FF threshold is positive, ff_rate <= 0.005 must pick never_freeze
        from policy.replay import select_threshold_from_grid

        cfg = load_config(CONFIG_PATH)
        det = _StubDetector(lambda _: 0.5)
        grid = [
            {
                "threshold": None,
                "never_freeze": True,
                "stolen_held_at_freeze": 0.0,
                "stolen_held_after_freeze": 0.0,
                "stolen_held_total": 0.0,
                "false_freezes": 0,
                "total_legit": 1000,
                "false_freeze_rate": 0.0,
                "false_freeze_cost_at_1x": 0.0,
                "review_cost_total": 0.0,
                "accounts_frozen": 0,
                "mules_frozen": 0,
                "total_mules": 10,
            },
            {
                "threshold": 0.3,
                "never_freeze": False,
                "stolen_held_at_freeze": 5000.0,
                "stolen_held_after_freeze": 2000.0,
                "stolen_held_total": 7000.0,
                "false_freezes": 10,
                "total_legit": 1000,
                "false_freeze_rate": 0.010,  # > 0.005 cap
                "false_freeze_cost_at_1x": 2000.0,
                "review_cost_total": 0.0,
                "accounts_frozen": 15,
                "mules_frozen": 5,
                "total_mules": 10,
            },
        ]
        art = select_threshold_from_grid(
            cfg, det, "full", grid, cost_multiplier=1.0, max_false_freeze_rate=0.005
        )
        self.assertTrue(art.never_freeze)
        self.assertEqual(art.cal_net_value_in_sample, 0.0)

    def test_threshold_tie_breaking_never_freeze_and_already_frozen(self) -> None:
        fixed = FixedThresholdPolicy(threshold=0.9, false_freeze_cost_by_type=COSTS)
        self.assertEqual(fixed.decide(_snap("a", "consumer", 1000.0), _ok_pred(0.9)).action, "CLEAR")
        self.assertEqual(fixed.decide(_snap("a", "consumer", 1000.0), _ok_pred(0.9001)).action, "FREEZE")

        never = TunedThresholdPolicy(threshold=None, never_freeze=True, false_freeze_cost_by_type=COSTS)
        self.assertEqual(never.decide(_snap("a", "consumer", 1000.0), _ok_pred(1.0)).action, "CLEAR")

        # Already frozen account never freezes a second time
        self.assertEqual(fixed.decide(_snap("a", "consumer", 1000.0, frozen=True), _ok_pred(0.99)).action, "CLEAR")

    def test_freeze_timing_applies_before_next_event_and_freezes_at_most_once(self) -> None:
        sim = _make_synthetic_sim()
        # High score on A's large inflow (amount=1000), low score on B (amount=100) and C (amount=50)
        det = _StubDetector(lambda feats: 0.95 if feats["amount"] >= 900.0 else 0.05)
        pol = FixedThresholdPolicy(threshold=0.9, false_freeze_cost_by_type=COSTS)
        log: list[dict[str, object]] = []

        metrics = run_single_seed_replay(
            sim=sim,
            detector=det,
            policy=pol,
            variant="full",
            false_freeze_cost_by_type=COSTS,
            decision_log=log,
        )
        # Event 0 froze A -> Event 1 (900 cashout) MUST be blocked_frozen
        self.assertEqual(metrics["blocked_outflows"], 1.0)
        self.assertEqual(metrics["mules_frozen"], 1.0)
        self.assertEqual(metrics["false_freezes"], 0.0)
        self.assertAlmostEqual(metrics["stolen_held_at_freeze"], 1000.0)
        self.assertAlmostEqual(metrics["stolen_held_after_freeze"], 500.0)
        # Freeze action recorded exactly once for A
        freezes_A = [r for r in log if r["account_id"] == "A" and r["action"] == "FREEZE"]
        self.assertEqual(len(freezes_A), 1)
        # Hidden provenance keys never passed to detector
        self.assertTrue(
            det.seen_feature_keys.isdisjoint(
                {"stolen_balance", "is_mule", "is_stolen", "scenario_id", "pattern_type"}
            )
        )

    def test_missing_model_returns_review_and_never_freezes(self) -> None:
        sim = _make_synthetic_sim()
        missing = load_detector("/nonexistent/model/path")
        pol = EVPolicy(COSTS, cost_multiplier=1.0)
        log: list[dict[str, object]] = []
        metrics = run_single_seed_replay(
            sim=sim,
            detector=missing,
            policy=pol,
            variant="full",
            false_freeze_cost_by_type=COSTS,
            decision_log=log,
        )
        self.assertEqual(metrics["mules_frozen"], 0.0)
        self.assertEqual(metrics["false_freezes"], 0.0)
        self.assertEqual(metrics["blocked_outflows"], 0.0)
        self.assertGreater(metrics["review_count"], 0.0)
        self.assertTrue(all(r["action"] == "REVIEW" for r in log))

    def test_no_hidden_fields_and_oracle_flag(self) -> None:
        fixed = FixedThresholdPolicy(0.9, COSTS)
        tuned = TunedThresholdPolicy(0.5, False, COSTS)
        ev = EVPolicy(COSTS)
        oracle = OraclePolicy({"A"}, {"t0"}, COSTS)
        self.assertFalse(fixed.is_oracle)
        self.assertFalse(tuned.is_oracle)
        self.assertFalse(ev.is_oracle)
        self.assertTrue(oracle.is_oracle)

        snap = _snap("A", "consumer", 500.0)
        hidden = {"stolen_balance", "is_mule", "is_stolen", "scenario_id", "known_at"}
        self.assertTrue(set(snap.__dataclass_fields__.keys()).isdisjoint(hidden))

    def test_oracle_upper_bound_and_never_freeze_tuning_option(self) -> None:
        sim = _make_synthetic_sim()
        oracle = OraclePolicy({"A"}, {"t0", "t2"}, COSTS)
        dummy_det = _StubDetector(lambda _: 0.5)
        o_metrics = run_single_seed_replay(
            sim=sim,
            detector=dummy_det,
            policy=oracle,
            variant="full",
            false_freeze_cost_by_type=COSTS,
        )
        self.assertEqual(o_metrics["false_freezes"], 0.0)
        self.assertEqual(o_metrics["mules_frozen"], 1.0)
        self.assertAlmostEqual(o_metrics["stolen_held_at_freeze"], 1000.0)
        self.assertAlmostEqual(o_metrics["stolen_held_after_freeze"], 500.0)

        # Tune on a bad detector that scores ONLY legit accounts high -> MUST pick never_freeze!
        cfg = load_config(CONFIG_PATH)
        raw = cfg.model_dump()
        raw["splits"]["cal_seeds"] = [200]
        raw["splits"]["cal_window_days"] = [15, 22]
        syn_cfg = SimulatorConfig.model_validate(raw)
        bad_det = _StubDetector(lambda feats: 0.99 if feats["amount"] <= 100.0 else 0.01)
        art = tune_threshold_on_cal(
            config=syn_cfg,
            detector=bad_det,
            variant="full",
            threshold_grid=(0.2, 0.5, 0.8),
            cost_multiplier=1.0,
            cal_sims=[sim],
        )
        self.assertTrue(art.never_freeze)
        self.assertIsNone(art.threshold)
        self.assertEqual(art.cal_net_value_in_sample, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = save_tuned_threshold(art, Path(tmp) / "tuned_threshold.json")
            loaded = load_tuned_threshold(p)
            self.assertTrue(loaded.never_freeze)
            self.assertEqual(loaded.cal_net_value_in_sample, 0.0)


if __name__ == "__main__":
    unittest.main()
