"""Unit tests for eval.benchmark (never generates real test seeds 300-319)."""

from __future__ import annotations

import unittest
from pathlib import Path

from eval import (
    DEFAULT_BUNDLE_PATH,
    FALSE_FREEZE_TARGET,
    evaluate_ff_target_status,
    load_policy_bundle,
    run_benchmark,
)
from features import FEATURE_COLUMNS
from models.detector import DetectorPrediction
from simulator.config import SimulatorConfig, compute_config_hash, load_config

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "v1_default.yaml"


class _DummyDetector:
    def __init__(self, model_version: str) -> None:
        self.model_version = model_version
        self.feature_columns = FEATURE_COLUMNS
        self.is_available = True

    def predict_one(self, features):
        p = 0.6 if features.get("in_count_24h", 0.0) >= 3.0 else 0.02
        return DetectorPrediction("OK", p, p, self.model_version)

    def predict_batch(self, X):
        return [self.predict_one(row.to_dict()) for _, row in X.iterrows()]


class TestEval(unittest.TestCase):
    def test_frozen_bundle_loads_and_matches_config_hash(self) -> None:
        cfg = load_config(CONFIG_PATH)
        cfg_hash = compute_config_hash(cfg)
        bundle = load_policy_bundle(DEFAULT_BUNDLE_PATH, expected_config_hash=cfg_hash)
        self.assertTrue(bundle.frozen_before_test_seeds)
        self.assertEqual(bundle.config_hash, cfg_hash)
        self.assertEqual(bundle.tuned_by_cost_multiplier["1.0x"].threshold, 0.35)
        self.assertEqual(bundle.tuned_ff_le_005_by_cost_multiplier["1.0x"].threshold, 0.55)

        with self.assertRaises(ValueError):
            load_policy_bundle(DEFAULT_BUNDLE_PATH, expected_config_hash="wrong_hash")
        with self.assertRaises(ValueError):
            load_policy_bundle(DEFAULT_BUNDLE_PATH, expected_model_version="wrong_model")

    def test_false_freeze_target_gate(self) -> None:
        self.assertEqual(FALSE_FREEZE_TARGET, 0.005)
        self.assertEqual(evaluate_ff_target_status(0.0), "PASS")
        self.assertEqual(evaluate_ff_target_status(0.005), "PASS")
        self.assertEqual(evaluate_ff_target_status(0.00501), "FAIL")
        self.assertEqual(evaluate_ff_target_status(0.02), "FAIL")

    def test_run_benchmark_uses_bundle_thresholds_without_retuning(self) -> None:
        cfg = load_config(CONFIG_PATH)
        bundle = load_policy_bundle(DEFAULT_BUNDLE_PATH)
        # Tiny synthetic config with disjoint non-test seeds (900, 901)
        raw = cfg.model_dump()
        raw["population"]["num_accounts"] = 120
        raw["normal"]["pass_through_events_per_30d"] = 15
        raw["mule"]["num_scenarios_per_30d"] = 12
        raw["splits"]["test_seeds"] = [900, 901]
        small_cfg = SimulatorConfig.model_validate(raw)

        det = _DummyDetector(bundle.model_version)
        report = run_benchmark(
            config=small_cfg,
            bundle=bundle,
            detector=det,
            seeds=[900, 901],
            window_days=(22.0, 30.0),
            measure_latency=True,
        )
        self.assertEqual(report["seeds"], [900, 901])
        hl = report["headline"]
        self.assertEqual(hl["cost_multiplier"], 1.0)
        self.assertEqual(hl["primary_metric"], "net_total")
        self.assertIn(hl["tuned_ff_le_005"]["ff_target_status"], {"PASS", "FAIL"})
        self.assertIn(hl["ev_recent_inflow"]["ff_target_status"], {"PASS", "FAIL"})
        self.assertGreater(len(report["paired_diffs_vs_tuned_ff005"]), 0)
        self.assertGreater(len(report["per_seed_records"]), 0)
        self.assertGreater(report["decision_latency_ms"]["count"], 0)

        # Verify loaded thresholds match frozen bundle identically across every C multiplier
        for r in report["policy_results"]:
            key = f"{r['cost_multiplier']:.1f}x"
            if r["policy"] == "tuned_thr":
                self.assertEqual(r["threshold"], bundle.tuned_by_cost_multiplier[key].threshold)
            elif r["policy"] == "tuned_ff<=0.5%":
                self.assertEqual(
                    r["threshold"], bundle.tuned_ff_le_005_by_cost_multiplier[key].threshold
                )


if __name__ == "__main__":
    unittest.main()
