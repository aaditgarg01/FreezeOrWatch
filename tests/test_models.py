"""Unit tests for models.detector and models.dataset."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from features import (
    FEATURE_COLUMNS,
    NON_GRAPH_FEATURE_COLUMNS,
    TXN_ONLY_FEATURE_COLUMNS,
    PointInTimeFeatureBuilder,
)
from models import (
    DetectorConfig,
    MuleDetector,
    build_labeled_split,
    evaluate_predictions,
    load_detector,
    train_and_calibrate_variant,
)
from simulator.config import SimulatorConfig, compute_config_hash, load_config
from simulator.generator import generate_simulation
from simulator.runner import replay_events

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "v1_default.yaml"


def _small_config() -> SimulatorConfig:
    cfg = load_config(CONFIG_PATH)
    raw = cfg.model_dump()
    raw["population"]["num_accounts"] = 200
    raw["normal"]["pass_through_events_per_30d"] = 35
    raw["mule"]["num_scenarios_per_30d"] = 24
    raw["splits"]["train_seeds"] = [100, 101]
    raw["splits"]["cal_seeds"] = [200, 201]
    raw["splits"]["test_seeds"] = [900, 901]
    return SimulatorConfig.model_validate(raw)


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = _small_config()
        cls.fast_det_cfg = DetectorConfig(n_estimators=25, num_leaves=15, min_child_samples=10)

    def test_variants_train_calibrate_and_roundtrip_without_touching_test_seeds(self) -> None:
        seen_seeds: list[int] = []
        real_gen = generate_simulation

        def _spy_gen(config, seed):
            seen_seeds.append(int(seed))
            return real_gen(config, seed)

        expected_cols = {
            "full": FEATURE_COLUMNS,
            "no_graph": NON_GRAPH_FEATURE_COLUMNS,
            "txn_only": TXN_ONLY_FEATURE_COLUMNS,
        }

        with patch("models.dataset.generate_simulation", side_effect=_spy_gen):
            det, train_sp, cal_sp, metrics = train_and_calibrate_variant(
                self.cfg, "full", detector_config=self.fast_det_cfg
            )
            self.assertEqual(det.feature_columns, expected_cols["full"])
            self.assertTrue(det.is_available)
            self.assertTrue(det.is_calibrated)
            self.assertTrue(metrics["cal_scores_in_sample"])

            # Ensure test_seeds were never generated or touched
            self.assertTrue(set(seen_seeds).isdisjoint(set(self.cfg.splits.test_seeds)))
            self.assertEqual(
                set(seen_seeds),
                set(self.cfg.splits.train_seeds) | set(self.cfg.splits.cal_seeds),
            )

            # Determinism + save/load round-trip
            with tempfile.TemporaryDirectory() as tmp:
                saved = det.save(Path(tmp) / "full", extra_metadata={"cal_metrics": metrics})
                meta = json.loads((saved / "metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["model_version"], det.model_version)
                self.assertEqual(meta["config_hash"], compute_config_hash(self.cfg))
                self.assertEqual(tuple(meta["feature_columns"]), FEATURE_COLUMNS)

                loaded = load_detector(saved)
                self.assertTrue(loaded.is_available)
                self.assertEqual(loaded.model_version, det.model_version)
                self.assertEqual(loaded.config_hash, det.config_hash)
                self.assertEqual(loaded.feature_columns, det.feature_columns)

                np.testing.assert_array_equal(
                    det.predict_raw_proba(cal_sp.X), loaded.predict_raw_proba(cal_sp.X)
                )
                np.testing.assert_array_equal(
                    det.predict_proba(cal_sp.X), loaded.predict_proba(cal_sp.X)
                )
                probs = loaded.predict_proba(cal_sp.X)
                self.assertTrue(np.isfinite(probs).all())
                self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

                imp = loaded.feature_importances("gain")
                self.assertEqual(len(imp), len(FEATURE_COLUMNS))

        for var in ("no_graph", "txn_only"):
            d_var, _, c_var, _ = train_and_calibrate_variant(
                self.cfg, var, detector_config=self.fast_det_cfg
            )
            self.assertEqual(d_var.feature_columns, expected_cols[var])
            p = d_var.predict_proba(c_var.X)
            self.assertTrue(np.isfinite(p).all())
            self.assertTrue(((p >= 0.0) & (p <= 1.0)).all())

    def test_window_isolation_label_exclusions_and_replay_scores_all_events(self) -> None:
        start_ts = pd.Timestamp(self.cfg.sim_start_time)
        win = self.cfg.splits.cal_window_days
        cal_sp = build_labeled_split(self.cfg, seeds=[200], window_days=win, variant="full")

        # Strict window boundary check
        win_start = start_ts + pd.Timedelta(days=win[0])
        win_end = start_ts + pd.Timedelta(days=win[1])
        self.assertTrue((cal_sp.meta["timestamp"] >= win_start).all())
        self.assertTrue((cal_sp.meta["timestamp"] < win_end).all())

        # Positive rows must be active-stolen mules only; no drained/pre-inflow mules remain
        pos_meta = cal_sp.meta[cal_sp.y == 1]
        neg_meta = cal_sp.meta[cal_sp.y == 0]
        self.assertGreater(len(pos_meta), 0)
        self.assertTrue(pos_meta["is_mule"].all())
        self.assertTrue((pos_meta["timestamp"] >= pos_meta["first_stolen_inflow_at"]).all())
        self.assertTrue((pos_meta["stolen_balance_after_cents"] > 0).all())
        self.assertTrue((~neg_meta["is_mule"]).all())
        self.assertGreater(cal_sp.excluded_pre_inflow + cal_sp.excluded_drained, 0)

        # Rent-split burst rank 0 must be inbound target rows only (never outbound senders)
        rs_r0 = cal_sp.meta[cal_sp.meta["rs_ev_rank"] == 0]
        self.assertGreater(len(rs_r0), 0)
        self.assertTrue((rs_r0["direction"] == "in").all())
        self.assertTrue((rs_r0["pattern_type"] == "rent_split_in").all())

        # Replay still scores EVERY applied event (including excluded mule rows)
        det, _, _, _ = train_and_calibrate_variant(
            self.cfg, "full", detector_config=self.fast_det_cfg
        )
        sim = generate_simulation(self.cfg, seed=200)
        builder = PointInTimeFeatureBuilder(include_graph=True)
        scored_rows = 0
        ok_rows = 0

        def on_event(event, result, get_snapshot):
            nonlocal scored_rows, ok_rows
            for row in builder.observe_event(event, result, get_snapshot):
                scored_rows += 1
                pred = det.predict_one(row.features)
                if pred.status == "OK":
                    ok_rows += 1
            return []

        replay_events(sim, on_event=on_event)
        self.assertGreater(scored_rows, cal_sp.raw_window_rows)
        self.assertEqual(ok_rows, scored_rows)

    def test_forbidden_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MuleDetector(
                variant="full",
                config_hash="abc123",
                feature_columns=("amount", "is_mule"),
            )

    def test_missing_corrupt_or_failing_detector_returns_review(self) -> None:
        # 1. Missing directory
        missing_det = load_detector("/nonexistent/path/for/freeze_or_watch")
        self.assertFalse(missing_det.is_available)
        pred = missing_det.predict_one({"amount": 100.0})
        self.assertEqual(pred.status, "REVIEW")
        self.assertEqual(pred.action_override, "REVIEW")
        self.assertIsNone(pred.p_mule)

        # 2. Corrupted bundle
        with tempfile.TemporaryDirectory() as tmp:
            bad_dir = Path(tmp) / "bad"
            bad_dir.mkdir()
            (bad_dir / "metadata.json").write_text("{}", encoding="utf-8")
            (bad_dir / "bundle.pkl").write_bytes(b"not a pickle")
            corrupt_det = load_detector(bad_dir)
            self.assertFalse(corrupt_det.is_available)
            b_preds = corrupt_det.predict_batch(pd.DataFrame({"amount": [1.0, 2.0]}))
            self.assertTrue(all(p.status == "REVIEW" and p.p_mule is None for p in b_preds))

        # 3. Missing feature, NaN feature, and runtime exception inside estimator
        det, train_sp, _, _ = train_and_calibrate_variant(
            self.cfg, "txn_only", detector_config=self.fast_det_cfg
        )
        valid_row = train_sp.X.iloc[0].to_dict()

        missing_feat_row = dict(valid_row)
        del missing_feat_row["amount"]
        p_miss = det.predict_one(missing_feat_row)
        self.assertEqual(p_miss.status, "REVIEW")
        self.assertEqual(p_miss.action_override, "REVIEW")
        self.assertIsNone(p_miss.p_mule)

        nan_row = dict(valid_row)
        nan_row["amount"] = float("nan")
        p_nan = det.predict_one(nan_row)
        self.assertEqual(p_nan.status, "REVIEW")
        self.assertIsNone(p_nan.p_mule)

        # Batch with NaN falls back to REVIEW for all rows without raising
        bad_X = train_sp.X.iloc[:3].copy()
        bad_X.iloc[1, 0] = float("inf")
        bad_preds = det.predict_batch(bad_X)
        self.assertTrue(all(p.status == "REVIEW" and p.action_override == "REVIEW" for p in bad_preds))

        # Estimator exception caught and converted to REVIEW
        class _BoomEstimator:
            def predict_proba(self, _):
                raise RuntimeError("boom")

        det._model = _BoomEstimator()  # type: ignore[assignment]
        p_boom = det.predict_one(valid_row)
        self.assertEqual(p_boom.status, "REVIEW")
        self.assertEqual(p_boom.action_override, "REVIEW")
        self.assertIsNone(p_boom.p_mule)

    def test_determinism_same_seed_gives_same_predictions(self) -> None:
        d1, _, c1, _ = train_and_calibrate_variant(
            self.cfg, "no_graph", detector_config=self.fast_det_cfg
        )
        d2, _, c2, _ = train_and_calibrate_variant(
            self.cfg, "no_graph", detector_config=self.fast_det_cfg
        )
        np.testing.assert_array_equal(d1.predict_raw_proba(c1.X), d2.predict_raw_proba(c2.X))
        np.testing.assert_array_equal(d1.predict_proba(c1.X), d2.predict_proba(c2.X))

    def test_evaluate_predictions_flags_in_sample(self) -> None:
        cal_sp = build_labeled_split(
            self.cfg,
            seeds=self.cfg.splits.cal_seeds,
            window_days=self.cfg.splits.cal_window_days,
            variant="txn_only",
        )
        scores = np.full(len(cal_sp.y), float(cal_sp.y.mean()))
        metrics = evaluate_predictions(cal_sp, scores, scores, cal_is_in_sample=True)
        self.assertTrue(metrics["cal_scores_in_sample"])
        self.assertGreaterEqual(metrics["first3_mule_rows"], 0)


if __name__ == "__main__":
    unittest.main()
