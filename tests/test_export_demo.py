"""Tests for eval.export_demo (consistency with real replay, privacy, and strict parsing)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval.export_demo import (
    ALERT_QUEUE_MIN_P,
    DEMO_SEED,
    MAX_EXPORT_BYTES,
    export_demo_seed900,
    export_results_json,
    parse_phase0_no_go_from_decisions,
)
from models.detector import load_detector
from policy.policies import TunedThresholdPolicy
from policy.replay import run_single_seed_replay
from simulator.config import load_config
from simulator.generator import generate_simulation
from simulator.runner import replay_events

CONFIG_PATH = Path("configs/v1_default.yaml")
BUNDLE_PATH = Path("configs/policy_bundle_v2.json")


class TestExportDemo(unittest.TestCase):
    def test_exported_freezes_and_blocked_outflows_match_real_replay(self) -> None:
        cfg = load_config(CONFIG_PATH)
        bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
        det = load_detector(bundle["models"]["lc_40"]["model_dir"])
        thr = float(bundle["models"]["lc_40"]["threshold"])
        win = (float(bundle["window_days"][0]), float(bundle["window_days"][1]))

        sim = generate_simulation(cfg, seed=DEMO_SEED)
        dlog = []
        rep_metrics = run_single_seed_replay(
            sim=sim,
            detector=det,
            policy=TunedThresholdPolicy(thr, False, cfg.costs.false_freeze_cost, 1.0),
            variant="full",
            false_freeze_cost_by_type=cfg.costs.false_freeze_cost,
            cost_multiplier=1.0,
            review_cost=cfg.costs.review_cost,
            window_days=win,
            sim_start_time=cfg.sim_start_time,
            decision_log=dlog,
        )
        rep_freezes = [
            (r["account_id"], r["txn_id"]) for r in dlog if r["action"] == "FREEZE"
        ]

        exported = export_demo_seed900(CONFIG_PATH, BUNDLE_PATH, seed=DEMO_SEED)
        exp_freezes = [(f["account_id"], f["txn_id"]) for f in exported["freezes"]]
        self.assertEqual(exp_freezes, rep_freezes)
        self.assertEqual(len(exported["blocked_outflows"]), int(rep_metrics["blocked_outflows"]))
        self.assertEqual(exported["meta"]["total_blocked_outflows"], int(rep_metrics["blocked_outflows"]))

        # Verify blocked_frozen outflow IDs match exact replay execution
        frozen_set: set[str] = set()
        freeze_by_txn = {(f["txn_id"], f["account_id"]) for f in exported["freezes"]}
        import pandas as pd
        win_end = pd.Timestamp(cfg.sim_start_time) + pd.Timedelta(days=win[1])
        win_start = pd.Timestamp(cfg.sim_start_time) + pd.Timedelta(days=win[0])

        def _on_ev(event, res, _snap):
            out = []
            for aid in (event.source_id, event.destination_id):
                if (event.txn_id, aid) in freeze_by_txn and aid not in frozen_set:
                    frozen_set.add(aid)
                    out.append(aid)
            return out

        check_rep = replay_events(
            sim,
            transactions_override=sim.transactions[sim.transactions["timestamp"] < win_end].copy(),
            on_event=_on_ev,
        )
        rep_blocked_ids = [
            r.txn_id for r in check_rep.results
            if r.status == "blocked_frozen" and r.timestamp >= win_start
        ]
        exp_blocked_ids = [b["txn_id"] for b in exported["blocked_outflows"]]
        self.assertEqual(exp_blocked_ids, rep_blocked_ids)

        # Reveal-off privacy: public accounts ONLY alerted (>=0.10) or frozen; no ground truth mixed in
        forbidden_pub = {"is_mule", "is_active_mule", "is_rent_split_target", "outcome", "stolen_held_at_freeze"}
        for aid, acc in exported["accounts"].items():
            self.assertTrue(set(acc.keys()).isdisjoint(forbidden_pub))
            if acc["visible_without_reveal"]:
                self.assertTrue(acc["peak_p_cal"] >= ALERT_QUEUE_MIN_P or acc["frozen"])
            # Every plain-English reason states raised/lowered matching sign
            for ex in acc["explanations"]:
                for reason in ex["reasons"]:
                    expected_eff = "raised" if reason["contribution"] > 0 else "lowered"
                    self.assertEqual(reason["effect"], expected_eff)
                    self.assertIn(expected_eff, reason["text"])

        # Export stays well under 5 MB
        raw_len = len(json.dumps(exported, separators=(",", ":")).encode("utf-8"))
        self.assertLess(raw_len, MAX_EXPORT_BYTES)

    def test_parse_phase0_fails_loudly_when_missing(self) -> None:
        parsed = parse_phase0_no_go_from_decisions(Path("docs/DECISIONS.md"))
        self.assertEqual(parsed["verdict"], "NO-GO")
        self.assertAlmostEqual(parsed["deciding_diff_mean"], 1904.05)
        self.assertEqual(parsed["active_mules_missed"], 57)

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "DECISIONS.md"
            bad.write_text("# Decisions\n1. Something else\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_phase0_no_go_from_decisions(bad)

    def test_results_export_computes_freeze_precision(self) -> None:
        res = export_results_json(
            Path("results/v2_benchmark_summary.json"),
            Path("results/v1_benchmark_summary.json"),
            Path("results/v1_per_seed_results.csv"),
            Path("docs/DECISIONS.md"),
        )
        lc40 = res["v2"]["models"]["lc_40"]
        self.assertAlmostEqual(lc40["freeze_precision"], 87 / (87 + 60), places=6)
        self.assertAlmostEqual(lc40["active_mule_miss_rate"], (299 - 87) / 299, places=6)
        self.assertEqual(res["phase0_no_go"]["verdict"], "NO-GO")
        self.assertIsNotNone(res["v1"]["headline"]["tuned_ff_le_005"]["share_of_oracle_post_hoc"])


if __name__ == "__main__":
    unittest.main()
