"""Unit tests for simulator.ledger (pytest & unittest compatible)."""

from __future__ import annotations

import unittest

import pandas as pd

from simulator.ledger import Ledger, from_cents, to_cents


def _make_accounts() -> tuple[pd.DataFrame, dict[str, int]]:
    t0 = pd.Timestamp("2026-01-01T00:00:00Z")
    accounts = pd.DataFrame(
        [
            {"account_id": "a1", "opened_at": t0, "account_type": "consumer", "bank_id": "bank_a"},
            {"account_id": "a2", "opened_at": t0, "account_type": "student", "bank_id": "bank_b"},
            {
                "account_id": "a3",
                "opened_at": t0,
                "account_type": "small_business",
                "bank_id": "bank_c",
            },
        ]
    )
    init = {"a1": to_cents(300.00), "a2": to_cents(100.00), "a3": to_cents(500.00)}
    return accounts, init


class TestLedger(unittest.TestCase):
    def test_conservation_across_internal_and_external_flows(self) -> None:
        accounts, init = _make_accounts()
        ledger = Ledger(accounts, init)
        t = pd.Timestamp("2026-01-02T10:00:00Z")

        r1 = ledger.apply_transaction("t1", t, "ext_src_000", "a1", 250.55)
        r2 = ledger.apply_transaction("t2", t, "a1", "a2", 120.33)
        r3 = ledger.apply_transaction("t3", t, "a2", "ext_dst_000", 80.10)

        self.assertEqual(r1.status, "applied")
        self.assertEqual(r2.status, "applied")
        self.assertEqual(r3.status, "applied")
        self.assertAlmostEqual(ledger.get_snapshot("a1").balance, 430.22)
        self.assertAlmostEqual(ledger.get_snapshot("a2").balance, 140.23)
        self.assertAlmostEqual(ledger.get_snapshot("a3").balance, 500.00)
        ledger.assert_invariants()

    def test_duplicate_events_do_not_change_balances(self) -> None:
        accounts, init = _make_accounts()
        ledger = Ledger(accounts, init)
        t = pd.Timestamp("2026-01-02T10:00:00Z")

        ledger.apply_transaction("dup_1", t, "ext_src_000", "a1", 200.00, is_stolen=True)
        dup = ledger.apply_transaction("dup_1", t, "ext_src_000", "a1", 200.00, is_stolen=True)
        self.assertEqual(dup.status, "duplicate")
        self.assertAlmostEqual(ledger.get_snapshot("a1").balance, 500.00)

        metrics = ledger.get_hidden_account_metrics().set_index("account_id")
        self.assertAlmostEqual(metrics.loc["a1", "stolen_total_received"], 200.00)
        ledger.assert_invariants()

    def test_insufficient_funds_rejected_without_negative_balance(self) -> None:
        accounts, init = _make_accounts()
        ledger = Ledger(accounts, init)
        t = pd.Timestamp("2026-01-02T10:00:00Z")

        res = ledger.apply_transaction("big", t, "a2", "ext_dst_000", 150.00)
        self.assertEqual(res.status, "rejected_insufficient_funds")
        self.assertAlmostEqual(ledger.get_snapshot("a2").balance, 100.00)
        ledger.assert_invariants()

    def test_debit_freeze_blocks_outflow_and_holds_post_freeze_inflow(self) -> None:
        accounts, init = _make_accounts()
        ledger = Ledger(accounts, init)
        t0 = pd.Timestamp("2026-01-02T10:00:00Z")
        t1 = pd.Timestamp("2026-01-02T10:05:00Z")
        t2 = pd.Timestamp("2026-01-02T10:10:00Z")
        t3 = pd.Timestamp("2026-01-02T10:15:00Z")

        # Stolen inflow before freeze
        ledger.apply_transaction("in1", t0, "a3", "a1", 200.00, is_stolen=True)
        self.assertTrue(ledger.freeze_account("a1", t1))
        # Idempotent second freeze must preserve original timestamp and snapshot
        self.assertFalse(ledger.freeze_account("a1", t3))
        self.assertEqual(ledger.get_snapshot("a1").frozen_at, t1)

        # Outbound blocked
        out_res = ledger.apply_transaction("out1", t2, "a1", "ext_dst_000", 180.00)
        self.assertEqual(out_res.status, "blocked_frozen")
        self.assertAlmostEqual(ledger.get_snapshot("a1").balance, 500.00)

        # Duplicate of blocked txn stays duplicate
        dup_out = ledger.apply_transaction("out1", t2, "a1", "ext_dst_000", 180.00)
        self.assertEqual(dup_out.status, "duplicate")

        # Inbound after freeze is accepted and held separately
        in2 = ledger.apply_transaction("in2", t3, "ext_src_001", "a1", 150.00, is_stolen=True)
        self.assertEqual(in2.status, "applied")
        self.assertAlmostEqual(ledger.get_snapshot("a1").balance, 650.00)

        metrics = ledger.get_hidden_account_metrics().set_index("account_id")
        self.assertAlmostEqual(metrics.loc["a1", "stolen_held_at_freeze"], 200.00)
        self.assertAlmostEqual(metrics.loc["a1", "stolen_held_after_freeze"], 150.00)
        self.assertAlmostEqual(metrics.loc["a1", "stolen_held_total"], 350.00)
        self.assertAlmostEqual(metrics.loc["a1", "total_outflow_blocked"], 180.00)
        self.assertAlmostEqual(metrics.loc["a1", "stolen_outflow_blocked"], 180.00)
        self.assertEqual(metrics.loc["a1", "first_stolen_inflow_at"], t0)
        ledger.assert_invariants()

    def test_stolen_first_taint_accounting(self) -> None:
        accounts, init = _make_accounts()
        ledger = Ledger(accounts, init)
        t = pd.Timestamp("2026-01-02T10:00:00Z")

        # a1 starts with 300 legit, receives 200 stolen -> 500 total, 200 stolen
        ledger.apply_transaction("s1", t, "ext_src_000", "a1", 200.00, is_stolen=True)
        # First outflow of 150 drains stolen funds first -> 50 stolen left
        ledger.apply_transaction("o1", t, "a1", "ext_dst_000", 150.00)
        m = ledger.get_hidden_account_metrics().set_index("account_id")
        self.assertAlmostEqual(m.loc["a1", "stolen_balance"], 50.00)
        self.assertAlmostEqual(m.loc["a1", "stolen_outflow"], 150.00)
        self.assertAlmostEqual(m.loc["a1", "total_balance"], 350.00)

        # Second outflow of 100 drains remaining 50 stolen + 50 legit
        ledger.apply_transaction("o2", t, "a1", "ext_dst_000", 100.00)
        m = ledger.get_hidden_account_metrics().set_index("account_id")
        self.assertAlmostEqual(m.loc["a1", "stolen_balance"], 0.00)
        self.assertAlmostEqual(m.loc["a1", "stolen_outflow"], 200.00)
        self.assertAlmostEqual(m.loc["a1", "total_balance"], 250.00)
        ledger.assert_invariants()

    def test_snapshot_contains_no_hidden_fields(self) -> None:
        accounts, init = _make_accounts()
        ledger = Ledger(accounts, init)
        snap = ledger.get_snapshot("a1")
        field_names = set(snap.__dataclass_fields__.keys())
        forbidden = {"stolen_balance", "is_mule", "scenario_id", "known_at", "is_stolen"}
        self.assertTrue(field_names.isdisjoint(forbidden))
        self.assertEqual(from_cents(to_cents(12.34)), 12.34)


if __name__ == "__main__":
    unittest.main()
