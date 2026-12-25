"""Decision policies for Freeze or Watch (v1).

Public policies (`FixedThresholdPolicy`, `TunedThresholdPolicy`, `EVPolicy`) see
ONLY public `AccountSnapshot` fields (including available balance `B`) and
`DetectorPrediction` (`p_mule`, `status`). None of them can access `stolen_balance`
or hidden labels/provenance.

`OraclePolicy` is the sole evaluation-only exception (`is_oracle = True`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Mapping, Optional, Protocol

from models.detector import DetectorPrediction
from simulator.ledger import AccountSnapshot

Action = Literal["FREEZE", "CLEAR", "REVIEW"]


@dataclass(frozen=True)
class PolicyDecision:
    """Decision returned by a policy for one account at one event."""

    action: Action
    expected_value: Optional[float]
    balance_at_risk: float
    p_mule: Optional[float]
    false_freeze_cost: float
    policy_version: str
    reason: str


class PolicyProtocol(Protocol):
    """Pluggable decision policy interface (v1 rules; v2 optimal stopping)."""

    policy_version: str
    is_oracle: bool

    def decide(
        self,
        snapshot: AccountSnapshot,
        prediction: DetectorPrediction,
    ) -> PolicyDecision: ...


class FixedThresholdPolicy:
    """Freeze when `p_mule > threshold` (strict inequality; ties do not freeze)."""

    is_oracle: bool = False

    def __init__(
        self,
        threshold: float = 0.9,
        false_freeze_cost_by_type: Optional[Mapping[str, float]] = None,
        cost_multiplier: float = 1.0,
        policy_version: Optional[str] = None,
    ) -> None:
        self.threshold = float(threshold)
        self.false_freeze_cost_by_type: Dict[str, float] = dict(false_freeze_cost_by_type or {})
        self.cost_multiplier = float(cost_multiplier)
        self.policy_version = policy_version or f"fixed_threshold_{self.threshold:.2f}-v1"

    def _cost(self, account_type: str) -> float:
        return float(self.false_freeze_cost_by_type.get(account_type, 0.0)) * self.cost_multiplier

    def decide(
        self,
        snapshot: AccountSnapshot,
        prediction: DetectorPrediction,
    ) -> PolicyDecision:
        cost = self._cost(snapshot.account_type)
        bal = float(snapshot.balance)
        if snapshot.frozen:
            return PolicyDecision("CLEAR", None, bal, prediction.p_mule, cost, self.policy_version, "already_frozen")
        if prediction.status == "REVIEW" or prediction.p_mule is None:
            return PolicyDecision("REVIEW", None, bal, None, cost, self.policy_version, prediction.reason or "model_review")
        p = float(prediction.p_mule)
        ev = p * bal - (1.0 - p) * cost
        if p > self.threshold:
            return PolicyDecision("FREEZE", ev, bal, p, cost, self.policy_version, f"p>{self.threshold}")
        return PolicyDecision("CLEAR", ev, bal, p, cost, self.policy_version, f"p<={self.threshold}")


class TunedThresholdPolicy(FixedThresholdPolicy):
    """Threshold policy tuned on calibration seeds, with explicit `never_freeze` option."""

    is_oracle: bool = False

    def __init__(
        self,
        threshold: Optional[float],
        never_freeze: bool = False,
        false_freeze_cost_by_type: Optional[Mapping[str, float]] = None,
        cost_multiplier: float = 1.0,
        policy_version: Optional[str] = None,
    ) -> None:
        self.never_freeze = bool(never_freeze) or threshold is None
        eff_thr = 1.0 if self.never_freeze else float(threshold)
        ver = policy_version or (
            "tuned_threshold_never_freeze-v1"
            if self.never_freeze
            else f"tuned_threshold_{eff_thr:.4f}-v1"
        )
        super().__init__(
            threshold=eff_thr,
            false_freeze_cost_by_type=false_freeze_cost_by_type,
            cost_multiplier=cost_multiplier,
            policy_version=ver,
        )

    def decide(
        self,
        snapshot: AccountSnapshot,
        prediction: DetectorPrediction,
    ) -> PolicyDecision:
        cost = self._cost(snapshot.account_type)
        bal = float(snapshot.balance)
        if snapshot.frozen:
            return PolicyDecision("CLEAR", None, bal, prediction.p_mule, cost, self.policy_version, "already_frozen")
        if prediction.status == "REVIEW" or prediction.p_mule is None:
            return PolicyDecision("REVIEW", None, bal, None, cost, self.policy_version, prediction.reason or "model_review")
        if self.never_freeze:
            p = float(prediction.p_mule)
            ev = p * bal - (1.0 - p) * cost
            return PolicyDecision("CLEAR", ev, bal, p, cost, self.policy_version, "never_freeze")
        return super().decide(snapshot, prediction)


class EVPolicy:
    """Expected-value freeze rule: freeze iff `p * B - (1 - p) * C > 0`.

    `B` is the account's public available balance (`snapshot.balance`) at decision
    time — never stolen balance. Strict `>`: exact breakeven (`EV == 0`) does NOT freeze.
    """

    is_oracle: bool = False

    def __init__(
        self,
        false_freeze_cost_by_type: Mapping[str, float],
        cost_multiplier: float = 1.0,
        review_cost: float = 0.0,
        policy_version: Optional[str] = None,
    ) -> None:
        self.false_freeze_cost_by_type: Dict[str, float] = {
            str(k): float(v) for k, v in false_freeze_cost_by_type.items()
        }
        self.cost_multiplier = float(cost_multiplier)
        self.review_cost = float(review_cost)
        self.policy_version = policy_version or f"ev_rule_c{self.cost_multiplier:.2f}x-v1"

    def _cost(self, account_type: str) -> float:
        if account_type not in self.false_freeze_cost_by_type:
            raise KeyError(f"Missing false_freeze_cost for account_type={account_type!r}")
        return self.false_freeze_cost_by_type[account_type] * self.cost_multiplier

    def decide(
        self,
        snapshot: AccountSnapshot,
        prediction: DetectorPrediction,
    ) -> PolicyDecision:
        cost = self._cost(snapshot.account_type)
        bal = float(snapshot.balance)
        if snapshot.frozen:
            return PolicyDecision("CLEAR", None, bal, prediction.p_mule, cost, self.policy_version, "already_frozen")
        if prediction.status == "REVIEW" or prediction.p_mule is None:
            return PolicyDecision("REVIEW", None, bal, None, cost, self.policy_version, prediction.reason or "model_review")
        p = float(prediction.p_mule)
        ev = p * bal - (1.0 - p) * cost
        if ev > 0.0:
            return PolicyDecision("FREEZE", ev, bal, p, cost, self.policy_version, "ev>0")
        return PolicyDecision("CLEAR", ev, bal, p, cost, self.policy_version, "ev<=0")


class EVRecentInflowPolicy(EVPolicy):
    """Expected-value rule using `B = min(balance, inflow_24h)` (public fields only).

    Added after inspecting calibration-seed results for `ev_rule` (DECISIONS.md #10).
    Never sees `stolen_balance`; returns `REVIEW` if `in_sum_24h` is unavailable.
    """

    is_oracle: bool = False

    def __init__(
        self,
        false_freeze_cost_by_type: Mapping[str, float],
        cost_multiplier: float = 1.0,
        review_cost: float = 0.0,
        policy_version: Optional[str] = None,
    ) -> None:
        super().__init__(
            false_freeze_cost_by_type=false_freeze_cost_by_type,
            cost_multiplier=cost_multiplier,
            review_cost=review_cost,
            policy_version=policy_version or f"ev_recent_inflow_c{cost_multiplier:.2f}x-v1",
        )

    def decide(
        self,
        snapshot: AccountSnapshot,
        prediction: DetectorPrediction,
        recent_inflow_24h: Optional[float] = None,
    ) -> PolicyDecision:
        cost = self._cost(snapshot.account_type)
        bal = float(snapshot.balance)
        if snapshot.frozen:
            return PolicyDecision("CLEAR", None, bal, prediction.p_mule, cost, self.policy_version, "already_frozen")
        if prediction.status == "REVIEW" or prediction.p_mule is None:
            return PolicyDecision("REVIEW", None, bal, None, cost, self.policy_version, prediction.reason or "model_review")
        if recent_inflow_24h is None:
            return PolicyDecision("REVIEW", None, bal, None, cost, self.policy_version, "missing_in_sum_24h")
        b_at_risk = max(0.0, min(bal, float(recent_inflow_24h)))
        p = float(prediction.p_mule)
        ev = p * b_at_risk - (1.0 - p) * cost
        if ev > 0.0:
            return PolicyDecision("FREEZE", ev, b_at_risk, p, cost, self.policy_version, "ev_recent>0")
        return PolicyDecision("CLEAR", ev, b_at_risk, p, cost, self.policy_version, "ev_recent<=0")


class OraclePolicy:
    """EVALUATION-ONLY upper-bound oracle using true labels and stolen inflows.

    NEVER deployable. Freezes each true mule account once on its first event inside
    the evaluation window where stolen money has arrived (`is_stolen` or currently
    holding stolen funds), and never freezes legitimate accounts.
    """

    is_oracle: bool = True

    def __init__(
        self,
        mule_account_ids: set[str],
        stolen_txn_ids: set[str],
        false_freeze_cost_by_type: Mapping[str, float],
        cost_multiplier: float = 1.0,
        policy_version: str = "oracle_upper_bound-v1",
    ) -> None:
        self.mule_account_ids = set(mule_account_ids)
        self.stolen_txn_ids = set(stolen_txn_ids)
        self.false_freeze_cost_by_type: Dict[str, float] = {
            str(k): float(v) for k, v in false_freeze_cost_by_type.items()
        }
        self.cost_multiplier = float(cost_multiplier)
        self.policy_version = policy_version

    def _cost(self, account_type: str) -> float:
        return float(self.false_freeze_cost_by_type.get(account_type, 0.0)) * self.cost_multiplier

    def decide_oracle(
        self,
        snapshot: AccountSnapshot,
        txn_id: str,
        direction: Literal["in", "out"],
        has_stolen_balance: bool = False,
    ) -> PolicyDecision:
        """Oracle decision using hidden labels/provenance (evaluation-only)."""
        cost = self._cost(snapshot.account_type)
        bal = float(snapshot.balance)
        if snapshot.frozen:
            return PolicyDecision("CLEAR", None, bal, 1.0 if snapshot.account_id in self.mule_account_ids else 0.0, cost, self.policy_version, "already_frozen")
        is_mule = snapshot.account_id in self.mule_account_ids
        is_stolen_in = (direction == "in") and (txn_id in self.stolen_txn_ids)
        if is_mule and (is_stolen_in or has_stolen_balance):
            return PolicyDecision("FREEZE", bal, bal, 1.0, cost, self.policy_version, "oracle_mule_stolen")
        return PolicyDecision("CLEAR", 0.0, bal, 1.0 if is_mule else 0.0, cost, self.policy_version, "oracle_clear")

    def decide(
        self,
        snapshot: AccountSnapshot,
        prediction: DetectorPrediction,
    ) -> PolicyDecision:
        """Fallback matching PolicyProtocol (freezes iff account is a known mule)."""
        cost = self._cost(snapshot.account_type)
        bal = float(snapshot.balance)
        if snapshot.frozen:
            return PolicyDecision("CLEAR", None, bal, prediction.p_mule, cost, self.policy_version, "already_frozen")
        if snapshot.account_id in self.mule_account_ids:
            return PolicyDecision("FREEZE", bal, bal, 1.0, cost, self.policy_version, "oracle_mule")
        return PolicyDecision("CLEAR", 0.0, bal, 0.0, cost, self.policy_version, "oracle_clear")
