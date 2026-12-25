"""Typed, hashed configuration schema for the v1 simulator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import yaml
from pydantic import BaseModel, Field, model_validator


class SplitConfig(BaseModel):
    train_window_days: Tuple[float, float]
    cal_window_days: Tuple[float, float]
    test_window_days: Tuple[float, float]
    train_seeds: List[int] = Field(min_length=1)
    cal_seeds: List[int] = Field(min_length=1)
    test_seeds: List[int] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_splits(self) -> "SplitConfig":
        t0, t1 = self.train_window_days
        c0, c1 = self.cal_window_days
        e0, e1 = self.test_window_days
        if not (0 <= t0 < t1):
            raise ValueError(f"Invalid train_window_days: {self.train_window_days}")
        if not (t1 <= c0 < c1):
            raise ValueError(
                f"Calibration window {self.cal_window_days} must be strictly later than "
                f"train window {self.train_window_days}"
            )
        if not (c1 <= e0 < e1):
            raise ValueError(
                f"Test window {self.test_window_days} must not precede "
                f"calibration window {self.cal_window_days}"
            )

        train_set, cal_set, test_set = (
            set(self.train_seeds),
            set(self.cal_seeds),
            set(self.test_seeds),
        )
        if len(train_set) != len(self.train_seeds):
            raise ValueError("Duplicate seeds in train_seeds")
        if len(cal_set) != len(self.cal_seeds):
            raise ValueError("Duplicate seeds in cal_seeds")
        if len(test_set) != len(self.test_seeds):
            raise ValueError("Duplicate seeds in test_seeds")
        if (train_set & cal_set) or (train_set & test_set) or (cal_set & test_set):
            raise ValueError("train_seeds, cal_seeds, and test_seeds must be pairwise disjoint")
        return self


class PopulationConfig(BaseModel):
    num_accounts: int = Field(gt=10)
    bank_ids: List[str] = Field(min_length=1)
    account_type_weights: Dict[str, float]
    account_age_days_min: int = Field(ge=0)
    account_age_days_max: int = Field(gt=0)
    initial_balance_params: Dict[str, Tuple[float, float]]
    channels: List[str] = Field(min_length=1)
    num_external_sources: int = Field(gt=0)
    num_external_dests: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_population(self) -> "PopulationConfig":
        total = sum(self.account_type_weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"account_type_weights must sum to 1.0, got {total}")
        if self.account_age_days_max < self.account_age_days_min:
            raise ValueError("account_age_days_max must be >= account_age_days_min")
        missing_bal = set(self.account_type_weights) - set(self.initial_balance_params)
        if missing_bal:
            raise ValueError(f"Missing initial_balance_params for: {sorted(missing_bal)}")
        return self


class NormalBehaviorConfig(BaseModel):
    salary_prob_by_type: Dict[str, float]
    salary_amount_params: Dict[str, Tuple[float, float]]
    bill_rate_per_day: float = Field(ge=0)
    merchant_rate_per_day: float = Field(ge=0)
    peer_rate_per_day: float = Field(ge=0)
    normal_external_out_rate_per_day: float = Field(ge=0)
    pass_through_events_per_30d: int = Field(ge=0)
    pass_through_senders_min: int = Field(ge=2)
    pass_through_senders_max: int = Field(ge=2)
    pass_through_amount_min: float = Field(gt=0)
    pass_through_amount_max: float = Field(gt=0)
    pass_through_inflow_span_minutes_min: float = Field(gt=0)
    pass_through_inflow_span_minutes_max: float = Field(gt=0)
    pass_through_dwell_minutes_min: float = Field(gt=0)
    pass_through_dwell_minutes_max: float = Field(gt=0)
    pass_through_payout_frac_min: float = Field(gt=0, le=1.0)
    pass_through_payout_frac_max: float = Field(gt=0, le=1.0)
    pass_through_payout_legs_min: int = Field(ge=1)
    pass_through_payout_legs_max: int = Field(ge=1)
    pass_through_external_payout_prob: float = Field(ge=0, le=1.0)
    pass_through_external_sender_prob: float = Field(ge=0, le=1.0)


class MuleBehaviorConfig(BaseModel):
    num_scenarios_per_30d: int = Field(ge=0)
    senders_min: int = Field(ge=2)
    senders_max: int = Field(ge=2)
    amount_min: float = Field(gt=0)
    amount_max: float = Field(gt=0)
    inflow_span_minutes_min: float = Field(gt=0)
    inflow_span_minutes_max: float = Field(gt=0)
    dwell_minutes_min: float = Field(gt=0)
    dwell_minutes_max: float = Field(gt=0)
    cashout_frac_min: float = Field(gt=0, le=1.0)
    cashout_frac_max: float = Field(gt=0, le=1.0)
    cashout_legs_min: int = Field(ge=1)
    cashout_legs_max: int = Field(ge=1)
    external_sender_prob: float = Field(ge=0, le=1.0)
    label_delay_hours: float = Field(ge=0)
    fanin_channel_weights: Dict[str, float]
    cashout_channel_weights: Dict[str, float]


class CostConfig(BaseModel):
    false_freeze_cost: Dict[str, float]
    review_cost: float = Field(ge=0, default=0.0)
    sensitivity_multipliers: List[float] = Field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0])


class SimulatorConfig(BaseModel):
    sim_start_time: str
    horizon_days: int = Field(gt=0)
    splits: SplitConfig
    population: PopulationConfig
    normal: NormalBehaviorConfig
    mule: MuleBehaviorConfig
    costs: CostConfig

    @model_validator(mode="after")
    def _validate_cross_section(self) -> "SimulatorConfig":
        if self.splits.test_window_days[1] > self.horizon_days:
            raise ValueError(
                f"test_window_days end ({self.splits.test_window_days[1]}) "
                f"exceeds horizon_days ({self.horizon_days})"
            )
        shared_channels = set(self.population.channels)
        for label, weights in [
            ("fanin_channel_weights", self.mule.fanin_channel_weights),
            ("cashout_channel_weights", self.mule.cashout_channel_weights),
        ]:
            extra = set(weights) - shared_channels
            if extra:
                raise ValueError(
                    f"mule.{label} contains channels not in shared population.channels: "
                    f"{sorted(extra)}"
                )
            if any(v <= 0 for v in weights.values()):
                raise ValueError(f"mule.{label} weights must be positive")
            if abs(sum(weights.values()) - 1.0) > 1e-6:
                raise ValueError(f"mule.{label} weights must sum to 1.0, got {sum(weights.values())}")
        missing_cost = set(self.population.account_type_weights) - set(self.costs.false_freeze_cost)
        if missing_cost:
            raise ValueError(f"Missing false_freeze_cost for: {sorted(missing_cost)}")
        return self


def load_config(path: str | Path) -> SimulatorConfig:
    """Load and validate a YAML simulator configuration."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SimulatorConfig.model_validate(raw)


def compute_config_hash(config: SimulatorConfig) -> str:
    """Return a deterministic short SHA-256 hash of the canonical config JSON."""
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
