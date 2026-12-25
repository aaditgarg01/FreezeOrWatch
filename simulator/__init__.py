"""Freeze or Watch simulator package (v1).

Public API:
- Config: SimulatorConfig, load_config, compute_config_hash
- Ledger: Ledger, LedgerResult, AccountSnapshot, to_cents, from_cents
- Generator: SimulationResult, generate_simulation
- Runner: TransactionEvent, EventStream, ReplayResult, replay_events
"""

from simulator.config import SimulatorConfig, compute_config_hash, load_config
from simulator.generator import SimulationResult, generate_simulation
from simulator.ledger import AccountSnapshot, Ledger, LedgerResult, from_cents, to_cents
from simulator.runner import EventStream, ReplayResult, TransactionEvent, replay_events

__all__ = [
    "AccountSnapshot",
    "EventStream",
    "Ledger",
    "LedgerResult",
    "ReplayResult",
    "SimulationResult",
    "SimulatorConfig",
    "TransactionEvent",
    "compute_config_hash",
    "from_cents",
    "generate_simulation",
    "load_config",
    "replay_events",
    "to_cents",
]
