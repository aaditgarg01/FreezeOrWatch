# Freeze or Watch (v1)

A reproducible decision system for **when to freeze a suspected money mule account**—optimizing **net money saved** (`stolen money held − false-freeze costs − review costs`) rather than classification accuracy.

## Problem

- Stolen funds move quickly through mule accounts, so freezing late recovers little.
- Freezing too early or too often locks legitimate customers at a real per-customer cost (`consumer: $500`, `student: $200`, `small_business: $1,500`).
- A fixed probability threshold ignores balance at risk, customer-specific false-freeze cost, and post-freeze inflow dynamics.

## v1 Design

```text
simulator/ (seeded stream + debit-freeze ledger)
  → features/ (single-path point-in-time 5m/1h/24h/7d + incremental graph)
  → models/   (LightGBM + isotonic calibration, fail-safe REVIEW fallback)
  → policy/   (fixed p>0.9, per-C tuned thresholds, EV rules, oracle)
  → eval/     (frozen benchmark across 20 unseen seeds + MLflow + CSV/JSON)
```

Key anti-leakage and rigor choices (full log in [docs/DECISIONS.md](docs/DECISIONS.md)):
- **Shared channels & external pools**: no mule-only channels or sinks; aligned sender-count (`3–8`) and dwell (`5–240` min) bounds between mule and legitimate `rent_split` pass-through accounts.
- **Disjoint seeds + chronological split**: train (`100–104`, days `[0, 15)`), calibration (`200–202`, days `[15, 22)`), test (`300–319`, days `[22, 30)`).
- **Single code path**: both offline training and online event-by-event replay call `PointInTimeFeatureBuilder.observe_event`. Bounded 7-day rolling windows only (no cumulative counts/degrees; `account_age_hours` dropped after train-seed LOSO ablation).
- **Active-stolen label rule**: training/calibration/PR-AUC positives count mule rows only from `first_stolen_inflow_at` while `stolen_balance_after > 0`; replay still scores every event.
- **Pre-registered freeze**: model artifacts (`config_hash: 41768ff01cae`, `lgbm-full-41768ff0-v1`) and thresholds in [configs/policy_bundle_v1.json](configs/policy_bundle_v1.json) were frozen before any test seed (`300–319`) was generated. Any policy with `false_freeze_rate > 0.5%` on test is reported as **FAIL**, regardless of net value.
- **Fail-safe inference**: missing/corrupted models or non-finite/missing features return `REVIEW` and never auto-freeze.

## Repository Layout

- `simulator/` — typed YAML config, exact-cent debit-freeze ledger (idempotent `txn_id`, stolen-first taint accounting), seeded generator, time-ordered `EventStream`.
- `features/` — explicit allowlist (`66` full / `54` no-graph / `11` txn-only), incremental 7d/24h/1h/5m windows and 2-/3-cycle tracking.
- `models/` — LightGBM + isotonic calibration (`full`, `no_graph`, `txn_only`), fail-safe `REVIEW` wrapper, metadata persistence.
- `policy/` — `fixed_p>0.9`, `tuned_thr`, `tuned_ff<=0.5%`, `ev_rule` (`B = balance`), `ev_recent_inflow` (`B = min(balance, in_sum_24h)`), and evaluation-only `oracle_upper_bound`.
- `eval/` — frozen 20-seed benchmark, paired per-seed CIs, detector ablation, end-to-end latency, CSV/JSON export, and SQLite MLflow logging.
- `configs/` — `v1_default.yaml` and frozen `policy_bundle_v1.json`.
- `results/` — committed raw per-seed CSV (`v1_per_seed_results.csv`) and summary JSON (`v1_benchmark_summary.json`).
- `tests/` — 38 unit tests covering accounting invariants, future-event/duplicate invariance, NetworkX equivalence, fail-safe `REVIEW`, policy boundaries, and bundle validation.

## One-Command Reproduction

```bash
# Run unit tests (uses small synthetic configs; does not touch test seeds 300-319)
.venv/bin/pytest -v

# Reproduce the full v1 benchmark (trains/calibrates if data/models/ is missing)
.venv/bin/python -m eval.benchmark --train-if-missing
```

Results are saved to `results/v1_per_seed_results.csv` and `results/v1_benchmark_summary.json`, and logged to `sqlite:///mlruns/mlflow.db`.

## Headline Results (20 Unseen Test Seeds `300–319`, days `[22, 30)`)

Pre-registered headline (`C = 1.0x`, primary metric = `net_total` incl. post-freeze stolen inflow; false-freeze target `<= 0.5%`):

| Policy | `net_total` mean/seed [95% CI] | `net_at_freeze` mean/seed [95% CI] | `recovery_rate` (share of all 30-day stolen money)* | Stolen held as share of oracle's (post-hoc)† | `ff_rate` | Gate `<= 0.5%` |
|---|---:|---:|---:|---:|---:|:---:|
| **`tuned_ff<=0.5%` (`0.55`)** | \$4,351.73 [\$2,134.03, \$6,569.42] | \$2,698.13 [\$996.68, \$4,399.58] | 5.6% [3.5%, 7.6%] | 20.11% (mean 20.38% [12.41%, 28.35%]) | **0.318%** | **PASS** |
| **`ev_recent_inflow`** | \$15,468.37 [\$12,057.97, \$18,878.77] | \$4,791.38 [\$2,543.98, \$7,038.78] | 22.3% [19.8%, 24.7%] | 81.32% (mean 80.62% [76.35%, 84.89%]) | **1.948%** | **FAIL** |
| `fixed_p>0.9` (ref) | \$0.00 [\$0.00, \$0.00] | \$0.00 [\$0.00, \$0.00] | 0.0% [0.0%, 0.0%] | 0.00% | 0.000% | PASS |
| `tuned_thr` (`0.35`, ref) | \$11,426.7 [\$7,952.8, \$14,900.6] | \$3,189.5 [\$944.8, \$5,434.1] | 18.0% [15.0%, 20.9%] | 65.33% (mean 65.71% [56.76%, 74.67%]) | 1.615% | FAIL |
| `ev_rule` (ref) | -\$4,671.0 [-\$8,774.6, -\$567.4] | -\$21,017.4 [-\$23,762.7, -\$18,272.1] | 24.9% [22.8%, 27.0%] | 90.80% (mean 90.56% [86.65%, 94.47%]) | 4.943% | FAIL |
| `oracle_upper_bound` (eval-only) | \$30,389.1 [\$28,124.4, \$32,653.8] | \$8,344.6 [\$7,424.4, \$9,264.7] | 27.3% [25.5%, 29.1%] | 100.00% | 0.000% | PASS |

- **Paired difference (`ev_recent_inflow − tuned_ff<=0.5%`, `C = 1.0x`)**: `net_total` **`+$11,116.64/seed`** (95% CI `[+$7,439.42, +$14,793.87]`); `net_at_freeze` `+$2,093.25/seed` (`[-$881.18, +$5,067.68]`); `ff_rate` `+1.630%` (`[+1.477%, +1.784%]`).
- **`ev_recent_inflow` fails the `<= 0.5%` false-freeze target at every cost multiplier** (`2.891%` at `0.5x`, `1.948%` at `1.0x`, `1.203%` at `2.0x`, `0.562%` at `4.0x`).
- \*`recovery_rate` divides stolen held in `[22, 30)` by total stolen money received across the **full 30-day stream** (`[0, 30)`), so the oracle's share of all 30-day stolen money is `27.3%`.
- †Computed **post-hoc** from the committed `results/v1_per_seed_results.csv` without rerunning any test seeds.

### Detector Ablation (Out-of-Sample on Test Seeds, `149,216` rows, `1,777` positives = `1.191%`)

| Variant | PR-AUC decision (raw / cal) | PR-AUC acct `max` (raw / cal) | Brier (raw → cal) |
|---|---:|---:|---:|
| `full` (`66` features) | 0.2868 / 0.2617 | 0.3206 / 0.2830 | 0.009946 → 0.009631 |
| `no_graph` (`54` features) | 0.2897 / 0.2698 | 0.3165 / 0.2824 | 0.009892 → 0.009540 |
| `txn_only` (`11` features) | 0.1081 / 0.0983 | 0.1565 / 0.1330 | 0.011193 → 0.011250 |

End-to-end decision latency (`n = 130,380` decisions): mean `0.122 ms`, p50 `0.105 ms`, **p95 `0.220 ms`** (target `< 500 ms`), p99 `0.234 ms`, max `40.165 ms`.

Full per-seed and sensitivity tables (`0.5x, 1.0x, 2.0x, 4.0x`) are in [results/v1_benchmark_summary.json](results/v1_benchmark_summary.json) and [results/v1_per_seed_results.csv](results/v1_per_seed_results.csv).

## Limitations (v1)

- **Synthetic data only**: no real customer data; `pass_through_external_payout_prob` is set to `1.0` in v1 (removing internal rent-split payouts to prevent an internal-payout shortcut).
- **One mule pattern**: `fan-in → cash-out` only. Chains, fan-out, and laundering cycles are not yet generated (so `short_cycle_2_24h` and `short_cycle_3_24h` are always `0` on v1 worlds).
- **Post-freeze inflow assumption**: debit-freeze semantics credit and hold stolen funds arriving *after* an account is frozen. Both `net_total` (primary) and `net_at_freeze` (held at freeze time only) are reported.
- **Non-adaptive attackers**: senders do not probe freeze thresholds or adapt timing, amounts, or hop counts (deferred to v3).
- **No graph gain in v1**: `full` and `no_graph` perform essentially identically (`0.2868` vs. `0.2897` decision PR-AUC raw), because `in_count_24h` closely mirrors `in_degree_24h` under a single fan-in pattern.
- **Post-hoc policy note**: `ev_recent_inflow` was added after inspecting initial calibration-seed results for `ev_rule` (before any test seed was generated), and still fails the `<= 0.5%` false-freeze target across all four `C` values on test.
