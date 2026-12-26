# Freeze or Watch

**Live demo:** https://freeze-or-watch.vercel.app/ (simulated data)

A reproducible decision system running on **simulated transactions** for **when to freeze a suspected money mule account**—optimizing **net money saved** (`stolen money held − false-freeze costs − review costs`) rather than classification accuracy.

## Problem

- Stolen funds move quickly through mule accounts, so freezing late recovers little.
- Freezing too early or too often locks legitimate customers at a real per-customer cost (`consumer: $500`, `student: $200`, `small_business: $1,500`).
- A fixed probability threshold ignores balance at risk, customer-specific false-freeze cost, and post-freeze inflow dynamics.

## Summary

Each "seed" is one independently generated simulated world.

- **v2 headline (`400–419`, 20 unseen test seeds, `C = 1.0x`)**: scaling training data from `5` to `40` seeds (`lc_40` vs. `lc_5`, identical features/hyperparameters/calibration/simulator) increased active mules caught from **`34` to `87` of `299`**, lifted `net_at_freeze` from **`$4,530` to `$10,114`/seed** (paired diff `+$5,584.00/seed`, 95% CI `[+$3,493.69, +$7,674.31]`), and kept false freezes at **`0.31%`** (`<= 0.50%` target).
- For `lc_40`, `87` of `147` freezes (`59%`) were true mules.
- **Timing NO-GO**: Phase 0 on tuning seeds `500–504` showed pure timing headroom on the same caught mules did not clear the go/no-go gate (`+$1,904.05/seed`, 95% CI `[−$1,333.96, +$5,142.06]`), so we did not build the survival or optimal-stopping models. **Detection looked like the bigger constraint**; the peak oracle's gap is an upper bound, not achievable gain.
- **Still hard**: **`71%` (`212 / 299`) of active mules are still missed** under the `0.50%` false-freeze limit.
- **Version caveat**: v1 and v2 test results use different unseen seed ranges (`300–319` vs. `400–419`) and different primary metrics (`net_total` vs. `net_at_freeze`).

---

## v2 Results — Scaling Detection Training Data (`40` vs. `5` seeds)

### Why v2 Pivoted Away from Timing / Optimal Stopping (Phase 0 NO-GO)

We first tested whether better freeze **timing** on the frozen v1 detector could justify building a survival model and Longstaff–Schwartz optimal stopping (`tuning_seeds 500–504`, `window=[22, 30)`, `C=1.0x`, `ff_rate <= 0.40%`). The pre-registered deciding metric — `oracle_timing_same_mules − tuned_thr_v2` on `net_at_freeze` (exact same 7 caught mules and 5 false freezes) — returned **`+$1,904.05/seed`** (`+73.5%`), but its paired 95% CI (`n=5`, `t_crit=2.776`) was **`[−$1,333.96, +$5,142.06]`** → **NO-GO**. Meanwhile, the threshold policy missed 57/64 active mules, while `oracle_timing_peak` reached `$31,404.71/seed` — **an upper bound, not achievable gain** — suggesting **detection looked like the bigger constraint** (`+$26,912/seed` detection gap vs. `+$1,904/seed` pure timing gap). We therefore did **not** build the timing or stopping models (see [docs/DECISIONS.md](docs/DECISIONS.md) #12–#16).

In v1-model miss analysis on tuning seeds (`500–504`, `57/64` active mules missed), **`rent_split` overlap was the main blocker** (`18/19` top-`0.40%` blocking legit accounts were `rent_split`, and `49/57` missed mules ranked below the 19th legit account on raw score). **We haven't analysed `lc_40`'s misses.**

### Headline Result (`400–419`, 20 unseen test seeds, days `[22, 30)`, `C = 1.0x`, calibrated scores)

**The gain comes purely from more training data**: identical `66` features, fixed LightGBM `DetectorConfig` hyperparameters, identical calibration seeds (`1100–1104`), and identical simulator (`config_hash: 41768ff01cae`). Both `lc_5` (`1000–1004`) and `lc_40` (`1000–1039`) used the same threshold-tuning procedure on `500–514` (`ff_rate <= 0.40%`) and were frozen with SHA-256 hashes in [configs/policy_bundle_v2.json](configs/policy_bundle_v2.json) before generating any seed in `400–419`.

| Model | `thr` | `net_at_freeze` mean/seed [95% CI] | `net_total` mean/seed [95% CI] | `in_win_rec` | `ff_rate` (`ff`) | Active mules caught | PR-AUC dec (`raw` / `cal`) | PR-AUC acct (`raw` / `cal`) | Gate `<= 0.50%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`lc_40`** (`1000–1039`) | 0.55 | **\$10,114.25** [\$7,467.91, \$12,760.60] | \$13,557.09 [\$10,453.71, \$16,660.46] | 47.69% | **0.312%** (60) | **87 / 299** | **0.3985 / 0.3669** | **0.4885 / 0.4467** | **PASS** |
| **`lc_5`** (`1000–1004`) | 0.60 | \$4,530.25 [\$2,596.05, \$6,464.46] | \$5,309.26 [\$3,126.25, \$7,492.28] | 18.68% | 0.167% (32) | 34 / 299 | 0.2904 / 0.2755 | 0.3232 / 0.2986 | PASS |
| *`v1_context` (ref only)* | 0.55 | \$1,866.55 [\$588.62, \$3,144.47] | \$3,338.97 [\$1,546.35, \$5,131.59] | 16.93% | 0.339% (65) | 48 / 299 | 0.2819 / 0.2577 | 0.3289 / 0.2878 | PASS |

- **Gate 2 paired difference (`lc_40 − lc_5`, `n = 20`, `t_crit = 2.093`)**:
  - **`Δ net_at_freeze`**: **`+$5,584.00/seed`** **`[+$3,493.69, +$7,674.31]`** → **PASS** (entirely above zero; `lc_40` `ff_rate = 0.312% <= 0.50%`).
  - `Δ net_total`: `+$8,247.83/seed` `[+$5,711.19, +$10,784.46]`.
  - `Δ in_window_recovery`: `+29.01%` `[+20.93%, +37.10%]` (policy-independent no-freeze denominator: mean `$31,005.70/seed`; context `oracle_timing_peak`: `$30,857.59/seed`, an upper bound rather than achievable gain).
  - `Δ active_mules`: **`+53`** (`87` vs. `34`).
  - `Δ ff_rate`: `+0.146%` `[+0.054%, +0.237%]`.
- **Committed outputs**: [results/v2_benchmark_summary.json](results/v2_benchmark_summary.json), [results/v2_per_seed_results.csv](results/v2_per_seed_results.csv), MLflow experiment `freeze-or-watch-v2` (`run_id=9a42b055bd5646c08074766414f424ec`).

### Important v2 Caveats

- **`71%` of active mules are still missed**: `lc_40` catches `87 / 299` active mules (`212 / 299` = `70.9%` missed) under the `0.50%` false-freeze limit.
- **v1 and v2 are not directly comparable by raw dollar totals**: v1 evaluated on test seeds `300–319` with primary metric **`net_total`**, while v2 evaluated on test seeds `400–419` with primary metric **`net_at_freeze`** (and `v1_context` above is evaluated on `400–419` for context only).

### v2 Reproduction Command

```bash
# macOS prerequisite for LightGBM
brew install libomp

# Exact environment (from the working .venv)
python3.13 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt

# Fresh clone (rebuilds missing lc_5, lc_40, v1_context from original seeds without retuning,
# warns if rebuilt pickle bytes differ in SHA-256, replays 400-419 into /tmp without overwriting
# results/, and fails unless every per-seed row matches results/v2_per_seed_results.csv)
.venv/bin/python -m eval.reproduce_v2 --train-if-missing

# Fast check when models already exist (does not rerun test seeds or overwrite results/)
.venv/bin/python -m eval.reproduce_v2 --verify-only
```

**Note:** `--train-if-missing` may warn about an `lc_40` SHA-256 mismatch. This is expected if the run ends with the exact per-seed match and exit code 0.

---

## v1 — Design & Baseline Results

### Design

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

### Repository Layout

- `simulator/` — typed YAML config, exact-cent debit-freeze ledger (idempotent `txn_id`, stolen-first taint accounting), seeded generator, time-ordered `EventStream`.
- `features/` — explicit allowlist (`66` full / `54` no-graph / `11` txn-only), incremental 7d/24h/1h/5m windows and 2-/3-cycle tracking.
- `models/` — LightGBM + isotonic calibration (`full`, `no_graph`, `txn_only`), fail-safe `REVIEW` wrapper, metadata persistence.
- `policy/` — `fixed_p>0.9`, `tuned_thr`, `tuned_ff<=0.5%`, `ev_rule` (`B = balance`), `ev_recent_inflow` (`B = min(balance, in_sum_24h)`), and evaluation-only `oracle_upper_bound`.
- `eval/` — frozen 20-seed benchmark, paired per-seed CIs, detector ablation, end-to-end latency, CSV/JSON export, SQLite MLflow logging, and `reproduce_v2.py`.
- `configs/` — `v1_default.yaml`, frozen `policy_bundle_v1.json`, and frozen `policy_bundle_v2.json`.
- `results/` — committed raw per-seed CSVs and summary JSONs for v1 and v2.
- `tests/` — 38 unit tests covering accounting invariants, future-event/duplicate invariance, NetworkX equivalence, fail-safe `REVIEW`, policy boundaries, and bundle validation.

### v1 One-Command Reproduction

```bash
# macOS prerequisite for LightGBM
brew install libomp

# Run unit tests (uses small synthetic configs; does not touch test seeds 300-319 or 400-419)
.venv/bin/pytest -v

# Reproduce the full v1 benchmark (trains/calibrates if data/models/ is missing)
.venv/bin/python -m eval.benchmark --train-if-missing
```

**Warning:** `eval.benchmark` overwrites `results/v1_per_seed_results.csv` and `results/v1_benchmark_summary.json`, and logs to `sqlite:///mlruns/mlflow.db`.

### v1 Headline Results (20 Unseen Test Seeds `300–319`, days `[22, 30)`)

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

### v1 Detector Ablation (Out-of-Sample on Test Seeds, `149,216` rows, `1,777` positives = `1.191%`)

| Variant | PR-AUC decision (raw / cal) | PR-AUC acct `max` (raw / cal) | Brier (raw → cal) |
|---|---:|---:|---:|
| `full` (`66` features) | 0.2868 / 0.2617 | 0.3206 / 0.2830 | 0.009946 → 0.009631 |
| `no_graph` (`54` features) | 0.2897 / 0.2698 | 0.3165 / 0.2824 | 0.009892 → 0.009540 |
| `txn_only` (`11` features) | 0.1081 / 0.0983 | 0.1565 / 0.1330 | 0.011193 → 0.011250 |

End-to-end decision latency (`n = 130,380` decisions): mean `0.122 ms`, p50 `0.105 ms`, **p95 `0.220 ms`** (target `< 500 ms`), p99 `0.234 ms`, max `40.165 ms`.

Full per-seed and sensitivity tables (`0.5x, 1.0x, 2.0x, 4.0x`) are in [results/v1_benchmark_summary.json](results/v1_benchmark_summary.json) and [results/v1_per_seed_results.csv](results/v1_per_seed_results.csv).

---

## Limitations (v1 & v2)

- **Synthetic data only**: no real customer data; `pass_through_external_payout_prob` is set to `1.0` (removing internal rent-split payouts to prevent an internal-payout shortcut).
- **One mule pattern**: `fan-in → cash-out` only. Chains, fan-out, and laundering cycles are not yet generated (so `short_cycle_2_24h` and `short_cycle_3_24h` are always `0`).
- **Post-freeze inflow assumption**: debit-freeze semantics credit and hold stolen funds arriving *after* an account is frozen. Both `net_total` and `net_at_freeze` (held at freeze time only) are reported.
- **Non-adaptive attackers**: senders do not probe freeze thresholds or adapt timing, amounts, or hop counts (deferred to v3).
- **No graph gain**: `full` and `no_graph` performed essentially identically in v1 (`0.2868` vs. `0.2897` decision PR-AUC raw) because `in_count_24h` closely mirrors `in_degree_24h` under a single fan-in pattern; v2 did not re-run the `no_graph` ablation.
- **Unanalysed `lc_40` misses**: `rent_split` overlap was the main blocker in v1-model miss analysis on tuning seeds (`500–504`), and `71%` of active mules are still missed by `lc_40` on `400–419`, but we have not yet analysed `lc_40`'s specific misses.
- **Post-hoc policy note (v1)**: `ev_recent_inflow` was added after inspecting initial calibration-seed results for `ev_rule` (before any test seed was generated), and still fails the `<= 0.5%` false-freeze target across all four `C` values on test.
