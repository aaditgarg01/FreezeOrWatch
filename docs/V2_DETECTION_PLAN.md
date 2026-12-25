# Freeze or Watch — v2 Detection Plan

Drafted on branch `v2` after Phase 0 NO-GO (commit `df0bbdd`; see [DECISIONS.md](DECISIONS.md) #13–#14).
**No detection code changes yet. Test seeds `400–419` stay completely untouched.**

## Research Question

> **Can more training data (40 seeds vs. 5 seeds, same features/hyperparameters/calibration/simulator) catch more mules at `false_freeze_rate <= 0.40%` on tuning seeds `500–514` (`<= 0.50%` on unseen test seeds `400–419`), raising `net_at_freeze`?**

---

## Fixed Rules & Non-Overlapping Seed Allocation

- **Unchanged**: simulator (`configs/v1_default.yaml`, `config_hash: 41768ff01cae`), feature allowlist (`66` cols, `full`), `DetectorConfig` LightGBM hyperparameters, `C` values (`consumer: 500`, `student: 200`, `small_business: 1500`, `review_cost: 0`), and all v1 artifacts (`results/v1_*`, `configs/policy_bundle_v1.json`, `data/models/{full,no_graph,txn_only}`).
- **Evaluation window**: days `[22, 30)` for both tuning (`500–514`) and test (`400–419`).
- **Existing reserved seed ranges (never reused here)**:
  - v1 train: `100–104` · v1 cal: `200–202` · v1 test: `300–319`
  - v2 test (reserved, **unused**): `400–419`
  - v2 tuning: **`500–514`** (`500–504` used for Exp 2 miss analysis; all 15 seeds `500–514` used for Exp 1 / Gate 1)
  - reserved stopping block: `600–609`
  - unit tests: `1, 17, 42, 123, 124, 900, 901`
- **New disjoint seed ranges for v2 detection**:
  - **Learning-curve training seeds (nested, days `[0, 15)`)**: **`1000–1039`**
    - `n = 5` **(primary baseline)**: `1000–1004` (~`73k` rows)
    - `n = 10`: `1000–1009` (~`147k` rows)
    - `n = 20`: `1000–1019` (~`294k` rows)
    - `n = 40` **(Gate 1 candidate)**: `1000–1039` (~`588k` rows)
  - **Fixed disjoint calibration seeds (days `[15, 22)`)**: **`1100–1104`** (5 seeds, identical across `5 / 10 / 20 / 40` so data size and calibration never change together).
  - **Tuning / Gate 1 seeds**: **`500–514`** (15 seeds, days `[22, 30)`).
  - **Experiment 2 miss-analysis seeds**: **`500–504`** (5 seeds, days `[22, 30)`).
  - **Test seeds (run once only if Gate 1 passes)**: **`400–419`** (20 seeds, days `[22, 30)`).

---

## Metrics

- **Primary**: **`net_at_freeze`** at `C = 1.0x`, subject to **`false_freeze_rate <= 0.40%`** on `500–514` (`<= 0.50%` hard gate on test `400–419`).
- **Secondary**:
  - **Active mules caught** (total across `500–514`).
  - **PR-AUC** (decision-level primary, account-level `max` secondary — **both raw and calibrated**).
  - Also reported: `net_total`, `in_window_recovery` (no-freeze denominator), `false_freeze_rate`, Brier score (raw → calibrated), and top-10 gain importances.

---

## Experiment 1 — Training-Seed Learning Curve (`5, 10, 20, 40` seeds on `500–514`)

### Protocol
1. Build feature splits once for training `1000–1039` (days `[0, 15)`), calibration `1100–1104` (days `[15, 22)`), and tuning `500–514` (days `[22, 30)`), using identical `features/` (`66` cols) and active-stolen label rule (`DECISIONS.md` #8).
2. Train 4 LightGBM models with identical fixed `DetectorConfig` on nested subsets `5`, `10`, `20`, and `40` seeds.
   - Fit `IsotonicRegression` for **all four** on the **same** disjoint `1100–1104` split.
   - The **new `5`-seed model (`1000–1004`, cal `1100–1104`)** is the primary baseline (so training-data size and calibration never change together). The frozen v1 model (`100–104`, cal `200–202`) is reported as reference context only.
3. On **`500–514`** (`[22, 30)`, `C = 1.0x`), tune thresholds using the **exact same procedure** for every model:
   - Grid `0.05..0.95` (step `0.025`) plus `never_freeze`, maximizing **`net_at_freeze`** subject to **`false_freeze_rate <= 0.40%`** (ties → `never_freeze`, then higher threshold).
   - Also report raw-score threshold metrics at `ff_rate <= 0.40%` (diagnostic to separate ranking gains from isotonic plateau ties).
4. Compute paired per-seed diffs (`10/20/40 − new_5`) with 95% CIs (`n = 15`, `df = 14`, `t_crit = 2.145`).
5. Save model artifacts under `data/models/v2_lc_{5,10,20,40}/` (gitignored).

---

## Experiment 2 — Missed-Mule Failure Analysis (`500–504` only)

Read-only diagnosis of the **`57 / 64`** active mules missed by the frozen v1 detector (`lgbm-full-41768ff0-v1`, `tuned_thr_v2 = 0.80`) on **`500–504`** (`[22, 30)`), also cross-checked at `threshold = 0.55` (`0.312%` ff_rate):
1. **Event-count / observability before cash-out**: applied events before peak/cash-out (`1`, `2`, `3`, `4+`), elapsed minutes from first inflow to cash-out, and window-boundary mules.
2. **Score ceiling while active (`stolen_balance_after > 0`)**: `max(p_cal)` and `max(p_raw)` buckets (`<0.10`, `[0.10,0.35)`, `[0.35,0.55)`, `[0.55,0.80)`), plus missed mules crossing only *after* drain.
3. **Overlap with blocking `rent_split` / normal false positives**: top `0.40%` highest-scoring legit accounts (`~19 / 4,800`), feature comparison vs. missed mules, and fraction of missed mules ranking below the 19th-highest legit account (raw vs. calibrated).
4. **Isotonic plateau / tie compression**: distinct `p_cal` plateaus above `0.30`, and missed mules with higher `p_raw` than blocking false positives flattened onto the same `p_cal` step.
5. **Account-type cost mix**: whether `small_business` (`C = $1,500`) dominates blocking false positives under a probability-only threshold.

---

## Pre-Registered Success Thresholds (Fixed Before Running)

### Gate 1 — Promotion from `500–514` to one-shot test `400–419`
**Gate 1 judges the `40`-seed model (`1000–1039`) ONLY** (no selecting the best-looking size among `10 / 20 / 40`). It compares `40`-seed vs. the **new `5`-seed model (`1000–1004`, same cal `1100–1104`)** on `500–514` (`C = 1.0x`).

**Gate 1 PASS iff ALL three hold:**
1. Paired mean **`net_at_freeze` gain (`40-seed − 5-seed`) >= `+$1,500/seed`** at `false_freeze_rate <= 0.40%`.
2. **`>= 3` more active mules caught in total** across `500–514` than the `5`-seed model.
3. **Higher raw decision PR-AUC** on `500–514` than the `5`-seed model.

*If Gate 1 fails:* **do not touch test seeds `400–419`.** Report the curve and Experiment 2 findings honestly and stop.

### Gate 2 — Final one-shot test on `400–419` (only if Gate 1 passes)
- Apply the **exact same threshold-tuning procedure** on `500–514` (`ff_rate <= 0.40%`, maximizing `net_at_freeze`) to **both** the `5`-seed and `40`-seed models.
- Freeze both models and thresholds in `configs/policy_bundle_v2.json` **before** generating any seed in `400–419`.
- Run `400–419` **once**.
- **Success**: paired 95% CI (`n = 20`, `t_crit = 2.093`) of `(40-seed − 5-seed)` on **`net_at_freeze`** is **entirely above zero**, AND `40`-seed satisfies **`false_freeze_rate <= 0.50%`** at `C = 1.0x`.

---

## Execution Order

1. Commit updated `docs/V2_DETECTION_PLAN.md` and `docs/DECISIONS.md`.
2. Run **Experiment 1** (`5/10/20/40` learning curve on `500–514`).
3. Run **Experiment 2** (read-only missed-mule failure analysis on `500–504`).
4. Report exact outputs and **stop** (do **not** touch `400–419`).
