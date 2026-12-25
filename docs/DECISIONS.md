# Freeze or Watch — Architecture & Design Decisions (v1)

Recorded on 2026-12-25 following review of [Freeze or Watch PRD and TRD.pdf](Freeze%20or%20Watch%20PRD%20and%20TRD.pdf) and the v1 implementation plan.

## Core Design Fixes

1. **No mule-only channels or sinks.**
   - A dedicated channel such as `external_cashout` or mule-only sink account IDs would trivially leak the label.
   - Normal accounts and mule accounts share the exact same channel vocabulary (`ach`, `instant_transfer`, `card_transfer`, `wire`, `bill_pay`) and the exact same pool of external destination/source nodes (`ext_source_*`, `ext_dest_*` representing employers, banks, payment processors, merchants, and ATM/rail networks).
   - Automated simulator sanity tests verify that no channel or external destination is exclusive to mule transactions.

2. **Disjoint seeds + chronological split across train / calibration / test.**
   - Separate, disjoint seed lists are used for **training**, **calibration**, and **test** (never reusing the same world across splits).
   - Calibration runs on a **strictly later time window** than training (default: train days `[0, 15)`, calibration days `[15, 22)`). Test reports on at least **20 unseen seeds** (default: test days `[22, 30)`).
   - Past events prior to the start of a split window may feed rolling point-in-time features; **labels from outside the split window are never used** in that split.

3. **Training and evaluation label timing for mule accounts.**
   - A mule account's transaction rows count as **positive (`is_mule = 1`) only starting at its first stolen inflow** (`first_stolen_inflow_at`, recorded in the isolated `labels` table).
   - Rows for a future mule account occurring **before** its first stolen inflow are **excluded** from training, calibration, and PR-AUC evaluation (since no stolen money has arrived yet and behavior prior to recruitment is indistinguishable noise).
   - `labels` and hidden provenance fields (`is_stolen`, `scenario_id`, `first_stolen_inflow_at`) are never exposed to `features/` or `models/`.

4. **Stronger fixed-threshold baseline.**
   - Evaluation compares the expected-value policy (`p * B - (1 - p) * C > 0`) against:
     - Fixed threshold `p > 0.9`
     - **Tuned threshold baseline**: threshold selected on calibration seeds to maximize net value saved (so the EV policy is not merely beating a weak default)
     - **Oracle upper bound** (uses true labels and future events; evaluation-only upper bound, never a deployable policy)

5. **Mule prevalence: `num_scenarios_per_30d: 40` (4.0% over 30d; ~0.9–2.1% per split window).**
   - The initial plan informally mentioned 2–3% mules; `configs/v1_default.yaml` generates 40 mule scenarios per 1,000 accounts over the full 30-day horizon (`4.0%`).
   - We keep `40` rather than reducing to `25–30` because:
     1. Scenarios are stratified across the 30-day horizon, so **active mule prevalence inside each chronological split window** is already **2.0–2.1%** in train days `[0, 15)` (20–21/1,000), **0.9–1.0%** in calibration days `[15, 22)` (9–10/1,000), and **1.0%** in test days `[22, 30)` (10/1,000).
     2. Reducing to `25–30` would leave only ~18–21 mule accounts across the 3 calibration seeds, increasing variance in isotonic calibration and threshold tuning (and only ~6–8 mules per test seed).
     3. Keeping `40` gives ~103 train mules (5 seeds), ~29 calibration mules (3 seeds), and 200 test mules (20 seeds), while still staying well below the 75 legitimate pass-through (`rent_split`) bursts per 30 days (~1:1.9 ratio).

6. **Aligned mule and rent-split support bounds & external payout shortcut fix (v1).**
   - `pass_through_senders_max` raised from `6` to `8` (both mule and rent-split now draw from `[3, 8]` senders) and `pass_through_dwell_minutes_max` raised from `180` to `240` (both now draw from `[5, 240]` minutes), so neither class has a sender-count or dwell range only one class can reach.
   - `pass_through_external_payout_prob` set to `1.0` (was `0.75`) so an internal payout leg no longer proves "not a mule".
   - **Known v1 limitation**: forcing all legitimate rent-split payouts to external destinations (`ext_dst_*`) removes internal rent-split payouts from v1; revisiting internal payouts for both mules and rent-split accounts is deferred past v1.
   - Diagnostic comparisons for simulator design use **train seeds only (`100–104`)** so test seeds never guide simulator choices. No further tuning is done to lower AUCs.

7. **Fixed 7-day windows replace cumulative features (`features/`).**
   - Removed all cumulative count/degree/edge features (`in_degree_cum`, `out_degree_cum`, `fan_in_out_ratio_cum`, `prior_txn_count`, `prior_in_count`, `prior_out_count`, unbounded `counterparty_is_new`).
   - Replaced with fixed rolling 7-day windows (`in_count_7d`, `out_count_7d`, `txn_count_7d`, `in_sum_7d`, `out_sum_7d`, `net_flow_7d`, `out_to_in_ratio_7d`, `velocity_per_min_7d`, `in_degree_7d`, `out_degree_7d`, `fan_in_out_ratio_7d`, `counterparty_is_new_7d`), and capped `time_since_prev_*_min` at `10080.0` min (7 days; `-1.0` sentinel if no prior event).
   - Prevents unbounded history drift and permanently inflated cumulative counts after a scenario ends.

8. **Positive label timing refined to active stolen balance (replaces open-ended post-inflow rule in #3).**
   - For training positives and PR-AUC evaluation, a mule account's decision row counts as **positive (`y = 1`)** only if `timestamp >= first_stolen_inflow_at` **and stolen money is still in the account after the event applies** (`stolen_balance_after > 0`).
   - Pre-inflow mule rows AND later mule rows once stolen funds have been drained (`stolen_balance_after == 0`, including the final cash-out that empties stolen funds) are **excluded** from training positives and PR-AUC evaluation.
   - Hidden provenance fields (`is_stolen`, `stolen_balance_after`, `first_stolen_inflow_at`, `scenario_id`) may define labels and evaluation metrics only — never features.

9. **Dropped `account_age_hours` from all v1 feature variants after LOSO ablation.**
   - Leave-one-seed-out ablation on train seeds `100–104` (days `[0, 15)`, fixed `DetectorConfig`, raw decision PR-AUC) showed LightGBM was overfitting to account ages across ~100 training mules:
     - `full`: `0.2739` → **`0.3178`** (`+0.0439`, improved in `4/5` folds)
     - `no_graph`: `0.2647` → **`0.3156`** (`+0.0509`, improved in `4/5` folds)
     - `txn_only`: `0.0829` → **`0.1163`** (`+0.0334`, improved in `5/5` folds)
   - Removed `account_age_hours` from `TXN_ONLY_FEATURE_COLUMNS` (and therefore `NON_GRAPH_FEATURE_COLUMNS` and `FEATURE_COLUMNS`); all variants now have `11` / `54` / `66` features. Retrained and recalibrated all three variants on `100–104` / `200–202` without touching hyperparameters, simulator, or test seeds.

10. **Frozen v1 policy definitions before evaluating unseen test seeds (`300–319`).**
    - **Kept `ev_rule` as originally specified** (`B = snapshot.balance`, `F = p * B - (1 - p) * C > 0`).
    - **Added `ev_recent_inflow` (`B = min(snapshot.balance, in_sum_24h)`, public fields only)**: explicitly logged as **added after seeing initial calibration-seed results** for `ev_rule` (where total balance `B` caused excessive false freezes on high-balance legit accounts, e.g., `5.0%` at `1.0x`). Test seeds `300–319` remained completely untouched when this policy was designed.
    - **Per-`C` tuned thresholds** (full replay on `cal_seeds=[200, 201, 202]`, `cal_window_days=[15, 22)`, `never_freeze` included, variant=`full`, `model_version=lgbm-full-41768ff0-v1`):
      - Unconstrained max net value: `0.5x → 0.30`, `1.0x → 0.35`, `2.0x → 0.55`, `4.0x → 0.60`.
      - With `false_freeze_rate <= 0.5%`: `0.5x → 0.55`, `1.0x → 0.55`, `2.0x → 0.55`, `4.0x → 0.60`.
    - **Dual net-value reporting**: primary metric is `net_value` (includes stolen funds held at freeze **and** post-freeze stolen inflow); secondary metric is `net_value_at_freeze` (stolen funds held at freeze time only).
    - **Policy freeze**: all policy definitions, parameters, and thresholds saved in `data/policies/full/policy_bundle.json` are **frozen** prior to generating any test seed (`300–319`). No retuning on test seeds.

11. **Pre-registered v1 test benchmark rules (frozen before generating test seeds `300–319`).**
    - Frozen policy bundle committed at [`configs/policy_bundle_v1.json`](../configs/policy_bundle_v1.json) (`config_hash: 41768ff01cae`, `model_version: lgbm-full-41768ff0-v1`). `eval/` loads all tuned thresholds strictly from this file and refuses to run on a `config_hash` or `model_version` mismatch.
    - **Headline comparison**: `C = 1.0x`, primary metric **`net_total`** (`net_value`, incl. post-freeze stolen inflow), comparing **`tuned_ff<=0.5%`** vs. **`ev_recent_inflow`**, reported alongside **`net_at_freeze`** (secondary) and **`false_freeze_rate`**.
    - **False-freeze target gate**: any policy with **`false_freeze_rate > 0.5%` (`> 0.005`)** on the unseen test seeds is explicitly reported as **FAILING the false-freeze target**, regardless of its net value.
    - Full benchmark reports all 6 policies (`fixed_p>0.9`, `tuned_thr`, `tuned_ff<=0.5%`, `ev_rule`, `ev_recent_inflow`, `oracle_upper_bound`) across `C = 0.5x, 1.0x, 2.0x, 4.0x` with mean and 95% confidence intervals across the 20 unseen seeds (`300–319`), plus detector variant comparison (`full`, `no_graph`, `txn_only`).

12. **v2 design decisions & Phase 0 go/no-go rule (frozen before Phase 0 on `500–504`).**
    - **Scope**: cash-out timing model + optimal stopping only. Simulator (`configs/v1_default.yaml`), frozen detectors (`lgbm-full-41768ff0-v1`), `C` values, and all v1 results stay untouched.
    - **Evaluation window**: days `[22, 30)` for both tuning seeds (`500–504`) and test seeds (`400–419`).
    - **Seed splits**: `stopping_train_seeds = [600..609]` (disjoint, for fitting backward regression `W` only); `tuning_seeds = [500..504]` (strictly for tuning `tuned_thr_v2` and `λ`); `test_seeds = [400..419]` (20 unseen seeds, run once). Timing model trains on `train_seeds` (`100–104`, `[0, 15)`).
    - **False-freeze constraint**: tune both `tuned_thr_v2` and `λ` at **`false_freeze_rate <= 0.40%`** on `500–504` (safety buffer); test gate stays **`<= 0.50%`** at `C = 1.0x`.
    - **Metrics**: primary = **`net_at_freeze`**; secondary = `net_total` and **`in_window_recovery`** (policy-independent denominator from the no-freeze reference replay: stolen inflows in `[22, 30)` plus pre-existing stolen balance held by active mules at day 22).
    - **Timing model**: discrete-time LightGBM hazard (no new dependencies; `lifelines`/`scikit-survival` not installed).
    - **Phase 0 go/no-go rule** (evaluated on `tuning_seeds` `500–504` only, test seeds `400–419` untouched):
      - Deciding metric: **`oracle_timing_same_mules − tuned_thr_v2`** on **`net_at_freeze`**, using the exact same detected mule accounts and exact same false freezes as `tuned_thr_v2`.
      - **GO** only if mean gain is **`>= 20%`** of `tuned_thr_v2`'s mean `net_at_freeze` **AND** the **paired 95% CI** (`n = 5`, `t_crit = 2.776`) is entirely above zero.
      - **`oracle_timing_peak`** (full timing oracle, `0` false freezes) is reported as context only.

13. **Phase 0 NO-GO — pivoting v2 from timing/stopping to detection.**
    - Evaluated on `tuning_seeds` `500–504` (`window=[22, 30)`, `C=1.0x`, `ff_rate <= 0.40%`, `config_hash=41768ff01cae`, frozen `lgbm-full-41768ff0-v1`). Test seeds `400–419` were not touched.
    - Baseline `tuned_thr_v2` selected `threshold=0.80` (`net_at_freeze = $2,588.99/seed`, `net_total = $3,945.59/seed`, `ff_rate = 0.104%`, `7/64` active mules caught, `57/64` missed).
    - `oracle_timing_same_mules` achieved `$4,493.05/seed` on `net_at_freeze` (same 7 mules, same 5 false freezes):
      - Mean diff: **`+$1,904.05/seed` (`+73.5%` of baseline)** — Condition 1 (`>= 20%`) **PASS**.
      - Paired 95% CI (`n=5`, `t_crit=2.776`): **`[−$1,333.96, +$5,142.06]`** — Condition 2 (entirely `> 0`) **FAIL**.
    - Context: `oracle_timing_peak = $31,404.71/seed` (`98.37%` in-window recovery); `wait_from_trigger − base = +$1,356.60/seed` (`[−$950.11, +$3,663.31]`); `oracle_v1_first_inflow` `net_at_freeze = $8,092.21/seed`.
    - **Decision: NO-GO on timing/stopping.** Do not build the survival model or backward-regression stopping policy. The dominant bottleneck is **detection** (`+$26,912/seed` detection gap vs. `+$1,904/seed` pure timing gap; `57/64` active mules missed under `ff_rate <= 0.40%`). Next step: detection plan in [`docs/V2_DETECTION_PLAN.md`](V2_DETECTION_PLAN.md).

14. **Pre-registered v2 detection experiment rules (frozen before running Exp 1 & Exp 2).**
    - Learning curve uses disjoint nested training seeds **`1000–1039`** (`5 / 10 / 20 / 40` seeds, days `[0, 15)`) and fixed disjoint calibration seeds **`1100–1104`** (days `[15, 22)`). Primary baseline is the **new 5-seed model (`1000–1004`, cal `1100–1104`)** so training size and calibration never vary together (frozen v1 model shown as context only).
    - **Gate 1 evaluates the `40`-seed model only** on extended tuning seeds **`500–514`** (15 seeds, days `[22, 30)`, `C=1.0x`, `ff_rate <= 0.40%`). Passes iff all three hold: (1) paired `net_at_freeze` gain `(40 − 5) >= +$1,500/seed` (no `%` alternative), (2) `>= 3` more active mules caught in total across `500–514`, and (3) higher raw decision PR-AUC than the 5-seed model.
    - **Gate 2** (only if Gate 1 passes): both `5`-seed and `40`-seed models use the **exact same threshold-tuning procedure** on `500–514`, frozen before running `400–419` once.
    - Experiment 2 missed-mule failure analysis stays on **`500–504`** only. Test seeds `400–419` stay untouched.

15. **Experiment 1 Gate 1 PASS, Experiment 2 takeaway, and frozen Gate 2 bundle (`400–419`).**
    - **Experiment 1 screening change (transparency log)**: full-grid replay screening over all `37` thresholds × `15` seeds was replaced during Experiment 1 with **exact batch scoring over all `[22, 30)` rows**, followed by **genuine full feedback-replay verification** on the top eligible (`ff <= 0.45%`) candidates (`lc_5`, `lc_10`, `lc_20`, `lc_40`, `v1_ref`). Final selected thresholds and all reported metrics come from exact full feedback replay.
    - **Experiment 1 Gate 1 PASS (`500–514`, `[22, 30)`, `C=1.0x`, `ff<=0.40%`, `lc_40` vs. `lc_5`)**:
      - `lc_40` (`thr=0.55`): `net_at_freeze = $10,456.70/seed` (`ff=0.201%`, `61/215` active mules, `raw_PR=0.4066`, `cal_PR=0.3711`).
      - `lc_5` (`thr=0.60`): `net_at_freeze = $3,453.31/seed` (`ff=0.111%`, `20/215` active mules, `raw_PR=0.3088`, `cal_PR=0.2874`).
      - Paired gain `(lc_40 − lc_5)`: **`+$7,003.39/seed`** (`[+$4,117.84, +$9,888.95]`), **`+41`** active mules caught, **`+0.0978`** raw decision PR-AUC.
    - **Experiment 2 takeaway (`500–504`, frozen v1 model, `57/64` active mules missed @ `thr=0.80`)**:
      - Primarily **low score + `rent_split` overlap**: `18/19` blocking top-`0.40%` legit accounts are `rent_split`, and `49/57` missed mules rank below the 19th-highest legit account on `p_raw` (`0.5717`). Not primarily too few events (`34/57` had `4+` active events up to peak), not late post-drain triggers (`0/57`), and not `small_business` cost mix (`3/19`).
      - Secondary: isotonic plateau tie compression (`23` plateaus `> 0.30`; `5` missed mules with `p_raw > 0.5717` flattened onto `p_cal == 0.3989`).
    - **Gate 2 freeze**: keeping **calibrated scores** even though raw looked better on `500–514`. Frozen bundle committed at [`configs/policy_bundle_v2.json`](../configs/policy_bundle_v2.json) with SHA-256 hashes of `lc_5`, `lc_40`, and `v1_context` (`configs/policy_bundle_v1.json`) prior to generating any seed in `400–419`. Gate 2 unchanged: `lc_40 − lc_5` paired 95% CI on `net_at_freeze` entirely `> 0`, and `lc_40` `false_freeze_rate <= 0.50%`.

16. **Fresh-clone v2 reproduction fix (`eval/reproduce_v2.py` + `requirements-lock.txt`).**
    - Retraining check in the pinned `.venv` (`requirements-lock.txt`, 93 pinned packages):
      - `lc_5`: **byte-identical** SHA-256 (`0db14cae146da029...`), booster string equal, isotonic equal, max `|Δ p_raw| = |Δ p_cal| = 0.000e+00`.
      - `v1_context`: **byte-identical** SHA-256 (`dc77be31667fd84f...`), booster string equal, isotonic equal, max `|Δ p_raw| = |Δ p_cal| = 0.000e+00`.
      - `lc_40`: **NOT byte-identical** (`2c4509757f6d2a0d... != a826194cbad375b0...`), **but** `booster_.model_to_string()` is identical, isotonic thresholds are identical, and max `|Δ p_raw| = |Δ p_cal| = 0.000e+00` (`pickle` serialization byte difference only).
    - Policy applied in `eval/reproduce_v2.py`: `config_hash` remains **strict**, pre-existing model SHA-256 checks remain **strict**, and freshly rebuilt models (`--train-if-missing`) **warn on SHA-256 mismatch** and **require exact row-for-row agreement with committed `results/v2_per_seed_results.csv`** (failing loudly if any seed differs; `--verify-only` is disallowed when rebuilt hashes differ).
    - `--train-if-missing` rebuilds `lc_5` (`1000–1004`, cal `1100–1104`, `float32`), `lc_40` (`1000–1039`, cal `1100–1104`, `float32`), and `v1_context` (`100–104`, cal `200–202`, `float64`) without ever retuning thresholds or overwriting committed `results/`.

## Answers to PRD/TRD Open Questions

| # | Topic | v1 Decision |
|---|---|---|
| 1 | Docs & repository layout | Move `Freeze or Watch PRD and TRD.pdf` to `docs/` and initialize git (`git init`). |
| 2 | Freeze semantics | **Full-account debit freeze**: inbound transfers are accepted and held; outbound transfers are blocked. Metrics report **stolen money held at freeze time** and **stolen money received & held after freeze** separately. |
| 3 | Costs & sensitivity | False-freeze cost `C`: `consumer: 500`, `student: 200`, `small_business: 1500`. `review_cost: 0`. Run sensitivity analysis with `C` scaled at `0.5x`, `1x`, `2x`, and `4x`. |
| 4 | Feature history across windows | Past events before a window starts may feed rolling point-in-time features; labels may not. |
| 5 | 15% net-value target | Do **not** tune the simulator to hit the proposed 15% target from PRD §6. Report real numbers honestly and investigate any suspiciously high scores for leakage or shortcuts. |
| 6 | PR-AUC transaction-only baseline | LightGBM trained on single-transaction fields only (`amount`, `direction`, `channel`, `account_type`, `balance`, `account_age_hours` — no rolling windows, timing gaps, or graph features). |
| 7 | Oracle & IBM AML | Include the **oracle upper bound** in v1. **Defer** IBM AML external check until post-v1. |
| 8 | PR-AUC granularity | **Decision-level** PR-AUC is primary; **account-level** PR-AUC is secondary. |
| 9 | Mixed legit + stolen funds | Count **stolen money held only** (tracked in a hidden ledger provenance field). Outflows consume **stolen funds first** (tainted-first accounting): when an account with stolen balance `S` and total balance `B` sends outflow `a`, stolen balance decreases by `min(S, a)`. |

## Explicit Non-Goals for v1

Do not build yet: survival model, optimal stopping (Longstaff-Schwartz), adaptive attackers, Kafka/Redpanda, FastAPI service, Streamlit dashboard, GNNs, or IBM AML adapter. Keep interfaces clean (`DetectorProtocol`, `SurvivalModelProtocol`, `PolicyProtocol`, `EventStream`) so these plug in cleanly later.
