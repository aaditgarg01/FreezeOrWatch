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
