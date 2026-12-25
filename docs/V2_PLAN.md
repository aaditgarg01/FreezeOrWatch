# Freeze or Watch — v2 Plan (Cash-Out Timing & Optimal Stopping)

Drafted on branch `v2` (from tag `v1.0.1`). **No v2 code has been written yet.**

## Scope & Fixed Rules

- **In scope**: cash-out timing (survival) model and optimal stopping policy (`FREEZE`, `WAIT`, `CLEAR`).
- **Unchanged from v1**: simulator (`simulator/`, `configs/v1_default.yaml`, `config_hash: 41768ff01cae`), frozen detectors (`data/models/{full,no_graph,txn_only}`), `C` values (`consumer: 500`, `student: 200`, `small_business: 1500`, `review_cost: 0`), and all v1 artifacts (`results/v1_*`, `configs/policy_bundle_v1.json`).
- **Primary metric**: `net_at_freeze = stolen_held_at_freeze − false_freeze_cost − review_cost`.
- **Secondary metrics**: `net_total` (incl. post-freeze inflow), **`in_window_recovery`** (policy-independent denominator: stolen inflows received in `[win_start, win_end)` plus pre-existing stolen balance held by active mules at `win_start` on a no-freeze replay), and **watch miss rate** (fraction of watched mules that cash out before freeze).
- **Constraint**: `false_freeze_rate <= 0.5%` (`<= 0.005`) at `C = 1.0x`. Any policy over `0.5%` on test is reported as **FAIL**, regardless of net value.
- **Baseline**: threshold policy (`tuned_thr_v2`) retuned on `tuning_seeds` (`500–504`) to maximize `net_at_freeze` subject to `false_freeze_rate <= 0.5%` at `C = 1.0x` (with `never_freeze` allowed).
- **Success criterion**: paired 95% CI of `(stopping_policy − tuned_thr_v2)` for `net_at_freeze` across the 20 unseen test seeds (`400–419`) is **entirely above zero**, while passing `false_freeze_rate <= 0.5%`.
- **Seeds**: tuning `500–504` (5 seeds); test `400–419` (20 seeds, **run once** after freezing v2 config/policy bundle).

---

## 1. Cash-Out Timing Target (Public Events Only, Right-Censored)

### Observation unit & event definition
- **Anchor event (`t₀`)**: every **applied inbound transfer** (`direction == "in"`) into an internal account `a` (public event only; never restricted to mules, never sees `is_stolen` or `pattern_type`).
- **Time-to-event (`T`)**: elapsed minutes from `t₀` until account `a`'s **next applied outbound transfer** (`direction == "out"`).
  - Note: in v1, background outflows occur at ~`0.85/day` (~`3.5%/hr`) and mule/rent-split dwell times are drawn uniformly from `[5, 240]` min after the **last** inflow of a burst. So `T` reflects *any* public outflow (not only `mule_cashout`).
- **Right-censoring**: if no outbound transfer occurs by `min(t₀ + H_max, window_end)` (where `H_max = 60` min or `240` min for the survival horizon), the observation is **right-censored** at `c = min(H_max, (window_end − t₀))` with event indicator `δ = 0`; otherwise `δ = 1` at `T = (t_out − t₀)`.
  - We **never** drop censored rows (dropping them biases cash-out probabilities upward) and **never** peek past `window_end` to resolve censoring.
- **Horizons**: estimate `S(h | x_t) = P(T > h | x_t)` and `q_h(x_t) = 1 − S(h | x_t) = P(T ≤ h | x_t)` for **`h ∈ {5, 15, 60}` minutes**, evaluated both at `t₀` and updated at elapsed time `τ = t − t₀` on subsequent timer ticks using the **conditional survival probability**:
  $$P(T \le \tau + h \mid T > \tau, x_t) = 1 - \frac{S(\tau + h \mid x_t)}{S(\tau \mid x_t)}$$
  *(Note: conditioning directly on `x_t` at elapsed age `τ` avoids leaking future events while letting the hazard update as time passes without an outflow.)*

### Model choice & environment note
- Neither `lifelines` nor `scikit-survival` is currently installed in `.venv`; `lightgbm 4.7.0`, `scikit-learn 1.10.0`, and `scipy 1.18.1` **are** installed.
- **Recommended v2 implementation (no new dependencies)**: **discrete-time hazard model** using LightGBM binary classification over fixed age bins (e.g., `[0,5), [5,15), [15,30), [30,60), [60,120), [120,240)` min).
  - For each anchor inflow, emit one row per bin `k` that the account **enters while still alive (`T ≥ start_k` and not censored before `start_k`)**: label `1` if outflow occurs inside bin `k`, `0` if the account survives bin `k`. Bins starting after censoring time are omitted; a bin partially truncated by `window_end` is excluded (or weighted by exposed fraction) to stay unbiased.
  - Cumulative survival is simply $S(b_k \mid x) = \prod_{j \le k} (1 - \hat{\lambda}_j(x))$.
  - Directly yields `q_5`, `q_15`, `q_60`, conditional step hazards for optimal stopping, and handles time-varying features cleanly.
- **Validation metrics** (strictly on out-of-sample `cal_seeds` `200–202`, before touching `400–419`):
  - Horizon-specific **IPCW Brier score** and calibration curves for `q_5`, `q_15`, `q_60`.
  - **Concordance index (C-index)** on uncensored vs. comparable pairs.
  - Slice check comparing predicted vs. empirical cash-out timing on `mule` bursts vs. `rent_split` bursts vs. normal background inflows (evaluation-only; labels never enter training!).
- **Training data**: `train_seeds` (`100–104`, days `[0, 15)`), strictly excluding events past day `15` for censoring. Optional calibration check on `cal_seeds` (`200–202`, days `[15, 22)`). Zero overlap with tuning (`500–504`) or test (`400–419`).
- **Leakage prevention**: features come exclusively from the existing `features/` allowlist (plus `elapsed_since_anchor_min` / bin ID `k` and `in_count` since anchor — all strictly `<= t`). No `account_id`, `txn_id`, raw timestamps, or hidden provenance fields.

---

## 2. Re-Evaluating Between Transactions (Timer Events)

Optimal stopping cannot learn the value of `WAIT` if decisions only occur when money moves — the exact moment waiting pays off or loses out is during **silence between inflows and cash-out**.

### Episode & timer-grid design
- **When an episode opens**: an internal account receives an inbound transfer while not frozen and has no active watch episode — OR crosses an entry gate (e.g., `p_mule >= p_watch_min` or `in_count_24h >= 2`; keeping the entry gate very wide or zero-cost avoids biasing the stopping rule).
- **Decision grid (`Δt`)**: fixed timer step of **`5` minutes** (matching the shortest cash-out horizon and v1's `[5, 240]` min dwell lower bound) up to a hard episode deadline **`T_max = 240` min** (`K = 48` steps; fallback: evaluate `Δt = 15` min, `K = 16` steps if runtime is too high).
  - **Transaction arrival resets / updates the episode**: if a new inflow arrives while watching, the state refreshes immediately at that event timestamp (optionally resetting `T_max` to `240` min from the latest inflow — capped at a hard max episode length, e.g., `480` min, to prevent indefinite watching).
  - **Outflow arrival**: immediately updates ledger balance and features; if funds remain, re-evaluate at the outflow; if balance/recent inflow drops to zero or episode expires, close with `CLEAR`.
  - **At `T_max`**: `WAIT` is disallowed; forced final choice is `FREEZE` or `CLEAR`.
- **Single-path feature extraction (`peek_features_at`)**:
  - Add a **read-only** method `PointInTimeFeatureBuilder.peek_features_at(account_id, timestamp)` that prunes a **copy / virtual cutoff** of that account's rolling deques (never mutating stored history or ledger state!) to recompute:
    - decayed rolling counts/sums (`5m`, `1h`, `24h`, `7d`),
    - updated `time_since_prev_txn_min`, `time_since_prev_inflow_min`, `time_since_prev_outflow_min`,
    - updated `in_degree_1h/24h/7d`, `in_repeat_sender_frac_24h`.
  - Determinism invariant: calling `peek_features_at` 0, 1, or 100 times between transactions leaves all subsequent transaction features **bit-for-bit identical**.
- **Event-queue integration (single-process)**:
  - Use a small `heapq` timer queue inside the v2 replay runner alongside `EventStream`.
  - Before applying the next transaction at `t_txn`, pop and process all scheduled timer events with `t_timer < t_txn` in chronological order (strict tie-breaking: timer fires before transaction at the same timestamp only if scheduled earlier; actually processing `t_timer < t_txn` strictly ensures a timer tick at `t` never sees a transaction at `t`).
  - If a timer tick triggers `FREEZE`, `ledger.freeze_account(aid, t_timer)` runs immediately — blocking the upcoming cash-out at `t_txn`!
  - Cancel remaining timers for any account that gets frozen or cleared.
- **Latency budget**: only **watched** accounts emit timers (not all 1,000 accounts), and v1 end-to-end decision latency is `0.220 ms` p95 (budget `< 500 ms`), leaving huge headroom.

---

## 3. Optimal Stopping Method (Backward Regression / Longstaff–Schwartz)

### Decision problem at step `k` (state `s_k`)
At each transaction or timer step `k` inside an active episode (with `k = 0, 1, ..., K`):
- **Immediate freeze value** (using **public** balance proxy `B_k` — never `stolen_balance`!):
  $$F(s_k) = \hat{p}_k \cdot B_k^{\text{proxy}} - (1 - \hat{p}_k) \cdot \lambda C_a$$
  where:
  - $\hat{p}_k$ is the **frozen** v1 calibrated `p_mule` from `lgbm-full-41768ff0-v1`,
  - $B_k^{\text{proxy}} = \min(\text{balance}_k, \text{in\_sum\_24h}_k)$ (the public balance-at-risk proxy from v1; tested alongside raw `balance_k` in an ablation on tuning seeds only if needed),
  - $C_a$ is the per-customer false-freeze cost,
  - $\lambda \ge 1$ is a single Lagrange multiplier tuned on `tuning_seeds` (`500–504`) to enforce `false_freeze_rate <= 0.5%` at `C = 1.0x` (note: $\lambda$ shifts the effective cost tradeoff cleanly without retuning the detector or simulator).
- **Clear value**: `0` (closes the current watch episode; a future inbound transfer can open a new one).
- **Continuation (`WAIT`) value**:
  $$W_k(s_k) = \mathbb{E}\!\left[ V_{k+1}(s_{k+1}) - c_{\text{wait}} \;\middle|\; s_k \right]$$
  with `c_wait = 0` in v2 (since `review_cost = 0`).
- **Action rule**:
  - For $k < K$: pick $\arg\max\{\text{FREEZE}: F(s_k),\; \text{WAIT}: \hat{W}_k(s_k),\; \text{CLEAR}: 0\}$ (tie-break: `CLEAR` over `WAIT` over `FREEZE`).
  - For $k = K$ (deadline `T_max`): pick `FREEZE` if $F(s_K) > 0$, else `CLEAR`.
- **Fail-safe**: if either the detector OR the timing model is unavailable or returns non-finite/missing inputs, return `REVIEW` and never auto-freeze.

### State vector `s_k` (compact, low-dimensional, strictly public)
Small state keeps backward regression well-conditioned on ~50–100 mule episodes:
1. `p_mule` (calibrated score from frozen v1 detector)
2. `B_proxy` (`min(balance, in_sum_24h)`)
3. `q_5`, `q_15`, `q_60` (predicted cash-out probabilities from the frozen timing model)
4. `in_count_1h`, `in_count_24h`, `in_sum_24h` (burst progression / inflow accumulation)
5. `time_since_episode_start_min`, `time_since_last_inflow_min` (remaining horizon `K − k` and dwell age)
6. `C_account` (customer false-freeze cost)
7. Simple interaction terms (e.g., `p_mule * B_proxy`, `(1 - q_15) * p_mule`) if using Ridge regression.

### Backward regression algorithm & regressor
- Collect episode trajectories $\{(s_0, \dots, s_{K_i}, r_i)\}$ on a dedicated training set of simulated accounts (replayed without freezes, sampled at the exact `5`-min timer grid + transaction events):
  - At step `k`, define realized **true** continuation payoff $Y_{i,k}$ for path `i` using the backward-inducted realized value $V_{i,k+1}$:
    - If episode `i` ends at `k` because an outflow occurred before `k+1`, `V_{i,k+1}` uses the realized post-outflow state value (reflecting the lost balance $B_{i,k+1}$!).
    - Otherwise $V_{i,k+1}$ is the optimal realized decision value along path `i` from `k+1` onward.
  - Fit $\hat{W}_k(s_k) = \mathbb{E}[V_{i,k+1} \mid s_k]$ using a **regularized low-variance regressor** — **Ridge regression** (with standardized features + quadratic/interaction basis) OR a shallow **LightGBM regressor** (`max_depth=3`, `min_child_samples=50`) — stepping backward from $k = K - 1$ down to $0$.
  - **Key engineering choice**: pool neighboring time steps (e.g., buckets `k` in `[0,1), [1,3), [3,6), [6,12), [12,24), [24,48]` OR include `time_remaining` in a single pooled regressor) if individual `5`-min bins have too few active mule episodes! Pooling with `time_remaining` dramatically reduces variance on synthetic worlds with ~100–200 episodes.
- **How `V_{i,k}` uses payoffs without leaking labels into features**:
  - Realized continuation targets $Y_{i,k}$ **are allowed** to use true account outcome (`is_mule` and `stolen_balance` at freeze time `t_k`) strictly as the **training target** during offline backward regression (just like supervised `y` in `models/`!).
  - Input state $s_k$ **never** contains `is_mule`, `stolen_balance`, `is_stolen`, or any future event.
- **CRITICAL: Training data split to prevent leakage**:
  - Do **NOT** train `W` on `train_seeds` (`100–104`), because the frozen v1 detector was fit on `100–104` (its `p_mule` scores are in-sample and overconfident there!).
  - Do **NOT** train `W` on `test_seeds` (`400–419`).
  - Do **NOT** naively train `W` on `tuning_seeds` (`500–504`) and also report `500–504` as unbiased validation (though `500–504` is allowed for tuning if `400–419` is strictly held out — **better**: fit `W` on `cal_seeds` (`200–202`) + leave-one-seed-out inside `500–504`, OR request a small disjoint `stopping_train_seeds` block such as `600–609`!). See Section 6 for this explicit question before coding.

---

## 4. Timing Oracle (Best Moment for Money Held at Freeze)

We define **two** evaluation-only timing oracles (both strictly marked `is_oracle = True`, never deployable):

1. **`oracle_timing_peak` (full timing oracle — upper bound on `net_at_freeze`)**:
   - Knows true `is_mule` and future `stolen_balance(t)` trajectory inside `[win_start, win_end)`.
   - Never freezes legitimate accounts (`0` false freezes).
   - For each mule with any active stolen balance inside `[win_start, win_end)`, freezes at the exact event timestamp `t* ∈ [win_start, win_end)` that **maximizes `stolen_balance_after(t*)`** (i.e., immediately after its peak stolen inflow, strictly before the cash-out that drains it!).
   - Ties break toward the **earliest** peak timestamp.
   - *(Compare to v1's `oracle_upper_bound`, which froze at the **first** stolen inflow: on v1 test seeds `300–319`, that held `$8,345/seed` at freeze vs. `$30,389/seed` total stolen — so `oracle_timing_peak` should be ~3.6× higher on `net_at_freeze`!)*

2. **`oracle_timing_same_mules` (timing-only oracle — isolates timing headroom from detection headroom)**:
   - Takes the **exact set of mule accounts** that the baseline `tuned_thr_v2` actually freezes inside `[win_start, win_end)` (and keeps the exact same false freezes from `tuned_thr_v2`!).
   - Moves each of those detected mules' freeze timestamp to its own optimal peak `t* ∈ [win_start, win_end)`.
   - **Why this matters**: `oracle_timing_peak − tuned_thr_v2` mixes *two* things: (a) mules the detector missed + false-freeze cost, and (b) suboptimal freeze timing on mules the detector *did* catch. `oracle_timing_same_mules − tuned_thr_v2` measures **purely how much money better timing can possibly add** given the unchanged v1 detector!

---

## 5. Phase 0 — First Check on Tuning Seeds Only (`500–504`, Go / No-Go Gate)

Before building the survival model or optimal stopping, run a fast read-only script on **tuning seeds `500–504` only** (test seeds `400–419` untouched!):

1. Run the unchanged frozen v1 detector (`lgbm-full-41768ff0-v1`) to tune **`tuned_thr_v2`** on `500–504` maximizing **`net_at_freeze`** subject to `false_freeze_rate <= 0.5%` at `C = 1.0x`.
2. Compute on the exact same `500–504` seeds:
   - `tuned_thr_v2` (`net_at_freeze`, `net_total`, `in_window_recovery`, `ff_rate`, mules caught)
   - `oracle_v1_first_inflow` (v1's oracle, for reference)
   - `oracle_timing_peak` (full timing oracle)
   - **`oracle_timing_same_mules`** (pure timing headroom on detected mules)
   - Also inspect the **distribution of `stolen_balance(t_freeze) / peak_stolen_balance`** for the mules caught by `tuned_thr_v2` (if `tuned_thr_v2` already freezes at 90% of peak balance, timing has almost nothing left to win!).
3. **Go / No-Go gate**:
   - Report the exact dollar and % gaps for both `(oracle_timing_peak − tuned_thr_v2)` and `(oracle_timing_same_mules − tuned_thr_v2)` — **and STOP to tell you before building further if `oracle_timing_same_mules − tuned_thr_v2` is tiny** (e.g., `< $500/seed` or `< 10%` of `tuned_thr_v2`'s `net_at_freeze`).
   - Note: even if `oracle_timing_same_mules` is small, `oracle_timing_peak` could still be huge *if* waiting allows catching more mules (higher `p_mule` before cash-out) — so we will report **both** gaps explicitly (plus how many *missed* mules ever reach `p_mule >= tuned_thr_v2` before cash-out vs. only during/after cash-out!).

---

## 6. Risks, Assumptions, and Open Questions in These Rules

### Unclear or risky points in the v2 rules (need confirmation before coding)
1. **Window length is not specified for `500–504` and `400–419`.**
   - `v1_default.yaml` uses `test_window_days: [22, 30]` (8 days, with 22 days of warm-up). Confirm whether v2 should evaluate **both** tuning (`500–504`) and test (`400–419`) on **`[22, 30)`** to match v1's window length and warm-up history (note: `[22, 30)` gives `~10` active mules/seed → `~50` tuning mules and `~200` test mules).
2. **Where should backward regression `W` be trained without leaking into `500–504` or `400–419`?**
   - `train_seeds` (`100–104`) has **in-sample** `p_mule` from the v1 detector (overconfident).
   - `cal_seeds` (`200–202`) has **in-sample** isotonic calibration AND only ~41 active mules (very small for backward regression).
   - `tuning_seeds` (`500–504`) has ~50 active mules, and using it for *both* fitting `W` and tuning `λ` / `tuned_thr_v2` creates mild overfitting risk (though `400–419` stays fully out-of-sample!).
   - **Recommendation**: approve a small disjoint **`stopping_train_seeds`** block (e.g., `600–609`, 10 seeds, ~100 unseen mules with genuinely out-of-sample `p_mule`) strictly for fitting `W`, keeping `500–504` purely for tuning `λ` and `tuned_thr_v2`, and `400–419` purely for the one-shot test!
3. **Hard `false_freeze_rate <= 0.5%` constraint under finite-sample variance.**
   - Across 5 tuning seeds (`~4,800` legit accounts), `0.5%` is only `24` false freezes; hitting `0.48%` on `500–504` leaves ~50/50 chance of exceeding `0.50%` on `400–419` (`19,200` legit accounts).
   - Recommend deciding upfront whether to tune `λ` / `tuned_thr_v2` with a small safety buffer (e.g., `<= 0.40%` on tuning) or strictly `<= 0.50%` on tuning.
4. **Definition of `in_window_recovery` across policies with feedback.**
   - As seen in v1, freezing a legitimate *feeder* can slightly alter total stolen inflow. Using the **no-freeze reference replay's** active in-window stolen money (inflows in `[win_start, win_end)` plus pre-existing stolen balance at `win_start`) gives a single, clean, policy-independent denominator.
5. **Can `EV` / `optimal stopping` beat `tuned_thr_v2` on `net_at_freeze` with `p_mule` frozen?**
   - Remember v1's test results: `lgbm-full-41768ff0-v1` got `PR-AUC = 0.2868` raw / `0.2617` cal, and `tuned_ff<=0.5% (0.55)` got `net_at_freeze = $2,698/seed` (only `~20%` of oracle's stolen held, `53/800` total mules). **The `0.5%` false-freeze cap severely limits how aggressively any policy can freeze**, because `rent_split` bursts overlap heavily with mule bursts (`AUC ~0.65` on the first 3 events).
   - So there is a **real risk** that optimal stopping fails to beat `tuned_thr_v2` cleanly with 95% CI > 0 — which is *good science* if reported honestly, and why Phase 0's timing-oracle check comes first!

### Technical & modeling risks
- **Discrete-time survival misses vs. background noise**: background outflows (`~0.85/day`) and `rent_split` cash-outs share the same observable signature as `mule_cashout`, so `q_5/q_15/q_60` predict *any* outflow, not specifically laundering cash-out. (Mitigation: include `in_count_24h` / `in_sum_24h` / `out_to_in_ratio` so the hazard model distinguishes burst pass-through from quiet accounts.)
- **Over-waiting / missed cash-outs**: waiting for one more inflow risks losing the entire balance already held (`stolen_held_at_freeze → $0`). Mitigation: track **watch miss rate** and **late-freeze count** on tuning seeds, and keep `T_max` bounded (`240` min).
- **Backward-regression variance**: Longstaff–Schwartz with high-dimensional state on ~50–100 mule episodes overfits easily. Mitigation: low-dimensional state `s_k`, strong regularization (Ridge or shallow LightGBM), pooled time-remaining regressor.
- **Timer-event compute cost**: replaying 20 seeds with 5-min timer ticks on all 1,000 accounts would be slow (`~2.3M` ticks/seed). Mitigation: schedule timers **only** for accounts inside an active post-inflow episode (still non-leaking; opens on public inflows meeting a wide public gate).
- **Isotonic tie/flatness artifacts**: in v1, isotonic calibration slightly lowered decision PR-AUC (`0.2868 → 0.2617`) due to step-function ties. Optimal stopping sees those flat score plateaus, which limits fine-grained distinction between `p = 0.35` and `p = 0.50`. Mitigation: do **not** alter the frozen v1 detector (per v2 rule), simply note this as a known ceiling when analyzing Phase 0 and test results.

### Execution sequence (pending your approval)
1. **Confirm answers to §6 items 1–4** (`window_days`, `stopping_train_seeds`, safety buffer on `ff_rate`, `in_window_recovery` denominator).
2. **Phase 0**: run timing-oracle check on `tuning_seeds` `500–504` only → report gap and **stop** for go/no-go.
3. **Phase 1**: add read-only `peek_features_at` + unit tests (determinism, zero mutation, future-event invariance).
4. **Phase 2**: build discrete-time survival model (`models/survival.py` or `timing/`), train on `100–104`, verify IPCW Brier & C-index on `200–202`, add censoring/leakage tests.
5. **Phase 3**: build timer-queue replay + Longstaff–Schwartz stopping policy (`policy/stopping.py`), fit `W`, tune `λ` and `tuned_thr_v2` on `500–504`, freeze `configs/policy_bundle_v2.json`.
6. **Phase 4**: one-shot benchmark on unseen test seeds `400–419`, save `results/v2_*`, log to SQLite MLflow, update `README.md`.
