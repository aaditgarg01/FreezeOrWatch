export interface DemoMeta {
  seed: number;
  simulated: boolean;
  config_hash: string;
  model_version: string;
  threshold: number;
  cost_multiplier: number;
  window_days: [number, number];
  start_time_iso: string;
  channels: string[];
  total_txns_in_window: number;
  total_decisions_in_window: number;
  total_freezes: number;
  total_blocked_outflows: number;
  alert_queue_min_p: number;
  notable_event_min_p: number;
  public_account_count: number;
  total_exported_accounts: number;
  disclaimer: string;
}

export interface TimelineBucket {
  hour_idx: number;
  t_sec: number;
  txn_count: number;
  volume: number;
  alert_count: number;
  freeze_count: number;
  blocked_count: number;
}

/** [t_sec, src, dst, amount, channel_idx, is_blocked (0|1)] */
export type CompactTxn = [number, string, string, number, number, 0 | 1];

export interface NotableEvent {
  kind: "freeze" | "blocked" | "alert";
  t_sec: number;
  txn_id: string;
  account_id: string;
  counterparty_id?: string;
  amount: number;
  balance?: number;
  p_cal?: number;
  p_raw?: number;
  channel: string;
  dir?: string;
}

export interface FreezeRecord {
  account_id: string;
  txn_id: string;
  t_sec: number;
  p_cal: number;
  p_raw: number;
  balance: number;
  account_type: string;
  false_freeze_cost: number;
}

export interface BlockedOutflowRecord {
  txn_id: string;
  t_sec: number;
  source_id: string;
  destination_id: string;
  amount: number;
  channel: string;
}

export interface AccountScorePoint {
  t_sec: number;
  txn_id: string;
  dir: "in" | "out";
  amt: number;
  ch: string;
  bal: number;
  p_raw: number;
  p_cal: number;
  action: "CLEAR" | "FREEZE" | "REVIEW";
}

export interface EgoEdge {
  src: string;
  dst: string;
  total_amt: number;
  count: number;
  blocked_count: number;
  channels: string[];
  is_window: boolean;
}

export interface ExplanationReason {
  feature: string;
  value: number;
  contribution: number;
  effect: "raised" | "lowered";
  text: string;
}

export interface DecisionExplanation {
  label: string;
  t_sec: number;
  txn_id: string;
  action: string;
  base_margin: number;
  raw_margin: number;
  p_raw: number;
  p_cal: number;
  note: string;
  reasons: ExplanationReason[];
}

export interface AccountDetail {
  id: string;
  account_type: string;
  bank_id: string;
  false_freeze_cost: number;
  visible_without_reveal: boolean;
  frozen: boolean;
  frozen_at_sec: number | null;
  balance_end: number;
  blocked_outflows: number;
  n_txns_window: number;
  peak_p_cal: number;
  peak_p_raw: number;
  scores: AccountScorePoint[];
  edges: EgoEdge[];
  explanations: DecisionExplanation[];
}

export interface GroundTruthAccount {
  is_mule: boolean;
  is_active_mule: boolean;
  is_rent_split_target: boolean;
  outcome: "catch" | "miss" | "false_freeze" | "cleared";
  stolen_held_at_freeze: number;
  stolen_held_after_freeze: number;
  first_stolen_inflow_sec: number | null;
}

export interface GroundTruthSummary {
  active_mules: number;
  caught: number;
  missed: number;
  false_freezes: number;
  rent_split_targets: number;
}

export interface DemoData {
  meta: DemoMeta;
  timeline_buckets: TimelineBucket[];
  txns: CompactTxn[];
  notable_events: NotableEvent[];
  freezes: FreezeRecord[];
  blocked_outflows: BlockedOutflowRecord[];
  accounts: Record<string, AccountDetail>;
  ground_truth: {
    summary: GroundTruthSummary;
    accounts: Record<string, GroundTruthAccount>;
  };
}

export interface Ci95 {
  mean: number;
  std: number;
  ci95_low: number;
  ci95_high: number;
}

export interface DetectorMetrics {
  rows: number;
  positives: number;
  positive_rate: number;
  accounts: number;
  positive_accounts: number;
  pr_auc_decision_raw: number;
  pr_auc_decision_cal: number;
  pr_auc_account_raw_max: number;
  pr_auc_account_cal_max: number;
  brier_raw: number;
  brier_cal: number;
  first3_recall_cal_p010?: number;
  first3_recall_cal_p050?: number;
  first3_rs_fpr_cal_p050?: number;
}

export interface V2ModelResult {
  model_version: string;
  bundle_sha256: string;
  is_context_only: boolean;
  threshold: number;
  net_at_freeze_sum: number;
  net_total_sum: number;
  net_at_freeze_per_seed_ci95: Ci95;
  net_total_per_seed_ci95: Ci95;
  in_window_recovery_per_seed_ci95: Ci95;
  in_window_recovery_pooled: number;
  false_freezes: number;
  total_legit: number;
  false_freeze_rate_pooled: number;
  ff_rate_per_seed_ci95: Ci95;
  ff_target_status: "PASS" | "FAIL";
  active_mules_caught: number;
  total_active_mules: number;
  active_mules_missed: number;
  active_mule_miss_rate: number;
  freeze_precision: number | null;
  total_frozen_for_precision: number;
  detector_metrics: DetectorMetrics;
}

export interface Phase0NoGo {
  source: string;
  tuning_seeds: string;
  window_days: [number, number];
  cost_multiplier: number;
  ff_cap: number;
  verdict: string;
  baseline_threshold: number;
  baseline_net_at_freeze_mean: number;
  baseline_net_total_mean: number;
  baseline_ff_rate: number;
  active_mules_caught: number;
  total_active_mules: number;
  active_mules_missed: number;
  same_mules_oracle_net_at_freeze_mean: number;
  deciding_diff_mean: number;
  deciding_diff_pct_of_baseline: number;
  n_seeds: number;
  t_crit: number;
  deciding_diff_ci95_low: number;
  deciding_diff_ci95_high: number;
  oracle_timing_peak_net_at_freeze_mean: number;
  oracle_timing_peak_in_window_recovery: number;
  wait_from_trigger_diff_mean: number;
  wait_from_trigger_ci95_low: number;
  wait_from_trigger_ci95_high: number;
  oracle_v1_first_inflow_net_at_freeze_mean: number;
  detection_gap_upper_bound_mean: number;
  note: string;
}

export interface ShareOfOracle {
  pooled: number;
  mean: number;
  ci95_low: number;
  ci95_high: number;
}

export interface V1PolicyResult {
  policy: string;
  cost_multiplier: number;
  threshold: number | null;
  never_freeze: boolean;
  net_total_sum: number;
  net_at_freeze_sum: number;
  stolen_held_total: number;
  stolen_held_at_freeze: number;
  stolen_held_after_freeze: number;
  total_stolen_received: number;
  recovery_rate_pooled: number;
  false_freezes: number;
  total_legit: number;
  false_freeze_rate: number;
  ff_target_status: "PASS" | "FAIL";
  accounts_frozen: number;
  mules_frozen: number;
  total_mules: number;
  net_total_per_seed_ci95: Ci95;
  net_at_freeze_per_seed_ci95: Ci95;
  recovery_rate_per_seed_ci95: Ci95;
  ff_rate_per_seed_ci95: Ci95;
  freeze_precision: number | null;
  share_of_oracle_post_hoc: ShareOfOracle | null;
}

export interface ResultsData {
  generated_at_utc: string;
  simulated: boolean;
  sources: Record<string, string>;
  definitions: Record<string, string>;
  v2: {
    run_at_utc: string;
    config_hash: string;
    bundle_path: string;
    bundle_frozen_at_utc: string;
    test_seeds: number[];
    window_days: [number, number];
    cost_multiplier: number;
    use_calibrated_scores: boolean;
    test_ff_limit: number;
    total_active_mules: number;
    oracle_timing_peak_context_per_seed_ci95: Ci95;
    models: Record<string, V2ModelResult>;
    paired_lc40_minus_lc5: {
      net_at_freeze_diff_ci95: Ci95;
      net_total_diff_ci95: Ci95;
      in_window_recovery_diff_ci95: Ci95;
      ff_rate_diff_ci95: Ci95;
      active_mules_diff: number;
    };
    gate_2: {
      cond_paired_ci_above_zero: boolean;
      cond_lc40_ff_le_005: boolean;
      verdict: string;
    };
  };
  phase0_no_go: Phase0NoGo;
  v1: {
    run_at_utc: string;
    config_hash: string;
    model_version: string;
    bundle_frozen_at_utc: string;
    seeds: number[];
    window_days: [number, number];
    false_freeze_target: number;
    headline: {
      cost_multiplier: number;
      primary_metric: string;
      false_freeze_target: number;
      tuned_ff_le_005: V1PolicyResult;
      ev_recent_inflow: V1PolicyResult;
    };
    policy_results: V1PolicyResult[];
    detector_metrics: Record<string, DetectorMetrics>;
    decision_latency_ms: {
      count: number;
      mean_ms: number;
      p50_ms: number;
      p95_ms: number;
      p99_ms: number;
      max_ms: number;
    };
  };
  limitations: string[];
}
