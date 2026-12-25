"""CLI entrypoint to train & calibrate v1 LightGBM variants (never touches test seeds)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from models.dataset import train_and_calibrate_variant
from models.detector import VariantName
from simulator.config import load_config


def _print_report(
    variant: VariantName,
    model_version: str,
    cfg_hash: str,
    train_rows: int,
    train_pos: int,
    metrics: dict[str, object],
    top_gain,
    out_dir: Path,
) -> None:
    print(f"\n=== Variant: {variant} ({model_version}, config_hash={cfg_hash}) ===")
    print(f"Saved to: {out_dir}")
    print(f"Train split: rows={train_rows}, positives={train_pos} ({train_pos/train_rows:.3%})")
    print(
        f"Cal split  : rows={metrics['rows']}, positives={metrics['positives']} "
        f"({metrics['positive_rate']:.3%}), accounts={metrics['accounts']} "
        f"(pos_accts={metrics['positive_accounts']}), "
        f"excluded_pre={metrics['excluded_pre_inflow']}, excluded_drained={metrics['excluded_drained']}"
    )
    print("Note: calibrated scores on calibration seeds (200-202) are IN-SAMPLE.")
    print(f"  PR-AUC decision  | raw={metrics['pr_auc_decision_raw']:.4f} | cal(in-sample)={metrics['pr_auc_decision_cal']:.4f}")
    print(f"  PR-AUC acct(max) | raw={metrics['pr_auc_account_raw_max']:.4f} | cal(in-sample)={metrics['pr_auc_account_cal_max']:.4f}")
    print(f"  Brier score      | raw={metrics['brier_raw']:.6f} | cal(in-sample)={metrics['brier_cal']:.6f}")
    print(
        f"  First-3 stage    | mule_rows={metrics['first3_mule_rows']}, rs_rows={metrics['first3_rs_rows']}"
    )
    print(
        f"    Recall vs all  | raw p>=0.1: {metrics['first3_recall_raw_p010']:.3f}, "
        f"p>=0.5: {metrics['first3_recall_raw_p050']:.3f}, p>=0.9: {metrics['first3_recall_raw_p090']:.3f} | "
        f"cal(in-sample) p>=0.1: {metrics['first3_recall_cal_p010']:.3f}, "
        f"p>=0.5: {metrics['first3_recall_cal_p050']:.3f}, p>=0.9: {metrics['first3_recall_cal_p090']:.3f}"
    )
    print(
        f"    Same-stage RS  | FPR raw p>=0.1: {metrics['first3_rs_fpr_raw_p010']:.3f}, "
        f"p>=0.5: {metrics['first3_rs_fpr_raw_p050']:.3f} | "
        f"cal(in-sample) p>=0.1: {metrics['first3_rs_fpr_cal_p010']:.3f}, "
        f"p>=0.5: {metrics['first3_rs_fpr_cal_p050']:.3f}"
    )
    print(
        f"    First-3 vs all PR-AUC | raw={metrics['first3_vs_all_pr_auc_raw']:.4f} | "
        f"cal(in-sample)={metrics['first3_vs_all_pr_auc_cal']:.4f}"
    )
    print(
        f"    First-3 vs RS  PR-AUC | raw={metrics['first3_vs_rs_pr_auc_raw']:.4f} | "
        f"cal(in-sample)={metrics['first3_vs_rs_pr_auc_cal']:.4f} | "
        f"ROC-AUC raw={metrics['first3_vs_rs_roc_auc_raw']:.4f} | "
        f"cal(in-sample)={metrics['first3_vs_rs_roc_auc_cal']:.4f}"
    )
    print("  Top 10 feature importances (gain):")
    for row in top_gain.head(10).itertuples(index=False):
        print(f"    {row.feature:28s}: {row.importance_gain:10.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & calibrate v1 LightGBM mule detectors.")
    parser.add_argument("--config", default="configs/v1_default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--variant",
        default="all",
        choices=["full", "no_graph", "txn_only", "all"],
        help="Detector feature variant to train.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/models",
        help="Directory to save model artifacts (gitignored under data/).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    variants: List[VariantName] = (
        ["full", "no_graph", "txn_only"] if args.variant == "all" else [args.variant]  # type: ignore[list-item]
    )

    for variant in variants:
        det, train_split, cal_split, metrics = train_and_calibrate_variant(cfg, variant)
        dest = Path(args.out_dir) / variant
        det.save(
            dest,
            extra_metadata={
                "train_seeds": list(cfg.splits.train_seeds),
                "cal_seeds": list(cfg.splits.cal_seeds),
                "train_window_days": list(cfg.splits.train_window_days),
                "cal_window_days": list(cfg.splits.cal_window_days),
                "train_rows": int(len(train_split.y)),
                "train_positives": int(train_split.y.sum()),
                "cal_metrics_in_sample_note": (
                    "Isotonic calibration was fit on cal_seeds/cal_window_days; "
                    "calibrated metrics on cal_seeds are in-sample."
                ),
                "cal_metrics": metrics,
            },
        )
        _print_report(
            variant=variant,
            model_version=det.model_version,
            cfg_hash=det.config_hash,
            train_rows=len(train_split.y),
            train_pos=int(train_split.y.sum()),
            metrics=metrics,
            top_gain=det.feature_importances("gain"),
            out_dir=dest,
        )


if __name__ == "__main__":
    main()
