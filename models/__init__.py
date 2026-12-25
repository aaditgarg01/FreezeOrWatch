"""LightGBM mule detector package (v1)."""

from models.dataset import (
    LabeledSplit,
    build_labeled_split,
    evaluate_predictions,
    train_and_calibrate_variant,
)
from models.detector import (
    DetectorConfig,
    DetectorPrediction,
    DetectorProtocol,
    MuleDetector,
    VariantName,
    load_detector,
    variant_to_flags,
)

__all__ = [
    "DetectorConfig",
    "DetectorPrediction",
    "DetectorProtocol",
    "LabeledSplit",
    "MuleDetector",
    "VariantName",
    "build_labeled_split",
    "evaluate_predictions",
    "load_detector",
    "train_and_calibrate_variant",
    "variant_to_flags",
]
