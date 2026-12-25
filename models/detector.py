"""LightGBM mule detector with isotonic calibration and fail-safe REVIEW fallback.

Design invariants:
- Explicit feature allowlist bound at construction (`feature_columns`).
- Saves `model_version`, `variant`, `feature_columns`, `config_hash`, and fixed
  hyperparameters alongside the serialized estimator and isotonic calibrator.
- Any missing/corrupted artifact, missing feature, non-finite value, or inference
  error returns `DetectorPrediction(status="REVIEW", p_mule=None, action_override="REVIEW")`
  and NEVER raises or auto-freezes.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Mapping, Optional, Protocol, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from features.schema import FORBIDDEN_FEATURE_COLUMNS, get_feature_columns

VariantName = Literal["full", "no_graph", "txn_only"]
PredictionStatus = Literal["OK", "REVIEW"]


def variant_to_flags(variant: VariantName) -> Tuple[bool, bool]:
    """Map variant name to `(include_graph, txn_only)` flags for `features/`."""
    if variant == "full":
        return True, False
    if variant == "no_graph":
        return False, False
    if variant == "txn_only":
        return True, True
    raise ValueError(f"Unknown variant: {variant!r} (expected full|no_graph|txn_only)")


@dataclass(frozen=True)
class DetectorConfig:
    """Small, fixed LightGBM configuration (no large hyperparameter search)."""

    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 25
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    random_state: int = 42
    n_jobs: int = 1


@dataclass(frozen=True)
class DetectorPrediction:
    """Result of scoring one decision row (fail-safe: REVIEW on any error)."""

    status: PredictionStatus
    p_mule: Optional[float]
    p_raw: Optional[float]
    model_version: str
    action_override: Optional[Literal["REVIEW"]] = None
    reason: Optional[str] = None


class DetectorProtocol(Protocol):
    """Pluggable detector interface (v1 LightGBM; later survival/GNN models)."""

    model_version: str
    feature_columns: Tuple[str, ...]
    is_available: bool

    def predict_one(self, features: Mapping[str, float]) -> DetectorPrediction: ...

    def predict_batch(self, X: pd.DataFrame) -> List[DetectorPrediction]: ...


def _review_prediction(model_version: str, reason: str) -> DetectorPrediction:
    return DetectorPrediction(
        status="REVIEW",
        p_mule=None,
        p_raw=None,
        model_version=model_version,
        action_override="REVIEW",
        reason=reason,
    )


class MuleDetector:
    """LightGBM binary classifier + isotonic probability calibrator."""

    def __init__(
        self,
        variant: VariantName,
        config_hash: str,
        model_version: Optional[str] = None,
        detector_config: Optional[DetectorConfig] = None,
        feature_columns: Optional[Sequence[str]] = None,
    ) -> None:
        self.variant: VariantName = variant
        include_graph, txn_only = variant_to_flags(variant)
        default_cols = get_feature_columns(include_graph=include_graph, txn_only=txn_only)
        cols = tuple(feature_columns) if feature_columns is not None else default_cols
        leaked = set(cols) & FORBIDDEN_FEATURE_COLUMNS
        if leaked:
            raise ValueError(f"Forbidden columns in feature_columns: {sorted(leaked)}")
        if len(cols) != len(set(cols)):
            raise ValueError("Duplicate columns in feature_columns")

        self.feature_columns: Tuple[str, ...] = cols
        self.config_hash: str = config_hash
        self.detector_config: DetectorConfig = detector_config or DetectorConfig()
        self.model_version: str = model_version or f"lgbm-{variant}-{config_hash[:8]}-v1"

        self._model: Optional[lgb.LGBMClassifier] = None
        self._calibrator: Optional[IsotonicRegression] = None
        self._load_error: Optional[str] = None
        self.metadata: Dict[str, object] = {}

    @property
    def is_available(self) -> bool:
        return self._model is not None and self._load_error is None

    @property
    def is_calibrated(self) -> bool:
        return self._calibrator is not None

    def _select_matrix(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_columns if c not in X.columns]
        if missing:
            raise KeyError(f"Missing required feature columns: {missing[:5]}")
        arr = X.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite feature value encountered")
        return arr

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Sequence[int] | np.ndarray,
    ) -> "MuleDetector":
        """Fit the base LightGBM classifier on train seeds only."""
        X_arr = self._select_matrix(X_train)
        y_arr = np.asarray(y_train, dtype=int)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Row count mismatch: X={X_arr.shape[0]}, y={y_arr.shape[0]}")
        if np.unique(y_arr).size < 2:
            raise ValueError("Training labels must contain both classes (0 and 1)")

        cfg = self.detector_config
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            num_leaves=cfg.num_leaves,
            min_child_samples=cfg.min_child_samples,
            subsample=cfg.subsample,
            subsample_freq=cfg.subsample_freq,
            colsample_bytree=cfg.colsample_bytree,
            reg_alpha=cfg.reg_alpha,
            reg_lambda=cfg.reg_lambda,
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
            verbose=-1,
        )
        model.fit(X_arr, y_arr)
        self._model = model
        self._calibrator = None
        self._load_error = None
        return self

    def fit_calibrator(
        self,
        X_cal: pd.DataFrame,
        y_cal: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        """Fit isotonic calibration on a later, disjoint calibration split.

        Returns the in-sample calibrated probabilities on `X_cal`.
        """
        if not self.is_available:
            raise RuntimeError("Cannot calibrate before fitting base model")
        raw_probs = self.predict_raw_proba(X_cal)
        y_arr = np.asarray(y_cal, dtype=int)
        if raw_probs.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Row count mismatch: X={raw_probs.shape[0]}, y={y_arr.shape[0]}")
        if np.unique(y_arr).size < 2:
            raise ValueError("Calibration labels must contain both classes (0 and 1)")

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_probs, y_arr)
        self._calibrator = iso
        return np.clip(iso.predict(raw_probs), 0.0, 1.0)

    def predict_raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_available or self._model is None:
            raise RuntimeError(self._load_error or "Model is not loaded")
        X_arr = self._select_matrix(X)
        return np.asarray(self._model.predict_proba(X_arr)[:, 1], dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw_proba(X)
        if self._calibrator is None:
            return raw
        return np.clip(np.asarray(self._calibrator.predict(raw), dtype=np.float64), 0.0, 1.0)

    def predict_one(self, features: Mapping[str, float]) -> DetectorPrediction:
        """Score a single decision row; returns REVIEW on any failure (never raises)."""
        if not self.is_available or self._model is None:
            return _review_prediction(
                self.model_version,
                self._load_error or "model_unavailable",
            )
        try:
            row = []
            for col in self.feature_columns:
                if col not in features:
                    return _review_prediction(self.model_version, f"missing_feature:{col}")
                val = float(features[col])
                if not np.isfinite(val):
                    return _review_prediction(self.model_version, f"non_finite_feature:{col}")
                row.append(val)
            arr = np.asarray([row], dtype=np.float64)
            booster = getattr(self._model, "booster_", None)
            if booster is not None:
                p_raw = float(booster.predict(arr)[0])
            else:
                p_raw = float(self._model.predict_proba(arr)[0, 1])
            if self._calibrator is not None:
                if hasattr(self._calibrator, "X_thresholds_") and hasattr(
                    self._calibrator, "y_thresholds_"
                ):
                    p_cal = float(
                        np.clip(
                            np.interp(
                                p_raw,
                                self._calibrator.X_thresholds_,
                                self._calibrator.y_thresholds_,
                            ),
                            0.0,
                            1.0,
                        )
                    )
                else:
                    p_cal = float(np.clip(self._calibrator.predict([p_raw])[0], 0.0, 1.0))
            else:
                p_cal = p_raw
            if not (np.isfinite(p_raw) and np.isfinite(p_cal)):
                return _review_prediction(self.model_version, "non_finite_prediction")
            return DetectorPrediction(
                status="OK",
                p_mule=p_cal,
                p_raw=p_raw,
                model_version=self.model_version,
            )
        except Exception as exc:  # noqa: BLE001
            return _review_prediction(self.model_version, f"inference_error:{type(exc).__name__}")

    def predict_batch(self, X: pd.DataFrame) -> List[DetectorPrediction]:
        """Score a batch safely; falls back to REVIEW for all rows on any error."""
        if not self.is_available or self._model is None:
            reason = self._load_error or "model_unavailable"
            return [_review_prediction(self.model_version, reason) for _ in range(len(X))]
        try:
            raw = self.predict_raw_proba(X)
            cal = (
                np.clip(np.asarray(self._calibrator.predict(raw), dtype=np.float64), 0.0, 1.0)
                if self._calibrator is not None
                else raw
            )
            if not (np.isfinite(raw).all() and np.isfinite(cal).all()):
                return [
                    _review_prediction(self.model_version, "non_finite_prediction")
                    for _ in range(len(X))
                ]
            return [
                DetectorPrediction(
                    status="OK",
                    p_mule=float(pc),
                    p_raw=float(pr),
                    model_version=self.model_version,
                )
                for pr, pc in zip(raw, cal)
            ]
        except Exception as exc:  # noqa: BLE001
            reason = f"inference_error:{type(exc).__name__}"
            return [_review_prediction(self.model_version, reason) for _ in range(len(X))]

    def feature_importances(self, importance_type: Literal["gain", "split"] = "gain") -> pd.DataFrame:
        """Return LightGBM feature importances sorted descending."""
        if not self.is_available or self._model is None:
            raise RuntimeError(self._load_error or "Model is not loaded")
        values = self._model.booster_.feature_importance(importance_type=importance_type)
        df = pd.DataFrame(
            {"feature": list(self.feature_columns), f"importance_{importance_type}": values}
        )
        return df.sort_values(f"importance_{importance_type}", ascending=False).reset_index(drop=True)

    def save(self, out_dir: str | Path, extra_metadata: Optional[Dict[str, object]] = None) -> Path:
        """Persist serialized model/calibrator plus human-readable `metadata.json`."""
        if not self.is_available or self._model is None:
            raise RuntimeError("Cannot save an unfitted model")
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)

        bundle_path = dest / "bundle.pkl"
        with bundle_path.open("wb") as fh:
            pickle.dump(
                {"model": self._model, "calibrator": self._calibrator},
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        meta: Dict[str, object] = {
            "model_version": self.model_version,
            "variant": self.variant,
            "config_hash": self.config_hash,
            "feature_columns": list(self.feature_columns),
            "calibrated": self.is_calibrated,
            "detector_config": asdict(self.detector_config),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if extra_metadata:
            meta.update(extra_metadata)
        self.metadata = meta

        (dest / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return dest

    @classmethod
    def unavailable(
        cls,
        reason: str,
        model_version: str = "unavailable",
        variant: VariantName = "full",
        config_hash: str = "unknown",
    ) -> "MuleDetector":
        """Construct a fail-safe unavailable detector that always returns REVIEW."""
        det = cls(variant=variant, config_hash=config_hash, model_version=model_version)
        det._load_error = reason
        return det


def load_detector(model_dir: str | Path) -> MuleDetector:
    """Load a saved MuleDetector; returns an unavailable REVIEW-only detector on failure."""
    src = Path(model_dir)
    meta_path = src / "metadata.json"
    bundle_path = src / "bundle.pkl"
    if not meta_path.is_file() or not bundle_path.is_file():
        return MuleDetector.unavailable(
            reason=f"artifact_missing:{src}",
            model_version="missing",
        )
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with bundle_path.open("rb") as fh:
            payload = pickle.load(fh)
        det = MuleDetector(
            variant=meta["variant"],
            config_hash=meta["config_hash"],
            model_version=meta["model_version"],
            detector_config=DetectorConfig(**meta["detector_config"]),
            feature_columns=meta["feature_columns"],
        )
        model = payload.get("model")
        if model is None:
            return MuleDetector.unavailable(
                reason="corrupt_bundle:missing_model",
                model_version=str(meta.get("model_version", "corrupt")),
            )
        det._model = model
        det._calibrator = payload.get("calibrator")
        det.metadata = meta
        det._load_error = None
        return det
    except Exception as exc:  # noqa: BLE001
        return MuleDetector.unavailable(
            reason=f"load_failed:{type(exc).__name__}",
            model_version="corrupt",
        )
