"""Embargoed time-split calibration engine producing Brier-calibrated P_quant."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.quant.features import FEATURE_COLUMNS, HORIZON_TRADING_DAYS


@dataclass(frozen=True)
class QuantStockForecast:
    """Calibrated baseline forecast and trailing indicators for one stock at cutoff T."""

    company_code: str
    sector: str
    latest_date: str
    latest_close: float
    quant_probability: float
    annualized_volatility: float
    momentum_20d: float
    rsi_14d: float
    relative_strength_20d: float


@dataclass(frozen=True)
class CalibrationDiagnostics:
    """Model comparison and Brier calibration summary across embargoed folds."""

    selected_model: str
    calibration_method: str
    oof_brier_raw: float
    oof_brier_calibrated: float
    train_sample_count: int
    cutoff_date: str


@dataclass(frozen=True)
class QuantEngineResult:
    """Complete quant output up to cutoff date T."""

    predictions: dict[str, QuantStockForecast]
    diagnostics: CalibrationDiagnostics
    daily_returns_matrix: pd.DataFrame


def iter_embargoed_date_folds(
    sorted_unique_dates: list[str],
    num_splits: int = 4,
    embargo_steps: int = HORIZON_TRADING_DAYS,
) -> list[tuple[set[str], set[str]]]:
    """Build expanding time-series date folds separated by a 4-week embargo gap."""
    total_dates = len(sorted_unique_dates)
    if total_dates < num_splits + 2:
        return []

    chunk_size = max(1, total_dates // (num_splits + 1))
    folds: list[tuple[set[str], set[str]]] = []
    for split_index in range(1, num_splits + 1):
        val_start = split_index * chunk_size
        val_end = (
            (split_index + 1) * chunk_size
            if split_index < num_splits
            else total_dates
        )
        train_end = val_start - embargo_steps
        if train_end <= 5 or val_start >= total_dates:
            continue
        train_dates = set(sorted_unique_dates[:train_end])
        val_dates = set(sorted_unique_dates[val_start:val_end])
        if train_dates and val_dates:
            folds.append((train_dates, val_dates))
    return folds


def _to_logits(probabilities: np.ndarray) -> np.ndarray:
    """Convert probabilities safely to log-odds features for Platt scaling."""
    clipped = np.clip(probabilities, 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def _fit_and_apply_calibrator(
    method: str,
    train_probs: np.ndarray,
    train_targets: np.ndarray,
    eval_probs: np.ndarray,
) -> np.ndarray:
    """Fit Platt scaling or Isotonic regression on OOF predictions and score eval_probs."""
    if method == "identity" or len(np.unique(train_targets)) < 2:
        return np.clip(eval_probs, 0.02, 0.98)
    if method == "platt":
        platt_model = LogisticRegression(C=1.0, max_iter=500)
        platt_model.fit(_to_logits(train_probs), train_targets)
        calibrated = platt_model.predict_proba(_to_logits(eval_probs))[:, 1]
        return np.clip(calibrated, 0.02, 0.98)
    if method == "isotonic":
        iso_model = IsotonicRegression(out_of_bounds="clip")
        iso_model.fit(train_probs, train_targets)
        calibrated = iso_model.predict(eval_probs)
        return np.clip(calibrated, 0.02, 0.98)
    raise ValueError(f"Unsupported calibration method: {method}")


def _build_candidate_models() -> dict[str, Pipeline]:
    """Create baseline Logistic Regression and HistGradientBoosting pipelines."""
    logistic_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=0.5, max_iter=1000)),
        ]
    )
    gbdt_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_depth=3,
                    learning_rate=0.05,
                    max_iter=80,
                    min_samples_leaf=20,
                    random_state=42,
                ),
            ),
        ]
    )
    return {
        "logistic_regression": logistic_pipeline,
        "hist_gradient_boosting": gbdt_pipeline,
    }


def _evaluate_model_and_calibrator(
    train_frame: pd.DataFrame,
    feature_columns: list[str],
    folds: list[tuple[set[str], set[str]]],
) -> tuple[str, str, float, float, Pipeline, np.ndarray, np.ndarray]:
    """Select the lowest-OOF-Brier model and calibration method without future leakage."""
    candidate_models = _build_candidate_models()
    best_model_name = "logistic_regression"
    best_calibration_method = "identity"
    best_raw_brier = 1.0
    best_calibrated_brier = 1.0
    best_oof_probs = np.array([], dtype=float)
    best_oof_targets = np.array([], dtype=float)
    best_pipeline = candidate_models["logistic_regression"]

    for model_name, base_pipeline in candidate_models.items():
        fold_oof_probs: list[np.ndarray] = []
        fold_oof_targets: list[np.ndarray] = []
        fold_boundaries: list[int] = []

        for train_dates, val_dates in folds:
            train_slice = train_frame.loc[train_frame["date"].isin(train_dates)]
            val_slice = train_frame.loc[train_frame["date"].isin(val_dates)]
            train_targets = train_slice["target_beats_index"].to_numpy(dtype=int)
            val_targets = val_slice["target_beats_index"].to_numpy(dtype=int)
            if len(np.unique(train_targets)) < 2 or len(val_targets) == 0:
                continue

            fitted_fold_model = clone(base_pipeline)
            fitted_fold_model.fit(
                train_slice[feature_columns],
                train_targets,
            )
            predicted_val = fitted_fold_model.predict_proba(val_slice[feature_columns])[:, 1]
            fold_oof_probs.append(predicted_val)
            fold_oof_targets.append(val_targets)
            fold_boundaries.append(len(predicted_val))

        if not fold_oof_probs:
            continue

        combined_oof_probs = np.concatenate(fold_oof_probs)
        combined_oof_targets = np.concatenate(fold_oof_targets)
        raw_brier = float(brier_score_loss(combined_oof_targets, combined_oof_probs))

        # Nested chronological evaluation for Platt vs Isotonic vs Identity
        selected_method = "identity"
        selected_brier = raw_brier
        if len(fold_oof_probs) >= 2:
            method_scores: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
                "identity": [],
                "platt": [],
                "isotonic": [],
            }
            for eval_fold_idx in range(1, len(fold_oof_probs)):
                prior_probs = np.concatenate(fold_oof_probs[:eval_fold_idx])
                prior_targets = np.concatenate(fold_oof_targets[:eval_fold_idx])
                current_probs = fold_oof_probs[eval_fold_idx]
                current_targets = fold_oof_targets[eval_fold_idx]
                for cal_method in ("identity", "platt", "isotonic"):
                    calibrated_slice = _fit_and_apply_calibrator(
                        cal_method,
                        prior_probs,
                        prior_targets,
                        current_probs,
                    )
                    method_scores[cal_method].append((current_targets, calibrated_slice))

            brier_by_method: dict[str, float] = {}
            for cal_method, pairs in method_scores.items():
                all_targets = np.concatenate([pair[0] for pair in pairs])
                all_preds = np.concatenate([pair[1] for pair in pairs])
                brier_by_method[cal_method] = float(brier_score_loss(all_targets, all_preds))

            platt_brier = brier_by_method["platt"]
            iso_brier = brier_by_method["isotonic"]
            id_brier = brier_by_method["identity"]

            if platt_brier <= id_brier:
                selected_method = "platt"
                selected_brier = platt_brier
            if iso_brier + 0.002 < min(platt_brier, id_brier):
                selected_method = "isotonic"
                selected_brier = iso_brier

        if selected_brier < best_calibrated_brier:
            best_model_name = model_name
            best_calibration_method = selected_method
            best_raw_brier = raw_brier
            best_calibrated_brier = selected_brier
            best_oof_probs = combined_oof_probs
            best_oof_targets = combined_oof_targets
            best_pipeline = clone(base_pipeline)

    return (
        best_model_name,
        best_calibration_method,
        best_raw_brier,
        best_calibrated_brier,
        best_pipeline,
        best_oof_probs,
        best_oof_targets,
    )


def train_and_predict_quant(
    feature_panel: pd.DataFrame,
    cutoff_date: str,
    probability_floor: float = 0.02,
    probability_ceiling: float = 0.98,
) -> QuantEngineResult:
    """Train calibrated baseline up to cutoff T and emit P_quant at latest available date."""
    if feature_panel.empty:
        raise ValueError("Feature panel is empty; cannot train quantitative model.")

    bounded_panel = feature_panel.loc[feature_panel["date"] <= cutoff_date].copy()
    feature_cols = list(FEATURE_COLUMNS)

    train_frame = bounded_panel.dropna(subset=["target_beats_index"]).copy()
    train_frame = train_frame.dropna(
        subset=["momentum_60d", "volatility_60d", "relative_strength_60d"]
    ).sort_values(["date", "company_code"])

    unique_train_dates = sorted(train_frame["date"].unique().tolist())
    folds = iter_embargoed_date_folds(unique_train_dates, num_splits=4)

    latest_per_company = (
        bounded_panel.sort_values(["company_code", "date"])
        .groupby("company_code", as_index=False)
        .tail(1)
    )

    fallback_rate = float(train_frame["target_beats_index"].mean()) if len(train_frame) > 0 else 0.5
    if math.isnan(fallback_rate):
        fallback_rate = 0.5

    if len(train_frame) < 40 or not folds or train_frame["target_beats_index"].nunique() < 2:
        selected_model = "empirical_base_rate"
        calibration_method = "identity"
        oof_brier_raw = 0.25
        oof_brier_calibrated = 0.25
        predicted_probs = np.full(len(latest_per_company), fallback_rate, dtype=float)
    else:
        (
            selected_model,
            calibration_method,
            oof_brier_raw,
            oof_brier_calibrated,
            chosen_pipeline,
            oof_probs,
            oof_targets,
        ) = _evaluate_model_and_calibrator(train_frame, feature_cols, folds)

        if len(oof_probs) == 0:
            selected_model = "empirical_base_rate"
            calibration_method = "identity"
            oof_brier_raw = 0.25
            oof_brier_calibrated = 0.25
            predicted_probs = np.full(len(latest_per_company), fallback_rate, dtype=float)
        else:
            chosen_pipeline.fit(
                train_frame[feature_cols],
                train_frame["target_beats_index"].to_numpy(dtype=int),
            )
            raw_latest = chosen_pipeline.predict_proba(latest_per_company[feature_cols])[:, 1]
            predicted_probs = _fit_and_apply_calibrator(
                calibration_method,
                oof_probs,
                oof_targets,
                raw_latest,
            )

    predicted_probs = np.clip(predicted_probs, probability_floor, probability_ceiling)

    predictions: dict[str, QuantStockForecast] = {}
    for row_position, (row_index, stock_row) in enumerate(latest_per_company.iterrows()):
        del row_index
        daily_vol = float(stock_row.get("volatility_60d") or stock_row.get("volatility_20d") or 0.015)
        if math.isnan(daily_vol) or daily_vol <= 0.0:
            daily_vol = 0.015
        annualized_vol = daily_vol * math.sqrt(252.0)

        mom_20d = float(stock_row.get("momentum_20d") or 0.0)
        rsi_14d = float(stock_row.get("rsi_14d") or 0.5)
        rel_strength_20d = float(stock_row.get("relative_strength_20d") or 0.0)

        company_code = str(stock_row["company_code"])
        predictions[company_code] = QuantStockForecast(
            company_code=company_code,
            sector=str(stock_row.get("sector", "Unknown")),
            latest_date=str(stock_row["date"]),
            latest_close=round(float(stock_row["close"]), 4),
            quant_probability=round(float(predicted_probs[row_position]), 6),
            annualized_volatility=round(float(annualized_vol), 6),
            momentum_20d=round(0.0 if math.isnan(mom_20d) else mom_20d, 6),
            rsi_14d=round(0.5 if math.isnan(rsi_14d) else rsi_14d, 6),
            relative_strength_20d=round(
                0.0 if math.isnan(rel_strength_20d) else rel_strength_20d, 6
            ),
        )

    returns_pivot = (
        bounded_panel.pivot(index="date", columns="company_code", values="daily_return")
        .sort_index()
        .fillna(0.0)
    )

    diagnostics = CalibrationDiagnostics(
        selected_model=selected_model,
        calibration_method=calibration_method,
        oof_brier_raw=round(oof_brier_raw, 6),
        oof_brier_calibrated=round(oof_brier_calibrated, 6),
        train_sample_count=int(len(train_frame)),
        cutoff_date=cutoff_date,
    )
    return QuantEngineResult(
        predictions=predictions,
        diagnostics=diagnostics,
        daily_returns_matrix=returns_pivot,
    )
