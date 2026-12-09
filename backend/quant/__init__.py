"""Quantitative calibration, bounded log-odds updates, and portfolio risk engine."""

from backend.quant.calibrator import (
    CalibrationDiagnostics,
    QuantEngineResult,
    QuantStockForecast,
    iter_embargoed_date_folds,
    train_and_predict_quant,
)
from backend.quant.features import FEATURE_COLUMNS, HORIZON_TRADING_DAYS, build_feature_panel
from backend.quant.portfolio import (
    PortfolioAllocation,
    compute_historical_drawdown,
    optimize_fractional_kelly_portfolio,
)
from backend.quant.updater import (
    VALID_CONVICTION_SCORES,
    ProbabilityUpdate,
    update_probability_log_odds,
)

__all__ = [
    "CalibrationDiagnostics",
    "FEATURE_COLUMNS",
    "HORIZON_TRADING_DAYS",
    "PortfolioAllocation",
    "ProbabilityUpdate",
    "QuantEngineResult",
    "QuantStockForecast",
    "VALID_CONVICTION_SCORES",
    "build_feature_panel",
    "compute_historical_drawdown",
    "iter_embargoed_date_folds",
    "optimize_fractional_kelly_portfolio",
    "train_and_predict_quant",
    "update_probability_log_odds",
]
