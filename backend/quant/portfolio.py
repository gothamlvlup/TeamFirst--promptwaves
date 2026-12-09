"""Deterministic fractional Kelly portfolio optimizer and drawdown stress test."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


@dataclass(frozen=True)
class PortfolioAllocation:
    """Final portfolio weights, sector breakdown, and deterministic risk telemetry."""

    stock_weights: dict[str, float]
    sector_weights: dict[str, float]
    cash_weight: float
    expected_annual_return: float
    expected_annual_volatility: float
    expected_sharpe_ratio: float
    worst_historical_drawdown: float
    worst_4w_return: float
    stress_scale_factor: float


def compute_historical_drawdown(
    weights: np.ndarray,
    returns_array: np.ndarray,
) -> tuple[float, float]:
    """Compute historical peak-to-trough max drawdown and worst 20-day return."""
    if len(returns_array) == 0 or float(np.sum(weights)) <= 1e-12:
        return 0.0, 0.0

    portfolio_daily = returns_array @ weights
    cumulative_wealth = np.cumprod(1.0 + portfolio_daily)
    running_peaks = np.maximum.accumulate(cumulative_wealth)
    drawdowns = np.where(running_peaks > 0.0, (running_peaks - cumulative_wealth) / running_peaks, 0.0)
    max_drawdown = float(np.max(drawdowns))

    if len(portfolio_daily) >= 20:
        rolling_20d = []
        for end_index in range(20, len(portfolio_daily) + 1):
            window_return = float(np.prod(1.0 + portfolio_daily[end_index - 20 : end_index]) - 1.0)
            rolling_20d.append(window_return)
        worst_4w_return = min(rolling_20d)
    else:
        worst_4w_return = float(cumulative_wealth[-1] - 1.0)

    return max_drawdown, worst_4w_return


def _estimate_annual_covariance(returns_array: np.ndarray) -> np.ndarray:
    """Estimate annualized covariance matrix via Ledoit-Wolf shrinkage."""
    num_rows, num_assets = returns_array.shape
    if num_rows >= 10:
        cov_daily = LedoitWolf().fit(returns_array).covariance_
    elif num_rows >= 2:
        cov_daily = np.cov(returns_array, rowvar=False)
        if cov_daily.ndim == 0:
            cov_daily = np.array([[float(cov_daily)]])
    else:
        cov_daily = np.eye(num_assets) * (0.015 ** 2)

    annual_cov = np.asarray(cov_daily, dtype=float) * 252.0
    # Ensure positive semi-definite diagonal floor
    annual_cov = annual_cov + np.eye(num_assets) * 1e-6
    return annual_cov


def optimize_fractional_kelly_portfolio(
    company_codes: list[str],
    sectors: dict[str, str],
    final_probabilities: dict[str, float],
    daily_returns_matrix: pd.DataFrame,
    kelly_fraction: float = 0.25,
    max_single_stock_weight: float = 0.10,
    max_sector_weight: float = 0.25,
    max_stress_drawdown: float = 0.15,
    skill_ic: float = 0.18,
) -> PortfolioAllocation:
    """Optimize deterministic portfolio weights under stock, sector, and drawdown caps."""
    if not company_codes:
        return PortfolioAllocation(
            stock_weights={},
            sector_weights={},
            cash_weight=1.0,
            expected_annual_return=0.0,
            expected_annual_volatility=0.0,
            expected_sharpe_ratio=0.0,
            worst_historical_drawdown=0.0,
            worst_4w_return=0.0,
            stress_scale_factor=1.0,
        )

    aligned_returns = (
        daily_returns_matrix.reindex(columns=company_codes).fillna(0.0).to_numpy(dtype=float)
    )
    annual_cov = _estimate_annual_covariance(aligned_returns)
    annual_vols = np.sqrt(np.clip(np.diag(annual_cov), 1e-6, None))

    expected_excess_returns = np.array(
        [
            2.0 * (float(final_probabilities[code]) - 0.5) * float(annual_vols[idx]) * skill_ic
            for idx, code in enumerate(company_codes)
        ],
        dtype=float,
    )

    num_assets = len(company_codes)
    if not np.any(expected_excess_returns > 0.0):
        zero_weights = {code: 0.0 for code in company_codes}
        return PortfolioAllocation(
            stock_weights=zero_weights,
            sector_weights={},
            cash_weight=1.0,
            expected_annual_return=0.0,
            expected_annual_volatility=0.0,
            expected_sharpe_ratio=0.0,
            worst_historical_drawdown=0.0,
            worst_4w_return=0.0,
            stress_scale_factor=1.0,
        )

    risk_aversion = 0.5 / max(kelly_fraction, 1e-4)

    def objective(weights: np.ndarray) -> float:
        portfolio_variance = float(weights @ annual_cov @ weights)
        portfolio_return = float(expected_excess_returns @ weights)
        return risk_aversion * portfolio_variance - portfolio_return

    def objective_gradient(weights: np.ndarray) -> np.ndarray:
        return (2.0 * risk_aversion) * (annual_cov @ weights) - expected_excess_returns

    constraints: list[dict[str, object]] = [
        {
            "type": "ineq",
            "fun": lambda weights: 1.0 - float(np.sum(weights)),
        }
    ]

    sector_to_indices: dict[str, list[int]] = {}
    for asset_index, code in enumerate(company_codes):
        sector_name = sectors.get(code, "Unknown")
        sector_to_indices.setdefault(sector_name, []).append(asset_index)

    for indices in sector_to_indices.values():
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda weights, idx_list=indices: max_sector_weight
                - float(np.sum(weights[idx_list])),
            }
        )

    bounds = [(0.0, max_single_stock_weight) for idx in range(num_assets)]
    positive_mask = expected_excess_returns > 0.0
    positive_count = max(1, int(np.sum(positive_mask)))
    initial_weight = min(max_single_stock_weight * 0.5, 0.5 / positive_count)
    initial_guess = np.where(positive_mask, initial_weight, 0.0)

    optimization_result = minimize(
        objective,
        initial_guess,
        jac=objective_gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 500},
    )

    raw_weights = (
        np.clip(optimization_result.x, 0.0, max_single_stock_weight)
        if optimization_result.success
        else initial_guess
    )
    # Zero out tiny numerical noise and enforce total weight <= 1.0
    raw_weights = np.where(raw_weights < 1e-4, 0.0, raw_weights)
    if float(np.sum(raw_weights)) > 1.0:
        raw_weights = raw_weights / float(np.sum(raw_weights))

    # Historical worst-window drawdown stress test & proportional de-risking
    stress_scale_factor = 1.0
    raw_drawdown, unused_worst_4w = compute_historical_drawdown(raw_weights, aligned_returns)
    del unused_worst_4w

    scaled_weights = raw_weights.copy()
    if raw_drawdown > max_stress_drawdown > 0.0:
        low_scale = 0.0
        high_scale = min(1.0, max_stress_drawdown / raw_drawdown)
        for iteration_index in range(25):
            del iteration_index
            mid_scale = 0.5 * (low_scale + high_scale)
            trial_dd, unused_trial_4w = compute_historical_drawdown(
                raw_weights * mid_scale, aligned_returns
            )
            del unused_trial_4w
            if trial_dd <= max_stress_drawdown:
                low_scale = mid_scale
            else:
                high_scale = mid_scale
        stress_scale_factor = low_scale
        scaled_weights = raw_weights * stress_scale_factor

    final_drawdown, final_worst_4w = compute_historical_drawdown(scaled_weights, aligned_returns)
    expected_return = float(expected_excess_returns @ scaled_weights)
    expected_variance = float(scaled_weights @ annual_cov @ scaled_weights)
    expected_vol = math.sqrt(max(0.0, expected_variance))
    expected_sharpe = expected_return / expected_vol if expected_vol > 1e-9 else 0.0

    stock_weights = {
        code: round(float(scaled_weights[idx]), 6)
        for idx, code in enumerate(company_codes)
    }
    sector_weights: dict[str, float] = {}
    for sector_name, indices in sector_to_indices.items():
        sector_sum = float(np.sum(scaled_weights[indices]))
        sector_weights[sector_name] = round(sector_sum, 6)

    invested_total = sum(stock_weights.values())
    cash_weight = round(max(0.0, 1.0 - invested_total), 6)

    return PortfolioAllocation(
        stock_weights=stock_weights,
        sector_weights=sector_weights,
        cash_weight=cash_weight,
        expected_annual_return=round(expected_return, 6),
        expected_annual_volatility=round(expected_vol, 6),
        expected_sharpe_ratio=round(expected_sharpe, 4),
        worst_historical_drawdown=round(final_drawdown, 6),
        worst_4w_return=round(final_worst_4w, 6),
        stress_scale_factor=round(stress_scale_factor, 6),
    )
