"""Leakage-safe quantitative feature engineering and 4-week target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_TRADING_DAYS = 20

FEATURE_COLUMNS: tuple[str, ...] = (
    "momentum_5d",
    "momentum_20d",
    "momentum_60d",
    "rsi_14d",
    "volatility_20d",
    "volatility_60d",
    "volume_spike_20d",
    "relative_strength_20d",
    "relative_strength_60d",
    "index_beta_60d",
)


def _compute_rsi(close_series: pd.Series, window: int = 14) -> pd.Series:
    """Compute causal Wilder-style RSI scaled cleanly into [0, 1]."""
    delta = close_series.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    relative_strength = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 1.0 - (1.0 / (1.0 + relative_strength))
    return rsi.where(avg_loss > 0.0, 1.0).where(delta.notna(), np.nan)


def build_feature_panel(
    prices: pd.DataFrame,
    index_prices: pd.Series,
    cutoff_date: str,
    horizon_days: int = HORIZON_TRADING_DAYS,
) -> pd.DataFrame:
    """Build strictly causal features and non-leaking 4-week forward outperformance labels.

    Both feature dates and training label settlement dates are restricted to <= cutoff_date.
    """
    filtered_prices = prices.loc[prices["date"] <= cutoff_date].copy()
    filtered_index = index_prices.loc[index_prices.index <= cutoff_date].sort_index()

    index_frame = pd.DataFrame(
        {
            "date": filtered_index.index,
            "index_close": filtered_index.to_numpy(dtype=float),
        }
    ).sort_values("date")
    index_frame["index_return_1d"] = index_frame["index_close"].pct_change()
    index_frame["index_mom_20d"] = index_frame["index_close"].pct_change(20)
    index_frame["index_mom_60d"] = index_frame["index_close"].pct_change(60)
    index_frame["index_var_60d"] = index_frame["index_return_1d"].rolling(60, min_periods=20).var()
    index_frame["index_fwd_return"] = (
        index_frame["index_close"].shift(-horizon_days) / index_frame["index_close"] - 1.0
    )
    index_frame["label_end_date"] = index_frame["date"].shift(-horizon_days)

    merged = filtered_prices.merge(index_frame, on="date", how="left")
    merged = merged.sort_values(["company_code", "date"]).reset_index(drop=True)

    company_frames: list[pd.DataFrame] = []
    for company_code, group_frame in merged.groupby("company_code", sort=False):
        stock_frame = group_frame.sort_values("date").copy()
        close_series = stock_frame["close"].astype(float)
        volume_series = stock_frame["volume"].astype(float)
        daily_return = close_series.pct_change()

        stock_frame["daily_return"] = daily_return
        stock_frame["momentum_5d"] = close_series.pct_change(5)
        stock_frame["momentum_20d"] = close_series.pct_change(20)
        stock_frame["momentum_60d"] = close_series.pct_change(60)
        stock_frame["rsi_14d"] = _compute_rsi(close_series, window=14)
        stock_frame["volatility_20d"] = daily_return.rolling(20, min_periods=10).std()
        stock_frame["volatility_60d"] = daily_return.rolling(60, min_periods=20).std()
        rolling_vol_mean = volume_series.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
        stock_frame["volume_spike_20d"] = (volume_series / rolling_vol_mean).clip(upper=10.0)
        stock_frame["relative_strength_20d"] = (
            stock_frame["momentum_20d"] - stock_frame["index_mom_20d"]
        )
        stock_frame["relative_strength_60d"] = (
            stock_frame["momentum_60d"] - stock_frame["index_mom_60d"]
        )

        rolling_cov = daily_return.rolling(60, min_periods=20).cov(stock_frame["index_return_1d"])
        stock_frame["index_beta_60d"] = (
            rolling_cov / stock_frame["index_var_60d"].replace(0.0, np.nan)
        ).clip(-3.0, 4.0)

        stock_frame["stock_fwd_return"] = (
            close_series.shift(-horizon_days) / close_series - 1.0
        )
        stock_frame["stock_label_end_date"] = stock_frame["date"].shift(-horizon_days)
        valid_label_mask = (
            stock_frame["stock_fwd_return"].notna()
            & stock_frame["index_fwd_return"].notna()
            & (stock_frame["stock_label_end_date"] <= cutoff_date)
        )
        stock_frame["target_beats_index"] = np.where(
            valid_label_mask,
            (stock_frame["stock_fwd_return"] > stock_frame["index_fwd_return"]).astype(float),
            np.nan,
        )
        stock_frame["company_code"] = company_code
        company_frames.append(stock_frame)

    if not company_frames:
        return pd.DataFrame()
    return pd.concat(company_frames, ignore_index=True)
