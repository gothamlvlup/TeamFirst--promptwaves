"""Unit tests for leakage-safe features, calibration, log-odds updates, and portfolio optimizer."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from backend.data_loader import load_dataset
from backend.demo_dataset import build_synthetic_dataset
from backend.quant import (
    build_feature_panel,
    optimize_fractional_kelly_portfolio,
    train_and_predict_quant,
    update_probability_log_odds,
)


class QuantEngineTests(unittest.TestCase):
    """Verify cutoff leakage prevention, calibration, log-odds math, and portfolio limits."""

    def test_cutoff_boundary_and_calibrated_quant_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = build_synthetic_dataset(Path(temp_dir) / "demo", num_days=220)
            dataset = load_dataset(dataset_dir, cutoff_date="2025-03-31")

            self.assertGreater(dataset.filtered_post_cutoff_rows, 0)
            self.assertGreater(dataset.filtered_post_cutoff_docs, 0)
            self.assertTrue((dataset.prices["date"] <= "2025-03-31").all())
            self.assertTrue(all(doc.date <= "2025-03-31" for doc in dataset.documents))

            panel = build_feature_panel(
                dataset.prices,
                dataset.index_prices,
                cutoff_date=dataset.cutoff_date,
            )
            latest_rows = panel.loc[panel["date"] == dataset.cutoff_date]
            self.assertTrue(latest_rows["target_beats_index"].isna().all())

            quant_result = train_and_predict_quant(panel, cutoff_date=dataset.cutoff_date)
            self.assertEqual(len(quant_result.predictions), 12)
            self.assertGreater(quant_result.diagnostics.train_sample_count, 500)
            self.assertLessEqual(quant_result.diagnostics.oof_brier_calibrated, 0.35)

            for forecast in quant_result.predictions.values():
                self.assertGreaterEqual(forecast.quant_probability, 0.02)
                self.assertLessEqual(forecast.quant_probability, 0.98)

    def test_bounded_log_odds_updater_math_and_validation(self) -> None:
        update_neutral = update_probability_log_odds(
            company_code="Company A01",
            quant_probability=0.55,
            conviction_score=0,
            alpha_weight=0.25,
        )
        self.assertAlmostEqual(update_neutral.final_probability, 0.55, places=6)

        update_bull = update_probability_log_odds(
            company_code="Company A01",
            quant_probability=0.50,
            conviction_score=2,
            alpha_weight=0.25,
        )
        expected_bull = 1.0 / (1.0 + math.exp(-0.5))
        self.assertAlmostEqual(update_bull.final_probability, expected_bull, places=6)

        update_bear = update_probability_log_odds(
            company_code="Company A01",
            quant_probability=0.50,
            conviction_score=-2,
            alpha_weight=0.25,
        )
        self.assertAlmostEqual(update_bear.final_probability, 1.0 - expected_bull, places=6)

        with self.assertRaises(ValueError):
            update_probability_log_odds("Company A01", 0.5, 3)

    def test_portfolio_constraints_and_drawdown_stress_scaling(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = build_synthetic_dataset(Path(temp_dir) / "demo", num_days=220)
            dataset = load_dataset(dataset_dir, cutoff_date="2025-03-31")
            panel = build_feature_panel(
                dataset.prices,
                dataset.index_prices,
                cutoff_date=dataset.cutoff_date,
            )
            quant_result = train_and_predict_quant(panel, cutoff_date=dataset.cutoff_date)

            company_codes = sorted(quant_result.predictions.keys())
            sectors = {
                code: quant_result.predictions[code].sector for code in company_codes
            }
            high_probs = {
                code: (0.64 if index % 2 == 0 else 0.56)
                for index, code in enumerate(company_codes)
            }

            standard_portfolio = optimize_fractional_kelly_portfolio(
                company_codes=company_codes,
                sectors=sectors,
                final_probabilities=high_probs,
                daily_returns_matrix=quant_result.daily_returns_matrix,
                kelly_fraction=0.25,
                max_single_stock_weight=0.10,
                max_sector_weight=0.25,
                max_stress_drawdown=0.15,
            )

            for weight in standard_portfolio.stock_weights.values():
                self.assertGreaterEqual(weight, 0.0)
                self.assertLessEqual(weight, 0.100001)
            for sector_weight in standard_portfolio.sector_weights.values():
                self.assertLessEqual(sector_weight, 0.250001)
            total_allocated = sum(standard_portfolio.stock_weights.values()) + standard_portfolio.cash_weight
            self.assertAlmostEqual(total_allocated, 1.0, places=4)
            self.assertLessEqual(standard_portfolio.worst_historical_drawdown, 0.1501)

            # Force a tight 0.5% stress drawdown limit to confirm proportional de-risking
            tight_portfolio = optimize_fractional_kelly_portfolio(
                company_codes=company_codes,
                sectors=sectors,
                final_probabilities=high_probs,
                daily_returns_matrix=quant_result.daily_returns_matrix,
                kelly_fraction=0.25,
                max_single_stock_weight=0.10,
                max_sector_weight=0.25,
                max_stress_drawdown=0.005,
            )
            self.assertLessEqual(tight_portfolio.worst_historical_drawdown, 0.0051)
            self.assertLess(tight_portfolio.stress_scale_factor, 1.0)


if __name__ == "__main__":
    unittest.main()
