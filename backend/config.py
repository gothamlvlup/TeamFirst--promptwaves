"""Central configuration and mandatory educational guardrails."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

EDUCATIONAL_DISCLAIMER = (
    "EDUCATIONAL & PAPER-TRADING ONLY: This output is generated strictly for "
    "research, learning, and simulated paper-trading evaluation on an anonymised "
    "dataset. It does not constitute financial advice, investment recommendations, "
    "or any guarantee or promise of returns. Market investments carry risk of loss."
)

NO_DEANONYMISATION_RULE = (
    "HARD CONSTRAINT: Never attempt to identify, infer, or state real-world company "
    "names, ticker symbols, calendar dates, or unscaled prices from anonymised "
    "identifiers such as Company codes or shifted dates."
)


@dataclass(frozen=True)
class DeskConfig:
    """Runtime configuration for security, quant, agents, and API modules."""

    project_root: Path
    data_dir: Path
    artifacts_dir: Path
    quarantine_log_path: Path
    cutoff_date: str | None = None
    data_mode: str = "anonymised"
    alpha_weight: float = 0.25
    probability_floor: float = 0.02
    probability_ceiling: float = 0.98
    kelly_fraction: float = 0.25
    max_single_stock_weight: float = 0.10
    max_sector_weight: float = 0.25
    max_stress_drawdown: float = 0.15
    cheap_model: str = "gemini-2.5-flash"
    debate_model: str = "gemini-2.5-pro"
    llm_provider: str = "auto"


def load_config(project_root: Path | None = None) -> DeskConfig:
    """Build DeskConfig from environment variables with safe project defaults."""
    resolved_root = (
        project_root
        if project_root is not None
        else Path(__file__).resolve().parent.parent
    )
    data_dir = Path(os.getenv("PROMPTWAVES_DATA_DIR", resolved_root / "data"))
    artifacts_dir = Path(
        os.getenv("PROMPTWAVES_ARTIFACTS_DIR", resolved_root / "artifacts")
    )
    quarantine_log_path = Path(
        os.getenv(
            "PROMPTWAVES_QUARANTINE_LOG",
            artifacts_dir / "quarantine_log.jsonl",
        )
    )
    return DeskConfig(
        project_root=resolved_root,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        quarantine_log_path=quarantine_log_path,
        cutoff_date=os.getenv("PROMPTWAVES_CUTOFF_DATE") or None,
        data_mode=os.getenv("PROMPTWAVES_DATA_MODE", "anonymised"),
        alpha_weight=float(os.getenv("PROMPTWAVES_ALPHA_WEIGHT", "0.25")),
        kelly_fraction=float(os.getenv("PROMPTWAVES_KELLY_FRACTION", "0.25")),
        max_single_stock_weight=float(os.getenv("PROMPTWAVES_MAX_STOCK_WEIGHT", "0.10")),
        max_sector_weight=float(os.getenv("PROMPTWAVES_MAX_SECTOR_WEIGHT", "0.25")),
        max_stress_drawdown=float(os.getenv("PROMPTWAVES_MAX_STRESS_DRAWDOWN", "0.15")),
        cheap_model=os.getenv("PROMPTWAVES_CHEAP_MODEL", "gemini-2.5-flash"),
        debate_model=os.getenv("PROMPTWAVES_DEBATE_MODEL", "gemini-2.5-pro"),
        llm_provider=os.getenv("PROMPTWAVES_LLM_PROVIDER", "auto"),
    )
