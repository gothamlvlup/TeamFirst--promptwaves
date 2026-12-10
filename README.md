# Autonomous AI Research Desk

Autonomous multi-agent equity research desk for educational and paper-trading analysis on an anonymised NSE market dataset up to a cutoff date $T$.

> **Educational & Paper-Trading Only:** Outputs are strictly for education, research, and simulated paper-trading evaluation. Nothing produced by this system is financial advice or a promise of returns.

## Architecture (4 Modules)

1. **`backend/security/` — Ingestion & Quarantine Firewall**
   - Deterministic `TIER_1` / `TIER_2` / `TIER_3` source tagging (`trust_tiers.py`)
   - Zero-tool Unicode/homoglyph + regex + optional semantic prompt-injection sanitizer with persistent JSONL quarantine logging (`sanitizer.py`)
   - Coordinated `TIER_3` burst detection (`COORDINATED_HYPE`) and `TIER_1`/`TIER_2` corroboration gating (`UNVERIFIED_RUMOUR`, `rumour_detector.py`)
2. **`backend/quant/` — Hybrid Calibration & Portfolio Engine**
   - Leakage-safe causal trailing features and 4-week excess-return labels strictly $\le T$ (`features.py`)
   - Embargoed date-grouped time-split CV comparing Logistic Regression and HistGradientBoosting with Platt/Isotonic calibration (`calibrator.py`)
   - Bounded log-odds probability updates from discrete Conviction Score $s \in \{-2, -1, 0, +1, +2\}$ (`updater.py`)
   - Fractional Kelly ($0.25\times$) deterministic optimization enforcing 10% single-stock cap, 25% sector cap, and historical drawdown stress scaling (`portfolio.py`)
3. **`backend/agents/` — 4-Agent Debate Desk & Citation Verifier**
   - Forensic/Skeptic, Fundamental Bull (`TIER_1`/`TIER_2` only), Macro & Risk, and Judge agents (`debate.py`, `schemas.py`)
   - Strict deterministic + entailment citation verifier (`verifier.py`) dropping unverified claims before the Judge or UI
4. **`frontend/` & `backend/explainability/` — React + TypeScript Retail Investor UX**
   - Paper Portfolio Dashboard, Interactive Debate & Provenance Tree with inline `verbatim_quote` highlighting, "BS Detector" Quarantine Log, Live Market Shock Diff View (`POST /api/shock`), and plain-language + Indian-language (`en`, `hi`, `ml`, `ta`, `mr`, `te`) TTS briefings.

## Quickstart

### 1. Run Verification Tests
```powershell
python -m unittest discover -s tests -v
```

### 2. Build Frontend & Launch API Server
```powershell
cd frontend
npm install
npm run build
cd ..
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Supports two data modes directly from the UI or `POST /api/run`:
- **Anonymised Mode (`data_mode=anonymised`):** Loads frozen dataset (`prices.csv`/`.parquet`, `documents.jsonl`, `metadata.json`) under `data/` strictly up to cutoff $T$, or generates a synthetic demo slice under `data/demo/`.
- **Live Indian Market Mode (`data_mode=live_nse`):** Fetches live NSE `.NS` daily prices & NIFTY 50 (`^NSEI`) via Yahoo Finance (or `yfinance` if installed), optional intraday LTP via Upstox (`UPSTOX_ACCESS_TOKEN` + `UPSTOX_INSTRUMENT_MAP`), NSE corporate disclosures (`TIER_1`), RBI press release RSS (`TIER_1`), and Google News India RSS (`TIER_3` routed through the Security Firewall). Optionally set `GEMINI_API_KEY` or `OPENAI_API_KEY`.
