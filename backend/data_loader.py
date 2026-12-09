"""Unified anonymised dataset loader enforcing strict cutoff date <= T boundaries."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pandas as pd

from backend.security.sanitizer import SourceDocument
from backend.security.trust_tiers import classify_trust_tier

PRICE_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "timestamp", "trade_date", "dt"),
    "company_code": ("company_code", "company", "ticker", "symbol", "asset_id", "code"),
    "sector": ("sector", "industry", "sector_code"),
    "close": ("close", "adj_close", "adjusted_close", "price"),
    "volume": ("volume", "vol", "traded_volume"),
    "index_close": ("index_close", "benchmark_close", "market_index", "nifty_close"),
}

INDEX_CODES: frozenset[str] = frozenset({"INDEX", "BENCHMARK", "MARKET_INDEX", "NIFTY_INDEX"})


@dataclass(frozen=True)
class LoadedDataset:
    """Validated market and text dataset strictly filtered to <= cutoff_date."""

    cutoff_date: str
    prices: pd.DataFrame
    index_prices: pd.Series
    documents: list[SourceDocument]
    filtered_post_cutoff_rows: int
    filtered_post_cutoff_docs: int


def _resolve_column(columns: list[str], target_name: str) -> str | None:
    """Find the first matching column name using case-insensitive aliases."""
    lowered_lookup = {col.strip().lower(): col for col in columns}
    for alias in PRICE_COLUMN_ALIASES.get(target_name, (target_name,)):
        if alias in lowered_lookup:
            return lowered_lookup[alias]
    return None


def _read_tabular_file(file_path: Path) -> pd.DataFrame:
    """Read CSV, Parquet, or JSON tabular data."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix == ".parquet":
        return pd.read_parquet(file_path)
    if suffix == ".json":
        return pd.read_json(file_path)
    raise ValueError(f"Unsupported tabular file format: {file_path}")


def _read_document_records(file_path: Path) -> list[dict[str, object]]:
    """Read JSONL, JSON array, or CSV document records."""
    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        records: list[dict[str, object]] = []
        for raw_line in file_path.read_text(encoding="utf-8").splitlines():
            stripped_line = raw_line.strip()
            if stripped_line:
                records.append(json.loads(stripped_line))
        return records
    if suffix == ".json":
        parsed = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict) and "documents" in parsed:
            return list(parsed["documents"])
        if isinstance(parsed, list):
            return list(parsed)
        raise ValueError(f"Unexpected JSON document structure in {file_path}")
    if suffix == ".csv":
        frame = pd.read_csv(file_path)
        return frame.to_dict(orient="records")
    raise ValueError(f"Unsupported document format: {file_path}")


def _find_first_existing(data_dir: Path, stem_names: tuple[str, ...], extensions: tuple[str, ...]) -> Path | None:
    """Return the first matching file path inside data_dir."""
    for stem_name in stem_names:
        for extension in extensions:
            candidate = data_dir / f"{stem_name}{extension}"
            if candidate.exists():
                return candidate
    return None


def load_dataset(data_dir: Path, cutoff_date: str | None = None) -> LoadedDataset:
    """Load prices, index benchmark, and documents while enforcing cutoff_date <= T."""
    metadata_path = data_dir / "metadata.json"
    resolved_cutoff = cutoff_date
    if resolved_cutoff is None and metadata_path.exists():
        metadata_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        resolved_cutoff = metadata_payload.get("cutoff_date")

    prices_path = _find_first_existing(
        data_dir,
        ("prices", "market_data", "ohlcv"),
        (".parquet", ".csv", ".json"),
    )
    if prices_path is None:
        raise FileNotFoundError(f"No prices file found in {data_dir}")

    raw_prices = _read_tabular_file(prices_path)
    col_names = list(raw_prices.columns)
    date_col = _resolve_column(col_names, "date")
    company_col = _resolve_column(col_names, "company_code")
    close_col = _resolve_column(col_names, "close")
    if date_col is None or company_col is None or close_col is None:
        raise ValueError("Prices file must contain date, company_code, and close columns.")

    sector_col = _resolve_column(col_names, "sector")
    volume_col = _resolve_column(col_names, "volume")
    index_col = _resolve_column(col_names, "index_close")

    normalized_prices = pd.DataFrame(
        {
            "date": pd.to_datetime(raw_prices[date_col]).dt.strftime("%Y-%m-%d"),
            "company_code": raw_prices[company_col].astype(str).str.strip(),
            "sector": (
                raw_prices[sector_col].astype(str).str.strip()
                if sector_col is not None
                else "Unknown"
            ),
            "close": pd.to_numeric(raw_prices[close_col], errors="coerce"),
            "volume": (
                pd.to_numeric(raw_prices[volume_col], errors="coerce").fillna(1.0)
                if volume_col is not None
                else 1.0
            ),
        }
    )
    if index_col is not None:
        normalized_prices["index_close"] = pd.to_numeric(raw_prices[index_col], errors="coerce")

    normalized_prices = normalized_prices.dropna(subset=["date", "company_code", "close"])

    if resolved_cutoff is None:
        resolved_cutoff = str(normalized_prices["date"].max())

    pre_cutoff_mask = normalized_prices["date"] <= resolved_cutoff
    filtered_post_cutoff_rows = int((~pre_cutoff_mask).sum())
    cutoff_prices = normalized_prices.loc[pre_cutoff_mask].copy()

    # Extract index series either from dedicated column or dedicated INDEX rows
    index_rows_mask = cutoff_prices["company_code"].str.upper().isin(INDEX_CODES)
    if "index_close" in cutoff_prices.columns and cutoff_prices["index_close"].notna().any():
        index_frame = (
            cutoff_prices[["date", "index_close"]]
            .dropna()
            .drop_duplicates(subset=["date"])
            .sort_values("date")
        )
        index_series = pd.Series(
            index_frame["index_close"].to_numpy(dtype=float),
            index=index_frame["date"],
            name="index_close",
        )
    elif index_rows_mask.any():
        index_frame = (
            cutoff_prices.loc[index_rows_mask, ["date", "close"]]
            .drop_duplicates(subset=["date"])
            .sort_values("date")
        )
        index_series = pd.Series(
            index_frame["close"].to_numpy(dtype=float),
            index=index_frame["date"],
            name="index_close",
        )
    else:
        equal_weight_index = (
            cutoff_prices.groupby("date")["close"].mean().sort_index()
        )
        index_series = equal_weight_index.rename("index_close")

    stock_prices = cutoff_prices.loc[~index_rows_mask].copy()
    if "index_close" in stock_prices.columns:
        stock_prices = stock_prices.drop(columns=["index_close"])
    stock_prices = stock_prices.sort_values(["company_code", "date"]).reset_index(drop=True)

    # Load all text document sources (documents, filings, transcripts, news, social, macro)
    raw_doc_records: list[dict[str, object]] = []
    candidate_doc_files = [
        ("documents", (".jsonl", ".json", ".csv"), False),
        ("filings", (".jsonl", ".json", ".csv"), False),
        ("transcripts", (".jsonl", ".json", ".csv"), False),
        ("news", (".jsonl", ".json", ".csv"), False),
        ("social", (".jsonl", ".json", ".csv"), False),
        ("macro", (".jsonl", ".json", ".csv"), True),
    ]
    for stem_name, extensions, default_macro in candidate_doc_files:
        found_path = _find_first_existing(data_dir, (stem_name,), extensions)
        if found_path is None:
            continue
        for record in _read_document_records(found_path):
            enriched_record = dict(record)
            enriched_record.setdefault("is_macro", default_macro)
            if "source_type" not in enriched_record:
                enriched_record["source_type"] = stem_name
            raw_doc_records.append(enriched_record)

    documents: list[SourceDocument] = []
    filtered_post_cutoff_docs = 0
    for record_index, record in enumerate(raw_doc_records):
        doc_date = str(record.get("date", ""))[:10]
        if doc_date and doc_date > resolved_cutoff:
            filtered_post_cutoff_docs += 1
            continue
        source_type = str(record.get("source_type", "rss_news"))
        trust_tier = classify_trust_tier(source_type)
        is_macro = bool(record.get("is_macro", False))
        company_code = str(record.get("company_code", "MACRO" if is_macro else "UNKNOWN"))
        documents.append(
            SourceDocument(
                doc_id=str(record.get("doc_id", f"DOC_{record_index}")),
                company_code=company_code,
                date=doc_date or resolved_cutoff,
                source_type=source_type,
                trust_tier=trust_tier,
                title=str(record.get("title", "")),
                text=str(record.get("text", record.get("content", ""))),
                is_macro=is_macro,
            )
        )

    return LoadedDataset(
        cutoff_date=resolved_cutoff,
        prices=stock_prices,
        index_prices=index_series,
        documents=documents,
        filtered_post_cutoff_rows=filtered_post_cutoff_rows,
        filtered_post_cutoff_docs=filtered_post_cutoff_docs,
    )
