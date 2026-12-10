"""Live Indian market data adapter (NSE .NS prices via Yahoo/yfinance/Upstox + NSE/RBI/News feeds)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import importlib.util
import json
import os
from pathlib import Path
import re
from urllib.parse import quote_plus
import xml.etree.ElementTree as xml_et

import pandas as pd
import requests

from backend.data_loader import LoadedDataset
from backend.security.sanitizer import SourceDocument
from backend.security.trust_tiers import TrustTier

IST_OFFSET = timezone(timedelta(hours=5, minutes=30))
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")

DEFAULT_NSE_UNIVERSE: dict[str, tuple[str, str]] = {
    "RELIANCE.NS": ("Reliance Industries", "Energy"),
    "TCS.NS": ("Tata Consultancy Services", "Technology"),
    "HDFCBANK.NS": ("HDFC Bank", "Financials"),
    "ICICIBANK.NS": ("ICICI Bank", "Financials"),
    "INFY.NS": ("Infosys", "Technology"),
    "SBIN.NS": ("State Bank of India", "Financials"),
    "ITC.NS": ("ITC Limited", "Consumer"),
    "LT.NS": ("Larsen & Toubro", "Industrials"),
    "BHARTIARTL.NS": ("Bharti Airtel", "Telecom"),
    "SUNPHARMA.NS": ("Sun Pharmaceutical", "Healthcare"),
    "MARUTI.NS": ("Maruti Suzuki India", "Automobile"),
    "TITAN.NS": ("Titan Company", "Consumer"),
}

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/xml, application/xml, */*",
}


@dataclass(frozen=True)
class LiveFetchResult:
    """Loaded live Indian market dataset plus source-level fetch telemetry."""

    dataset: LoadedDataset
    source_status: dict[str, object]
    cache_dir: Path


def normalize_nse_ticker(raw_symbol: str) -> str:
    """Normalize NSE stock ticker to Yahoo Finance .NS format."""
    cleaned = raw_symbol.strip().upper()
    if not cleaned:
        raise ValueError("Ticker symbol must not be empty.")
    if cleaned.startswith("^") or "." in cleaned:
        return cleaned
    return f"{cleaned}.NS"


def parse_ticker_list(raw_tickers: str | list[str] | None) -> list[str]:
    """Parse comma-separated or list ticker inputs with safe default NIFTY basket."""
    if raw_tickers is None:
        return list(DEFAULT_NSE_UNIVERSE.keys())
    if isinstance(raw_tickers, str):
        candidates = [item.strip() for item in raw_tickers.split(",") if item.strip()]
    else:
        candidates = [str(item).strip() for item in raw_tickers if str(item).strip()]
    if not candidates:
        return list(DEFAULT_NSE_UNIVERSE.keys())

    normalized: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        ticker = normalize_nse_ticker(candidate)
        if ticker not in seen:
            seen.add(ticker)
            normalized.append(ticker)
    return normalized


def _strip_html(raw_html: str) -> str:
    """Remove HTML tags and collapse whitespace from RSS descriptions."""
    without_tags = HTML_TAG_PATTERN.sub(" ", raw_html)
    return re.sub(r"\s+", " ", without_tags).strip()


def _parse_rss_date(raw_date: str | None, fallback_date: str) -> str:
    """Convert RFC-822 RSS timestamps to YYYY-MM-DD in IST."""
    if not raw_date:
        return fallback_date
    try:
        parsed_dt = parsedate_to_datetime(raw_date.strip())
        if parsed_dt.tzinfo is None:
            parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
        return parsed_dt.astimezone(IST_OFFSET).strftime("%Y-%m-%d")
    except (ValueError, TypeError):
        return fallback_date


def fetch_yahoo_chart_history(
    symbol: str,
    session: requests.Session,
    range_window: str = "1y",
    timeout_seconds: int = 12,
) -> pd.DataFrame:
    """Fetch daily OHLCV bars for an NSE (.NS) or index (^NSEI) ticker."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(symbol)}"
    response = session.get(
        url,
        params={"range": range_window, "interval": "1d"},
        headers=DEFAULT_HEADERS,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    payload = response.json()

    chart_result = payload.get("chart", {}).get("result") or []
    if not chart_result:
        if importlib.util.find_spec("yfinance") is not None:
            import yfinance as yfinance_lib

            hist_frame = yfinance_lib.Ticker(symbol).history(period=range_window)
            if not hist_frame.empty:
                return pd.DataFrame(
                    {
                        "date": pd.to_datetime(hist_frame.index).strftime("%Y-%m-%d"),
                        "close": pd.to_numeric(hist_frame["Close"], errors="coerce"),
                        "volume": pd.to_numeric(hist_frame["Volume"], errors="coerce").fillna(0.0),
                    }
                ).dropna(subset=["date", "close"])
        raise ValueError(f"No chart data returned for {symbol}")

    first_result = chart_result[0]
    timestamps = first_result.get("timestamp") or []
    quote_block = (first_result.get("indicators", {}).get("quote") or [{}])[0]
    closes = quote_block.get("close") or []
    volumes = quote_block.get("volume") or []

    rows: list[dict[str, object]] = []
    for index_pos, epoch_seconds in enumerate(timestamps):
        close_val = closes[index_pos] if index_pos < len(closes) else None
        if close_val is None:
            continue
        vol_val = volumes[index_pos] if index_pos < len(volumes) else 0.0
        trade_date = datetime.fromtimestamp(int(epoch_seconds), tz=IST_OFFSET).strftime("%Y-%m-%d")
        rows.append(
            {
                "date": trade_date,
                "close": float(close_val),
                "volume": float(vol_val) if vol_val is not None else 0.0,
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"Yahoo chart returned empty price bars for {symbol}")
    return frame.drop_duplicates(subset=["date"], keep="last").sort_values("date")


def fetch_upstox_ltp_quotes(
    tickers: list[str],
    access_token: str,
    session: requests.Session,
    instrument_map: dict[str, str] | None = None,
    timeout_seconds: int = 8,
) -> dict[str, float]:
    """Optionally overlay live LTP quotes from Upstox Developer API when token & keys exist."""
    if not access_token or not instrument_map:
        return {}

    mapped_keys = [
        instrument_map[ticker] for ticker in tickers if ticker in instrument_map
    ]
    if not mapped_keys:
        return {}

    response = session.get(
        "https://api.upstox.com/v2/market-quote/ltp",
        params={"instrument_key": ",".join(mapped_keys)},
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
        },
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    data_map = response.json().get("data", {})

    reverse_lookup = {
        instrument_key: ticker for ticker, instrument_key in instrument_map.items()
    }
    quotes: dict[str, float] = {}
    for response_key, quote_info in data_map.items():
        last_price = quote_info.get("last_price")
        instrument_token = quote_info.get("instrument_token") or response_key
        matched_ticker = reverse_lookup.get(instrument_token)
        if matched_ticker and last_price is not None:
            quotes[matched_ticker] = float(last_price)
    return quotes


def fetch_rbi_macro_rss(
    session: requests.Session,
    fallback_date: str,
    max_items: int = 6,
    timeout_seconds: int = 10,
) -> list[SourceDocument]:
    """Fetch official RBI press releases RSS feed tagged strictly as TIER_1 macro."""
    response = session.get(
        "https://www.rbi.org.in/pressreleases_rss.xml",
        headers=DEFAULT_HEADERS,
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    root = xml_et.fromstring(response.text)

    documents: list[SourceDocument] = []
    for item_index, item_node in enumerate(root.findall(".//item")[:max_items]):
        title = _strip_html(item_node.findtext("title") or "RBI Press Release")
        desc = _strip_html(item_node.findtext("description") or title)
        pub_date = _parse_rss_date(item_node.findtext("pubDate"), fallback_date)
        documents.append(
            SourceDocument(
                doc_id=f"RBI_RSS_{pub_date.replace('-', '')}_{item_index + 1}",
                company_code="MACRO",
                date=pub_date,
                source_type="rbi_macro",
                trust_tier=TrustTier.TIER_1,
                title=title,
                text=desc or title,
                is_macro=True,
            )
        )
    return documents


def fetch_nse_corporate_announcements(
    ticker: str,
    session: requests.Session,
    fallback_date: str,
    max_items: int = 3,
    timeout_seconds: int = 8,
) -> list[SourceDocument]:
    """Fetch official NSE exchange disclosures for a symbol tagged TIER_1."""
    nse_symbol = ticker.replace(".NS", "").replace(".BO", "").strip().upper()
    if not session.cookies:
        session.get("https://www.nseindia.com", headers=DEFAULT_HEADERS, timeout=timeout_seconds)

    response = session.get(
        "https://www.nseindia.com/api/corporate-announcements",
        params={"index": "equities", "symbol": nse_symbol},
        headers={
            **DEFAULT_HEADERS,
            "Referer": f"https://www.nseindia.com/get-quotes/equity?symbol={nse_symbol}",
        },
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    records = response.json()
    if not isinstance(records, list):
        return []

    documents: list[SourceDocument] = []
    for item_index, item in enumerate(records[:max_items]):
        subject = _strip_html(str(item.get("desc") or item.get("subject") or "Corporate Filing"))
        details = _strip_html(str(item.get("attchmntText") or subject))
        raw_dt = str(item.get("an_dt") or "")[:10]
        doc_date = raw_dt if re.match(r"\d{4}-\d{2}-\d{2}", raw_dt) else fallback_date
        documents.append(
            SourceDocument(
                doc_id=f"{nse_symbol}_NSE_FILING_{item_index + 1}",
                company_code=ticker,
                date=doc_date,
                source_type="exchange_filing",
                trust_tier=TrustTier.TIER_1,
                title=f"{nse_symbol} NSE Disclosure: {subject[:80]}",
                text=f"{subject}. {details}".strip(),
                is_macro=False,
            )
        )
    return documents


def fetch_google_news_rss(
    ticker: str,
    company_name: str,
    session: requests.Session,
    fallback_date: str,
    max_items: int = 4,
    timeout_seconds: int = 8,
) -> list[SourceDocument]:
    """Fetch live Indian equity RSS headlines tagged TIER_3 for security screening."""
    query = quote_plus(f"{company_name} NSE stock")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    response = session.get(url, headers=DEFAULT_HEADERS, timeout=timeout_seconds)
    response.raise_for_status()
    root = xml_et.fromstring(response.text)

    short_code = ticker.replace(".NS", "").replace(".BO", "")
    documents: list[SourceDocument] = []
    for item_index, item_node in enumerate(root.findall(".//item")[:max_items]):
        title = _strip_html(item_node.findtext("title") or "Market News")
        desc = _strip_html(item_node.findtext("description") or title)
        pub_date = _parse_rss_date(item_node.findtext("pubDate"), fallback_date)
        documents.append(
            SourceDocument(
                doc_id=f"{short_code}_RSS_{item_index + 1}",
                company_code=ticker,
                date=pub_date,
                source_type="rss_news",
                trust_tier=TrustTier.TIER_3,
                title=title,
                text=desc or title,
                is_macro=False,
            )
        )
    return documents


def _build_live_market_summary_doc(
    ticker: str,
    sector: str,
    stock_bars: pd.DataFrame,
    index_bars: pd.DataFrame,
) -> SourceDocument:
    """Create a factual TIER_1 market-tape summary document from verified OHLCV bars."""
    sorted_stock = stock_bars.sort_values("date").reset_index(drop=True)
    latest_row = sorted_stock.iloc[-1]
    latest_date = str(latest_row["date"])
    latest_close = float(latest_row["close"])

    return_20d = 0.0
    if len(sorted_stock) > 20:
        prior_close = float(sorted_stock.iloc[-21]["close"])
        if prior_close > 0.0:
            return_20d = (latest_close / prior_close) - 1.0

    index_sorted = index_bars.sort_values("date").reset_index(drop=True)
    index_ret_20d = 0.0
    if len(index_sorted) > 20:
        idx_latest = float(index_sorted.iloc[-1]["close"])
        idx_prior = float(index_sorted.iloc[-21]["close"])
        if idx_prior > 0.0:
            index_ret_20d = (idx_latest / idx_prior) - 1.0

    rel_strength = return_20d - index_ret_20d
    trend_phrase = "expanded" if rel_strength > 0.02 else ("pressured" if rel_strength < -0.02 else "balanced")
    summary_text = (
        f"{ticker} ({sector}) closed at INR {latest_close:.2f} on {latest_date}. "
        f"Trailing 20-day return was {return_20d:+.2%} versus NIFTY 50 return of {index_ret_20d:+.2%}, "
        f"showing {trend_phrase} relative price momentum of {rel_strength:+.2%}."
    )
    short_code = ticker.replace(".NS", "").replace(".BO", "")
    return SourceDocument(
        doc_id=f"{short_code}_LIVE_TAPE_T1",
        company_code=ticker,
        date=latest_date,
        source_type="market_data",
        trust_tier=TrustTier.TIER_1,
        title=f"{ticker} Live Exchange Market Tape Summary",
        text=summary_text,
        is_macro=False,
    )


def fetch_live_nse_dataset(
    cache_dir: Path,
    tickers: list[str] | None = None,
    session: requests.Session | None = None,
    range_window: str = "1y",
) -> LiveFetchResult:
    """Ingest live NSE .NS prices, NIFTY 50 index, RBI macro, NSE filings, and RSS news."""
    active_session = session if session is not None else requests.Session()
    target_tickers = parse_ticker_list(tickers)
    today_ist = datetime.now(IST_OFFSET).strftime("%Y-%m-%d")

    index_bars = fetch_yahoo_chart_history(
        "^NSEI",
        session=active_session,
        range_window=range_window,
    )
    index_series = pd.Series(
        index_bars["close"].to_numpy(dtype=float),
        index=index_bars["date"],
        name="index_close",
    )

    upstox_token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    raw_upstox_map = os.getenv("UPSTOX_INSTRUMENT_MAP", "").strip()
    upstox_map: dict[str, str] = json.loads(raw_upstox_map) if raw_upstox_map else {}
    upstox_quotes: dict[str, float] = {}
    upstox_status = "disabled"
    if upstox_token and upstox_map:
        try:
            upstox_quotes = fetch_upstox_ltp_quotes(
                target_tickers,
                access_token=upstox_token,
                session=active_session,
                instrument_map=upstox_map,
            )
            upstox_status = f"ok ({len(upstox_quotes)} live LTP quotes)"
        except Exception as exc:
            upstox_status = f"error ({exc})"

    price_frames: list[pd.DataFrame] = []
    documents: list[SourceDocument] = []
    failed_tickers: list[str] = []
    nse_filing_count = 0
    news_rss_count = 0

    for ticker in target_tickers:
        company_name, sector_name = DEFAULT_NSE_UNIVERSE.get(
            ticker,
            (ticker.replace(".NS", ""), "NSE Equity"),
        )
        try:
            bars = fetch_yahoo_chart_history(
                ticker,
                session=active_session,
                range_window=range_window,
            )
        except Exception:
            failed_tickers.append(ticker)
            continue

        if ticker in upstox_quotes and not bars.empty:
            bars.iloc[-1, bars.columns.get_loc("close")] = upstox_quotes[ticker]

        bars["company_code"] = ticker
        bars["sector"] = sector_name
        price_frames.append(bars)
        documents.append(
            _build_live_market_summary_doc(ticker, sector_name, bars, index_bars)
        )

        try:
            nse_docs = fetch_nse_corporate_announcements(
                ticker,
                session=active_session,
                fallback_date=today_ist,
            )
            nse_filing_count += len(nse_docs)
            documents.extend(nse_docs)
        except Exception:
            pass

        try:
            rss_docs = fetch_google_news_rss(
                ticker,
                company_name=company_name,
                session=active_session,
                fallback_date=today_ist,
            )
            news_rss_count += len(rss_docs)
            documents.extend(rss_docs)
        except Exception:
            pass

    if not price_frames:
        raise RuntimeError(
            "Unable to fetch live NSE prices from Yahoo Finance. Verify internet access or tickers."
        )

    rbi_status = "ok"
    try:
        rbi_docs = fetch_rbi_macro_rss(active_session, fallback_date=today_ist)
        documents.extend(rbi_docs)
    except Exception as exc:
        rbi_status = f"unavailable ({exc})"
        documents.append(
            SourceDocument(
                doc_id="MACRO_LIVE_INDEX_T1",
                company_code="MACRO",
                date=str(index_bars.iloc[-1]["date"]),
                source_type="rbi_macro",
                trust_tier=TrustTier.TIER_1,
                title="NIFTY 50 Live Macro Benchmark Snapshot",
                text=(
                    f"NIFTY 50 index closed at {float(index_bars.iloc[-1]['close']):.2f} "
                    f"with balanced market liquidity conditions."
                ),
                is_macro=True,
            )
        )

    combined_prices = pd.concat(price_frames, ignore_index=True)
    combined_prices = combined_prices.sort_values(["company_code", "date"]).reset_index(drop=True)
    resolved_cutoff = str(combined_prices["date"].max())

    cache_dir.mkdir(parents=True, exist_ok=True)
    combined_prices.to_csv(cache_dir / "prices.csv", index=False)
    with (cache_dir / "documents.jsonl").open("w", encoding="utf-8") as doc_handle:
        for document in documents:
            doc_handle.write(
                json.dumps(
                    {
                        "doc_id": document.doc_id,
                        "company_code": document.company_code,
                        "date": document.date,
                        "source_type": document.source_type,
                        "title": document.title,
                        "text": document.text,
                        "is_macro": document.is_macro,
                    }
                )
                + "\n"
            )

    source_status: dict[str, object] = {
        "price_source": "Yahoo Finance .NS / ^NSEI",
        "upstox_ltp": upstox_status,
        "nse_corporate_filings": nse_filing_count,
        "rbi_macro_rss": rbi_status,
        "google_news_rss_docs": news_rss_count,
        "failed_tickers": failed_tickers,
    }
    (cache_dir / "metadata.json").write_text(
        json.dumps(
            {
                "cutoff_date": resolved_cutoff,
                "data_mode": "live_nse",
                "source_status": source_status,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    loaded_dataset = LoadedDataset(
        cutoff_date=resolved_cutoff,
        prices=combined_prices,
        index_prices=index_series,
        documents=documents,
        filtered_post_cutoff_rows=0,
        filtered_post_cutoff_docs=0,
    )
    return LiveFetchResult(
        dataset=loaded_dataset,
        source_status=source_status,
        cache_dir=cache_dir,
    )
