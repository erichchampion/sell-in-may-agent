"""
Data Fetcher for Sell-in-May Agent

Fetches historical OHLCV data from Yahoo Finance (with Stooq fallback)
and macro-economic data from FRED via the bundled macro_data_fetcher module.

Ported from training/train_lstm_model.py; FRED logic delegated to
forecaster/macro_data_fetcher.py (copied from training/macro_data_fetcher.py).
"""

import json
import csv
import io
import urllib.request
import urllib.parse
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# Import the bundled FRED fetcher
try:
    from .macro_data_fetcher import FREDDataFetcher

    _FRED_AVAILABLE = True
except ImportError:
    _FRED_AVAILABLE = False

# Cache configuration
CACHE_MAX_AGE_HOURS = 24
YAHOO_FINANCE_RATE_LIMIT_DELAY = 2.0
HISTORICAL_DATA_YEARS = 10

# Stooq symbol mapping (Yahoo Finance → Stooq)
STOOQ_SYMBOL_MAP = {
    "^GSPC": "^SPX",
    "^IXIC": "^NDX",
    "^DJI": "^DJI",
    "^VIX": "^VIX",
    "^RUT": "^RUT",
}


class DataFetcher:
    """
    Fetches and caches historical market data and macro-economic indicators.
    """

    def __init__(
        self,
        cache_dir: Path,
        fred_api_key: Optional[str] = None,
        data_provider: str = "auto",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fred_api_key = fred_api_key
        self.data_provider = data_provider  # "yahoo", "stooq", or "auto"

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def fetch_price_data(
        self, symbol: str, years: int = HISTORICAL_DATA_YEARS
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a symbol with caching.

        Returns a DataFrame with columns:
            date, open, high, low, close, volume, adjusted_close
        """
        cached = self._load_cache(symbol, years)
        if cached is not None:
            return cached

        end_date = datetime.now()
        start_date = end_date - timedelta(days=years * 365)

        df = self._fetch_with_fallback(symbol, start_date, end_date)
        self._save_cache(symbol, df)
        return df

    def fetch_vix_data(self, years: int = HISTORICAL_DATA_YEARS) -> pd.DataFrame:
        """Fetch VIX index data."""
        return self.fetch_price_data("^VIX", years=years)

    def fetch_macro_data(
        self,
        years: int = HISTORICAL_DATA_YEARS,
        trading_day_index: Optional[pd.DatetimeIndex] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch FRED macro-economic data via the bundled FREDDataFetcher.
        Returns None if no API key configured or FRED module unavailable.

        The result is aligned to daily trading days via forward-fill.
        """
        if not self.fred_api_key or not _FRED_AVAILABLE:
            return None

        end_date = datetime.now()
        start_date = end_date - timedelta(days=int(years * 365.25))
        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")

        try:
            fred = FREDDataFetcher(api_key=self.fred_api_key)
            macro_df = fred.fetch_all_series(start_str, end_str, cache=True)

            if macro_df.empty:
                return None

            # Align to trading days if provided
            if trading_day_index is not None:
                macro_df = fred.align_to_daily(macro_df, trading_day_index)

            # Calculate derived features and macro regime
            macro_df = fred.calculate_derived_features(macro_df)
            macro_df["macro_regime"] = macro_df.apply(
                fred.classify_macro_regime, axis=1
            )

            return macro_df

        except Exception as e:
            print(f"  Warning: Failed to fetch macro data: {e}")
            return None

    # -------------------------------------------------------------------------
    # Price Data Internals
    # -------------------------------------------------------------------------

    def _fetch_with_fallback(
        self, symbol: str, start_date: datetime, end_date: datetime
    ) -> pd.DataFrame:
        """Try providers in preference order; raise if all fail."""
        if self.data_provider == "stooq":
            providers = [("stooq", self._fetch_stooq), ("yahoo", self._fetch_yahoo)]
        elif self.data_provider == "yahoo":
            providers = [("yahoo", self._fetch_yahoo), ("stooq", self._fetch_stooq)]
        else:  # auto
            providers = [("yahoo", self._fetch_yahoo), ("stooq", self._fetch_stooq)]

        last_error = None
        for name, fetch_fn in providers:
            try:
                df = fetch_fn(symbol, start_date, end_date)
                if not df.empty:
                    return df
            except Exception as e:
                last_error = e
                if name == "yahoo" and len(providers) > 1:
                    print(f"  Yahoo Finance failed for {symbol}, trying Stooq...")

        raise ValueError(f"All providers failed for {symbol}. Last error: {last_error}")

    def _fetch_yahoo(
        self, symbol: str, start_date: datetime, end_date: datetime
    ) -> pd.DataFrame:
        """Fetch from Yahoo Finance via yfinance."""
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start_date, end=end_date)
        if df.empty:
            raise ValueError(f"No data from Yahoo Finance for {symbol}")

        df.reset_index(inplace=True)
        df.rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            },
            inplace=True,
        )

        if "Adj Close" in df.columns:
            df["adjusted_close"] = df["Adj Close"]
        else:
            df["adjusted_close"] = df["close"]

        # Ensure date column is timezone-naive
        if hasattr(df["date"].dtype, "tz") and df["date"].dtype.tz is not None:
            df["date"] = df["date"].dt.tz_localize(None)

        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df[["date", "open", "high", "low", "close", "volume", "adjusted_close"]]

    def _fetch_stooq(
        self, symbol: str, start_date: datetime, end_date: datetime
    ) -> pd.DataFrame:
        """Fetch from Stooq CSV endpoint."""
        stooq_sym = STOOQ_SYMBOL_MAP.get(symbol, symbol)
        if stooq_sym.startswith("^") and stooq_sym not in STOOQ_SYMBOL_MAP.values():
            stooq_sym = stooq_sym[1:]

        url = f"https://stooq.com/q/d/l/?s={urllib.parse.quote(stooq_sym)}&i=d"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                csv_data = resp.read().decode("utf-8")
        except Exception as e:
            raise ValueError(f"Stooq request failed for {symbol}: {e}")

        rows = []
        for row in csv.DictReader(io.StringIO(csv_data)):
            try:
                date = datetime.strptime(row["Date"], "%Y-%m-%d")
                if date < start_date or date > end_date:
                    continue
                rows.append(
                    {
                        "date": date,
                        "open": float(row.get("Open", 0)),
                        "high": float(row.get("High", 0)),
                        "low": float(row.get("Low", 0)),
                        "close": float(row.get("Close", 0)),
                        "volume": int(float(row.get("Volume", 0))),
                        "adjusted_close": float(row.get("Close", 0)),
                    }
                )
            except (ValueError, KeyError):
                continue

        if not rows:
            raise ValueError(f"No data from Stooq for {symbol} (tried {stooq_sym})")

        df = pd.DataFrame(rows)
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    # -------------------------------------------------------------------------
    # Cache helpers
    # -------------------------------------------------------------------------

    def _cache_path(self, symbol: str) -> Path:
        safe = symbol.replace("^", "").replace("/", "_").replace("\\", "_")
        return self.cache_dir / f"{safe}.csv"

    def _cache_meta_path(self, symbol: str) -> Path:
        safe = symbol.replace("^", "").replace("/", "_").replace("\\", "_")
        return self.cache_dir / f"{safe}_meta.json"

    def _load_cache(self, symbol: str, years: int) -> Optional[pd.DataFrame]:
        data_path = self._cache_path(symbol)
        meta_path = self._cache_meta_path(symbol)
        if not data_path.exists() or not meta_path.exists():
            return None
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            age_hours = (
                datetime.now() - datetime.fromisoformat(meta["cached_at"])
            ).total_seconds() / 3600
            if age_hours > CACHE_MAX_AGE_HOURS:
                return None
            if meta.get("years_of_data", 0) < years * 0.8:
                return None
            df = pd.read_csv(data_path, parse_dates=["date"])
            return df
        except Exception:
            return None

    def _save_cache(self, symbol: str, df: pd.DataFrame) -> None:
        try:
            df.to_csv(self._cache_path(symbol), index=False)
            years_of_data = 0.0
            if len(df) > 0:
                years_of_data = (df["date"].max() - df["date"].min()).days / 365.25
            meta = {
                "symbol": symbol,
                "cached_at": datetime.now().isoformat(),
                "rows": len(df),
                "years_of_data": years_of_data,
            }
            with open(self._cache_meta_path(symbol), "w") as f:
                json.dump(meta, f, indent=2)
        except Exception:
            pass

    # FRED / Macro logic is in forecaster/macro_data_fetcher.py (FREDDataFetcher).
