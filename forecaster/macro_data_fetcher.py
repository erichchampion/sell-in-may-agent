#!/usr/bin/env python3
"""
Macro-economic data fetcher for Sell-in-May Agent

Fetches and processes economic indicators from FRED (Federal Reserve Economic Data):
- Interest rates and yield curve
- Credit and risk indicators
- Inflation measures
- Economic growth indicators

The data is aligned to daily trading days and can be combined with price data
for enhanced LSTM model inference.

Usage:
    from forecaster.macro_data_fetcher import FREDDataFetcher

    fetcher = FREDDataFetcher(api_key="your_fred_api_key")
    df = fetcher.fetch_all_series("2020-01-01", "2024-12-31")
    daily_df = fetcher.align_to_daily(df, trading_days_index)

Copied from training/macro_data_fetcher.py with path references updated
to be self-contained within sell-in-may-agent/.
"""

import pandas as pd
import urllib.request
import urllib.parse
import json
from datetime import datetime, timedelta
from typing import Dict, Optional, List
from pathlib import Path


class FREDDataFetcher:
    """Fetch and process FRED economic data for LSTM training"""

    # FRED series IDs for economic indicators
    SERIES_IDS = {
        "fed_funds": "DFF",  # Federal Funds Rate
        "treasury_2y": "DGS2",  # 2-Year Treasury Yield
        "treasury_10y": "DGS10",  # 10-Year Treasury Yield
        "yield_curve": "T10Y2Y",  # 10Y-2Y Yield Spread
        "high_yield_spread": "BAMLH0A0HYM2",  # High Yield Spread (bps)
        "ted_spread": "TEDRATE",  # TED Spread
        "cpi": "CPIAUCSL",  # Consumer Price Index
        "breakeven_5y": "T5YIE",  # 5-Year Breakeven Inflation
        "unemployment": "UNRATE",  # Unemployment Rate
        "sentiment": "UMCSENT",  # Consumer Sentiment
    }

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize FRED data fetcher

        Args:
            api_key: FRED API key (if None, attempts to load from config.local.yml)
        """
        self.api_key = api_key or self._load_api_key()
        self.base_url = "https://api.stlouisfed.org/fred/series/observations"
        # Cache lives in sell-in-may-agent/cache/macro/ (two levels up from forecaster/)
        self.cache_dir = Path(__file__).parent.parent / "cache" / "macro"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_api_key(self) -> Optional[str]:
        """Load FRED API key from config.yml in the agent root directory."""
        try:
            import yaml

            # Look for config.yml in sell-in-may-agent/ (one level up from forecaster/)
            agent_root = Path(__file__).parent.parent
            for config_name in ("config.yml", "config.local.yml"):
                config_file = agent_root / config_name
                if config_file.exists():
                    with open(config_file) as f:
                        config = yaml.safe_load(f)
                        if config and config.get("fredAPIKey"):
                            return config.get("fredAPIKey")
        except Exception as e:
            print(f"Warning: Could not load FRED API key from config: {e}")
        return None

    def fetch_series(
        self, series_id: str, start_date: str, end_date: str, cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch a single FRED series

        Args:
            series_id: FRED series ID (e.g., "DFF", "DGS10")
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            cache: Whether to use cached data if available

        Returns:
            DataFrame with DatetimeIndex and 'value' column

        Raises:
            ValueError: If API key not configured or no data available
        """
        if not self.api_key:
            raise ValueError(
                "FRED API key not configured. "
                "Add 'fredAPIKey: your_key_here' to training/config.local.yml"
            )

        # Check cache
        cache_file = self.cache_dir / f"{series_id}_{start_date}_{end_date}.parquet"
        if cache and cache_file.exists():
            print(f"Loading {series_id} from cache...")
            return pd.read_parquet(cache_file)

        print(f"Fetching {series_id} from FRED API...")

        # Build API URL
        params = {
            "series_id": series_id,
            "api_key": self.api_key,
            "file_type": "json",
            "observation_start": start_date,
            "observation_end": end_date,
        }

        url = f"{self.base_url}?{urllib.parse.urlencode(params)}"

        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
        except Exception as e:
            raise ValueError(f"Failed to fetch FRED series {series_id}: {e}")

        if "observations" not in data:
            raise ValueError(f"No observations in FRED response for {series_id}")

        # Parse observations
        rows = []
        for obs in data["observations"]:
            if obs["value"] != ".":  # FRED uses '.' for missing values
                try:
                    rows.append(
                        {
                            "date": datetime.strptime(obs["date"], "%Y-%m-%d"),
                            "value": float(obs["value"]),
                        }
                    )
                except (ValueError, KeyError):
                    continue

        if not rows:
            raise ValueError(f"No valid data points for {series_id}")

        df = pd.DataFrame(rows)
        df.set_index("date", inplace=True)
        df.sort_index(inplace=True)

        # Cache result
        if cache:
            df.to_parquet(cache_file)

        return df

    def fetch_all_series(
        self, start_date: str, end_date: str, cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch all FRED series and combine into single DataFrame

        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            cache: Whether to use cached data

        Returns:
            DataFrame with DatetimeIndex and columns for each indicator
        """
        all_data = {}

        for name, series_id in self.SERIES_IDS.items():
            try:
                df = self.fetch_series(series_id, start_date, end_date, cache=cache)
                all_data[name] = df["value"]
            except Exception as e:
                print(f"Warning: Failed to fetch {name} ({series_id}): {e}")
                # Continue with other series even if one fails

        if not all_data:
            raise ValueError("Failed to fetch any FRED series")

        # Combine all series
        combined = pd.DataFrame(all_data)
        combined.index.name = "date"

        return combined

    def align_to_daily(
        self, df: pd.DataFrame, daily_index: pd.DatetimeIndex
    ) -> pd.DataFrame:
        """
        Align monthly/weekly FRED data to daily trading days

        Most FRED indicators are reported monthly or weekly. This method
        forward-fills the values to daily frequency to match price data.

        Args:
            df: DataFrame with FRED indicators (any frequency)
            daily_index: Target DatetimeIndex (trading days)

        Returns:
            DataFrame reindexed to daily_index with forward-filled values
        """
        # Reindex to daily and forward-fill
        aligned = df.reindex(daily_index).ffill()

        # Fill any leading NaNs with backward fill
        aligned = aligned.bfill()

        return aligned

    def calculate_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate derived features from FRED data

        Args:
            df: DataFrame with FRED indicators

        Returns:
            DataFrame with additional derived features
        """
        result = df.copy()

        # Year-over-year CPI change (inflation)
        if "cpi" in result.columns:
            # For daily data, 252 trading days ≈ 1 year
            result["inflation_yoy"] = result["cpi"].pct_change(252) * 100

        # Yield curve spread (if not already from FRED)
        if "treasury_10y" in result.columns and "treasury_2y" in result.columns:
            if (
                "yield_curve" not in result.columns
                or result["yield_curve"].isna().all()
            ):
                result["yield_curve_calc"] = (
                    result["treasury_10y"] - result["treasury_2y"]
                )

        return result

    def classify_macro_regime(self, row: pd.Series) -> str:
        """
        Classify macro regime for a single row

        Args:
            row: Series with economic indicators

        Returns:
            Regime classification: 'expansion', 'slowdown', 'recession',
                                  'recovery', or 'stagflation'
        """
        # Extract indicators with defaults for missing data
        yield_curve = row.get("yield_curve", 0.5)
        unemployment = row.get("unemployment", 4.0)
        sentiment = row.get("sentiment", 85.0)
        inflation = row.get("inflation_yoy", 2.0)

        # RECESSION: Inverted curve + (high unemployment OR low sentiment)
        if yield_curve < -0.1 and (unemployment > 5.0 or sentiment < 75.0):
            return "recession"

        # STAGFLATION: High inflation + high unemployment
        if inflation > 4.0 and unemployment > 5.0:
            return "stagflation"

        # EXPANSION: Normal curve + low unemployment + high sentiment
        if yield_curve > 0.5 and unemployment < 4.5 and sentiment > 90.0:
            return "expansion"

        # DEFAULT: SLOWDOWN (deteriorating but not recession)
        return "slowdown"

    def add_regime_classification(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add macro regime classification to DataFrame

        Args:
            df: DataFrame with economic indicators

        Returns:
            DataFrame with additional 'macro_regime' column
        """
        result = df.copy()
        result["macro_regime"] = result.apply(self.classify_macro_regime, axis=1)
        return result

    def calculate_recession_probability(self, row: pd.Series) -> float:
        """
        Calculate recession probability for a single row

        Weighted combination:
        - Yield curve: 40%
        - Unemployment: 30%
        - Sentiment: 20%
        - Credit spreads: 10%

        Args:
            row: Series with economic indicators

        Returns:
            Recession probability from 0.0 to 1.0
        """
        score = 0.0

        # Yield curve (40% weight)
        yield_curve = row.get("yield_curve")
        if yield_curve is not None:
            if yield_curve < -0.1:
                score += 0.40
            elif yield_curve < 0.2:
                score += 0.20

        # Unemployment (30% weight)
        unemployment = row.get("unemployment")
        if unemployment is not None:
            if unemployment > 5.0:
                score += 0.30
            elif unemployment > 4.5:
                score += 0.15

        # Consumer sentiment (20% weight)
        sentiment = row.get("sentiment")
        if sentiment is not None:
            if sentiment < 70.0:
                score += 0.20
            elif sentiment < 80.0:
                score += 0.10

        # Credit spreads (10% weight)
        hy_spread = row.get("high_yield_spread")
        if hy_spread is not None:
            if hy_spread > 700.0:
                score += 0.10
            elif hy_spread > 600.0:
                score += 0.05

        return min(score, 1.0)

    def add_recession_probability(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add recession probability to DataFrame

        Args:
            df: DataFrame with economic indicators

        Returns:
            DataFrame with additional 'recession_prob' column
        """
        result = df.copy()
        result["recession_prob"] = result.apply(
            self.calculate_recession_probability, axis=1
        )
        return result

    def clear_cache(self):
        """Clear all cached FRED data"""
        import shutil

        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(exist_ok=True)
            print("FRED cache cleared")


def main():
    """Example usage"""
    import sys

    if len(sys.argv) < 3:
        print("Usage: python macro_data_fetcher.py START_DATE END_DATE")
        print("Example: python macro_data_fetcher.py 2020-01-01 2024-12-31")
        sys.exit(1)

    start_date = sys.argv[1]
    end_date = sys.argv[2]

    fetcher = FREDDataFetcher()

    print(f"\nFetching FRED data from {start_date} to {end_date}...")
    print("=" * 70)

    # Fetch all series
    df = fetcher.fetch_all_series(start_date, end_date)

    print(f"\nFetched {len(df)} observations")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData completeness:")
    print(df.count() / len(df) * 100)

    # Calculate derived features
    df = fetcher.calculate_derived_features(df)

    # Add regime classification
    df = fetcher.add_regime_classification(df)

    # Add recession probability
    df = fetcher.add_recession_probability(df)

    print(f"\nMacro regime distribution:")
    print(df["macro_regime"].value_counts())

    print(f"\nRecession probability statistics:")
    print(df["recession_prob"].describe())

    # Save to CSV
    output_file = f"fred_data_{start_date}_{end_date}.csv"
    df.to_csv(output_file)
    print(f"\nSaved to {output_file}")


if __name__ == "__main__":
    main()
