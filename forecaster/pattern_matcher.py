"""
Pattern Matcher for Sell-in-May Agent

Implements k-NN pattern matching using Dynamic Time Warping (DTW) distance
against a historical pattern library built from S&P 500 price data.

The pattern library is cached to disk daily to avoid rebuilding on every run.

Ported from:
  Sources/Analytics/Similarity/DTWCalculator.swift
  Sources/Analytics/Similarity/KNNMatcher.swift
  Sources/Analytics/Similarity/SimilarityEngine.swift
  Sources/Analytics/OutcomeModeling/OutcomeModeler.swift
  Sources/Analytics/PatternLibrary/PatternLibrary.swift
"""

import json
import pickle
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .regime_detector import MarketRegime

# Pattern matching configuration
PATTERN_WINDOW = 60  # Trading days in each historical pattern
K_NEIGHBORS = 20  # Number of top matches to use
REGIME_BOOST = 0.15  # +15% similarity boost for regime-matching patterns
MIN_SIMILARITY = 0.3  # Discard patterns below this threshold
PATTERN_LIBRARY_SYMBOL = "^GSPC"  # Build pattern library from S&P 500
CACHE_MAX_AGE_HOURS = 24


@dataclass
class PatternOutcomes:
    return_5d: Optional[float]
    return_10d: Optional[float]
    return_20d: Optional[float]


@dataclass
class HistoricalPattern:
    start_date: datetime
    end_date: datetime
    prices: np.ndarray  # Normalized [0,1] price curve
    raw_prices: np.ndarray  # Actual close prices
    regime: Optional[MarketRegime]
    outcomes: PatternOutcomes


@dataclass
class PatternMatch:
    pattern: HistoricalPattern
    similarity: float  # 0.0 – 1.0 (1.0 = identical)


@dataclass
class ScenarioPercentiles:
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float


@dataclass
class HorizonDistribution:
    expected_return: float
    ci_lower: float
    ci_upper: float
    probability_negative_return: float
    probability_high_drawdown: float


@dataclass
class ScenarioDistribution:
    percentiles: ScenarioPercentiles
    horizon_5d: Optional[HorizonDistribution] = None
    horizon_10d: Optional[HorizonDistribution] = None
    horizon_20d: Optional[HorizonDistribution] = None


@dataclass
class ConfidenceMetrics:
    match_count: int
    average_similarity: float
    regime_consistency: float
    overall_confidence: float
    macro_consistency: Optional[float] = None


@dataclass
class PatternAnalysisResult:
    top_matches: List[PatternMatch]
    scenario_distribution: ScenarioDistribution
    confidence: ConfidenceMetrics
    analysis_date: datetime


class PatternMatcher:
    """
    Builds a historical pattern library and matches the current price curve
    against it using DTW distance + k-NN aggregation.
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._library: Optional[List[HistoricalPattern]] = None

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def build_library(
        self, price_df: pd.DataFrame, current_regime: Optional[MarketRegime] = None
    ) -> None:
        """
        Build (or load from cache) the pattern library from a price DataFrame.

        Args:
            price_df: DataFrame with columns [date, adjusted_close].
                      Should contain several years of history.
            current_regime: Used to annotate patterns for regime filtering.
        """
        cache_path = self._library_cache_path()
        if cache_path.exists():
            age_h = (
                datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
            ).total_seconds() / 3600
            if age_h < CACHE_MAX_AGE_HOURS:
                try:
                    with open(cache_path, "rb") as f:
                        self._library = pickle.load(f)
                    print(
                        f"  Pattern library loaded from cache "
                        f"({len(self._library)} patterns, {age_h:.1f}h old)"
                    )
                    return
                except Exception:
                    pass

        print("  Building pattern library...")
        t0 = time.time()
        self._library = self._build_patterns(price_df)
        print(f"  Built {len(self._library)} patterns in {time.time() - t0:.1f}s")

        # Save cache
        try:
            with open(cache_path, "wb") as f:
                pickle.dump(self._library, f)
        except Exception:
            pass

    def analyze(
        self,
        current_prices: np.ndarray,
        current_regime: Optional[MarketRegime] = None,
    ) -> PatternAnalysisResult:
        """
        Find the k nearest historical patterns and derive a scenario distribution.

        Args:
            current_prices: Recent price array (at least PATTERN_WINDOW values).
            current_regime: Current market regime for similarity boosting.

        Returns:
            PatternAnalysisResult with top_matches and scenario_distribution.
        """
        if not self._library:
            raise RuntimeError("Pattern library not built. Call build_library() first.")

        # Normalize current window to [0, 1]
        query = _normalize_prices(current_prices[-PATTERN_WINDOW:])

        # Compute DTW similarity against all library patterns
        scored: List[Tuple[float, HistoricalPattern]] = []
        for pattern in self._library:
            dtw_dist = _dtw_distance(query, pattern.prices)
            similarity = _dtw_to_similarity(dtw_dist)

            # Regime matching boost
            if (
                current_regime is not None
                and pattern.regime is not None
                and _regimes_match(current_regime, pattern.regime)
            ):
                similarity = min(1.0, similarity + REGIME_BOOST)

            if similarity >= MIN_SIMILARITY:
                scored.append((similarity, pattern))

        # Sort by descending similarity, take top-K
        scored.sort(key=lambda x: -x[0])
        top_k = scored[:K_NEIGHBORS]

        top_matches = [PatternMatch(pattern=p, similarity=sim) for sim, p in top_k]

        # Build scenario distribution
        dist = _build_scenario_distribution(top_matches)
        confidence = _compute_confidence(top_matches, current_regime)

        return PatternAnalysisResult(
            top_matches=top_matches,
            scenario_distribution=dist,
            confidence=confidence,
            analysis_date=datetime.now(),
        )

    # -------------------------------------------------------------------------
    # Pattern library builder
    # -------------------------------------------------------------------------

    @staticmethod
    def _build_patterns(price_df: pd.DataFrame) -> List[HistoricalPattern]:
        """Extract sliding-window patterns with forward outcomes."""
        prices = price_df["adjusted_close"].values.astype(float)
        dates = pd.to_datetime(price_df["date"].values)

        horizons = [5, 10, 20]
        max_horizon = max(horizons)
        patterns = []

        for i in range(PATTERN_WINDOW, len(prices) - max_horizon):
            window = prices[i - PATTERN_WINDOW : i]
            norm = _normalize_prices(window)
            current = prices[i]

            outcomes = PatternOutcomes(
                return_5d=(
                    (prices[i + 5] - current) / current * 100.0
                    if i + 5 < len(prices)
                    else None
                ),
                return_10d=(
                    (prices[i + 10] - current) / current * 100.0
                    if i + 10 < len(prices)
                    else None
                ),
                return_20d=(
                    (prices[i + 20] - current) / current * 100.0
                    if i + 20 < len(prices)
                    else None
                ),
            )

            patterns.append(
                HistoricalPattern(
                    start_date=dates[i - PATTERN_WINDOW].to_pydatetime(),
                    end_date=dates[i - 1].to_pydatetime(),
                    prices=norm,
                    raw_prices=window.copy(),
                    regime=None,  # Regime tagging requires VIX; skip for the library
                    outcomes=outcomes,
                )
            )

        return patterns

    def _library_cache_path(self) -> Path:
        today = datetime.now().strftime("%Y-%m-%d")
        return self.cache_dir / f"pattern_library_{today}.pkl"


# =============================================================================
# Scenario distribution & confidence
# =============================================================================


def _build_scenario_distribution(
    matches: List[PatternMatch],
) -> ScenarioDistribution:
    if not matches:
        pct = ScenarioPercentiles(p10=-2.0, p25=-1.0, p50=0.0, p75=1.0, p90=2.0)
        return ScenarioDistribution(percentiles=pct)

    # Weighted by similarity
    weights = np.array([m.similarity for m in matches])
    weights = weights / weights.sum()

    def _horizon_returns(key: str) -> np.ndarray:
        vals = []
        for m in matches:
            v = getattr(m.pattern.outcomes, key)
            if v is not None:
                vals.append(v)
        return np.array(vals) if vals else np.array([0.0])

    all_returns_5 = _horizon_returns("return_5d")
    all_returns_10 = _horizon_returns("return_10d")
    all_returns_20 = _horizon_returns("return_20d")

    # Overall percentiles (across all horizons combined)
    all_returns = np.concatenate([all_returns_5, all_returns_10, all_returns_20])
    pct = ScenarioPercentiles(
        p10=float(np.percentile(all_returns, 10)),
        p25=float(np.percentile(all_returns, 25)),
        p50=float(np.percentile(all_returns, 50)),
        p75=float(np.percentile(all_returns, 75)),
        p90=float(np.percentile(all_returns, 90)),
    )

    return ScenarioDistribution(
        percentiles=pct,
        horizon_5d=_horizon_dist(all_returns_5),
        horizon_10d=_horizon_dist(all_returns_10),
        horizon_20d=_horizon_dist(all_returns_20),
    )


def _horizon_dist(returns: np.ndarray) -> HorizonDistribution:
    if len(returns) == 0:
        returns = np.array([0.0])
    mean = float(np.mean(returns))
    std = float(np.std(returns)) if len(returns) > 1 else 0.5
    prob_neg = float(np.mean(returns < 0))
    prob_drawdown = float(np.mean(returns < -5.0))
    return HorizonDistribution(
        expected_return=mean,
        ci_lower=mean - 1.96 * std,
        ci_upper=mean + 1.96 * std,
        probability_negative_return=prob_neg,
        probability_high_drawdown=prob_drawdown,
    )


def _compute_confidence(
    matches: List[PatternMatch],
    current_regime: Optional[MarketRegime],
) -> ConfidenceMetrics:
    if not matches:
        return ConfidenceMetrics(
            match_count=0,
            average_similarity=0.0,
            regime_consistency=0.0,
            overall_confidence=0.0,
        )

    avg_sim = float(np.mean([m.similarity for m in matches]))

    regime_match_count = 0
    if current_regime is not None:
        for m in matches:
            if m.pattern.regime is not None and _regimes_match(
                current_regime, m.pattern.regime
            ):
                regime_match_count += 1
        regime_consistency = regime_match_count / len(matches)
    else:
        regime_consistency = 0.5  # neutral when no regime info

    overall = avg_sim * 0.6 + regime_consistency * 0.4

    return ConfidenceMetrics(
        match_count=len(matches),
        average_similarity=avg_sim,
        regime_consistency=regime_consistency,
        overall_confidence=overall,
    )


# =============================================================================
# DTW implementation
# =============================================================================


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute DTW distance between two 1D time series.
    Uses standard O(n*m) DP with Sakoe-Chiba band of 10%.
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("inf")

    band = max(1, int(0.1 * max(n, m)))
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0

    for i in range(1, n + 1):
        j_lo = max(1, i - band)
        j_hi = min(m, i + band)
        for j in range(j_lo, j_hi + 1):
            cost = (a[i - 1] - b[j - 1]) ** 2
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])

    return float(np.sqrt(dtw[n, m]))


def _dtw_to_similarity(distance: float, scale: float = 1.0) -> float:
    """Convert DTW distance to a [0, 1] similarity score."""
    if np.isinf(distance) or np.isnan(distance):
        return 0.0
    return float(np.exp(-distance / scale))


# =============================================================================
# Helpers
# =============================================================================


def _normalize_prices(prices: np.ndarray) -> np.ndarray:
    """Normalize price array to [0, 1] range."""
    mn, mx = np.min(prices), np.max(prices)
    if mx == mn:
        return np.zeros_like(prices)
    return (prices - mn) / (mx - mn)


def _regimes_match(a: MarketRegime, b: MarketRegime) -> bool:
    """Check if two market regimes share the same volatility classification."""
    return a.volatility == b.volatility
