"""
Regime Detector for Sell-in-May Agent

Classifies current market conditions along three axes:
  - Volatility regime:   low / medium / high
  - Trend regime:        trending / meanReverting / neutral
  - Risk sentiment:      riskOn / riskOff / neutral
  - Macro regime:        expansion / slowdown / recession / recovery / stagflation
    (only when FRED macro data is available)

Also computes a recession probability score.

Ported from:
  Sources/Analytics/RegimeDetection/RegimeDetector.swift
  Sources/Analytics/RegimeDetection/RegimeClassifier.swift
  Sources/Analytics/RegimeDetection/MacroRegimeClassifier.swift
  training/train_lstm_model.py
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd

from .feature_engineer import (
    _log_returns,
    _realized_volatility,
    _trend_strength,
    _vix_percentile,
    _classify_volatility,
    _classify_trend,
    _classify_risk_sentiment,
)

# Threshold constants (mirrored from AppConfig.swift)
VOLATILITY_LOW_THRESHOLD = 0.33
VOLATILITY_HIGH_THRESHOLD = 0.67
VIX_LOOKBACK_DAYS = 252

# Regime label maps
VOLATILITY_LABELS = {0: "low", 1: "medium", 2: "high"}
TREND_LABELS = {0: "trending", 1: "meanReverting", 2: "neutral"}
RISK_LABELS = {0: "riskOn", 1: "riskOff", 2: "neutral"}
MACRO_LABELS = {
    0: "expansion",
    1: "slowdown",
    2: "recession",
    3: "recovery",
    4: "stagflation",
}


@dataclass
class MarketRegime:
    volatility: str  # "low" | "medium" | "high"
    trend: str  # "trending" | "meanReverting" | "neutral"
    risk_sentiment: str  # "riskOn" | "riskOff" | "neutral"
    vix_percentile: float  # 0.0 – 1.0


@dataclass
class MacroContext:
    macro_regime: Optional[str] = (
        None  # expansion / slowdown / recession / recovery / stagflation
    )
    recession_probability: Optional[float] = None
    yield_curve: Optional[float] = None
    high_yield_spread: Optional[float] = None
    unemployment: Optional[float] = None
    is_complete: bool = False


@dataclass
class RegimeResult:
    market_regime: MarketRegime
    macro_context: MacroContext = field(default_factory=MacroContext)


class RegimeDetector:
    """
    Detects current market regime from price, VIX, and optional macro data.
    """

    def detect(
        self,
        price_df: pd.DataFrame,
        vix_prices: np.ndarray,
        macro_df: Optional[pd.DataFrame] = None,
    ) -> RegimeResult:
        """
        Detect the current market regime.

        Args:
            price_df:   DataFrame with 'adjusted_close' column (recent history).
            vix_prices: 1D array of VIX close values aligned to price_df dates.
            macro_df:   Optional FRED-aligned DataFrame (daily).

        Returns:
            RegimeResult containing MarketRegime and MacroContext.
        """
        prices = price_df["adjusted_close"].values.astype(float)

        # ---- VIX percentile -----------------------------------------------
        vix_pct = self._calc_vix_percentile(prices, vix_prices)

        # ---- Trend strength -----------------------------------------------
        trend_str = _trend_strength(prices, window=min(len(prices), 60))
        if trend_str is None:
            trend_str = 0.0

        # ---- Classify regimes ---------------------------------------------
        vol_idx = _classify_volatility(vix_pct)
        trend_idx = _classify_trend(trend_str)
        risk_idx = _classify_risk_sentiment(vix_pct)

        market_regime = MarketRegime(
            volatility=VOLATILITY_LABELS[vol_idx],
            trend=TREND_LABELS[trend_idx],
            risk_sentiment=RISK_LABELS[risk_idx],
            vix_percentile=vix_pct,
        )

        # ---- Macro context (optional) -------------------------------------
        macro_ctx = self._build_macro_context(macro_df)

        return RegimeResult(market_regime=market_regime, macro_context=macro_ctx)

    # -------------------------------------------------------------------------
    # Internals
    # -------------------------------------------------------------------------

    @staticmethod
    def _calc_vix_percentile(prices: np.ndarray, vix_prices: np.ndarray) -> float:
        """Compute VIX percentile vs. 1-year lookback."""
        if len(vix_prices) == 0:
            # Fall back to realized vol proxy
            if len(prices) > 22:
                returns = _log_returns(prices)
                rv = _realized_volatility(returns, 20)
                if len(rv) > 20:
                    recent_vol = np.mean(rv[-20:])
                    hist_vol = np.mean(rv)
                    return 0.6 if recent_vol > hist_vol else 0.4
            return 0.5

        current_vix = vix_prices[-1]
        return _vix_percentile(current_vix, vix_prices, VIX_LOOKBACK_DAYS)

    @staticmethod
    def _build_macro_context(macro_df: Optional[pd.DataFrame]) -> MacroContext:
        """Extract the latest macro snapshot from the aligned DataFrame."""
        if macro_df is None or macro_df.empty:
            return MacroContext(is_complete=False)

        try:
            latest = macro_df.iloc[-1]

            def _safe_get(row, key, default):
                val = (
                    row.get(key, default)
                    if hasattr(row, "get")
                    else (row[key] if key in row.index else default)
                )
                try:
                    v = float(val)
                    return default if np.isnan(v) else v
                except (TypeError, ValueError):
                    return default

            yield_curve = _safe_get(latest, "yield_curve", None)
            hy_spread = _safe_get(latest, "high_yield_spread", None)
            unemployment = _safe_get(latest, "unemployment", None)
            macro_regime = str(
                latest.get("macro_regime", "slowdown")
                if hasattr(latest, "get")
                else latest["macro_regime"]
                if "macro_regime" in latest.index
                else "slowdown"
            )

            recession_prob = _calc_recession_probability(
                yield_curve=yield_curve,
                unemployment=unemployment,
                sentiment=_safe_get(latest, "sentiment", None),
                hy_spread=hy_spread,
            )

            return MacroContext(
                macro_regime=macro_regime,
                recession_probability=recession_prob,
                yield_curve=yield_curve,
                high_yield_spread=hy_spread,
                unemployment=unemployment,
                is_complete=True,
            )
        except Exception:
            return MacroContext(is_complete=False)


# =============================================================================
# Standalone helpers
# =============================================================================


def _calc_recession_probability(
    yield_curve: Optional[float],
    unemployment: Optional[float],
    sentiment: Optional[float],
    hy_spread: Optional[float],
) -> float:
    """
    Compute recession probability 0.0 – 1.0.
    Weights: yield curve 40%, unemployment 30%, sentiment 20%, credit 10%.
    Mirrors MacroRegimeClassifier.swift.
    """
    score = 0.0

    if yield_curve is not None:
        if yield_curve < -0.1:
            score += 0.40
        elif yield_curve < 0.2:
            score += 0.20

    if unemployment is not None:
        if unemployment > 5.0:
            score += 0.30
        elif unemployment > 4.5:
            score += 0.15

    if sentiment is not None:
        if sentiment < 70.0:
            score += 0.20
        elif sentiment < 80.0:
            score += 0.10

    if hy_spread is not None:
        if hy_spread > 700.0:
            score += 0.10
        elif hy_spread > 600.0:
            score += 0.05

    return min(score, 1.0)
