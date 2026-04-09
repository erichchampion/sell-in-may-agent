"""
Feature Engineer for Sell-in-May Agent

Builds the 24-feature input sequences expected by the LSTM model.

Feature layout per timestep (matches LSTMSequenceBuilder.swift + train_lstm_model.py):
  [0]    log_return           (normalized)
  [1]    realized_volatility  (normalized)
  [2]    vol_of_vol           (normalized)
  [3-5]  volatility_regime    (one-hot 3: low/medium/high)
  [6-8]  trend_regime         (one-hot 3: trending/meanReverting/neutral)
  [9-11] risk_sentiment       (one-hot 3: riskOn/riskOff/neutral)
  [12]   vix_percentile       (0-1 continuous)
  [13]   normalized_volume    (z-score)
  [14]   yield_curve          (normalized)
  [15]   high_yield_spread    (normalized)
  [16]   ted_spread           (normalized)
  [17]   unemployment         (normalized)
  [18]   inflation_expectation(normalized)
  [19-23] macro_regime        (one-hot 5: expansion/slowdown/recession/recovery/stagflation)

Ported from training/train_lstm_model.py
"""

from typing import Optional
import numpy as np
import pandas as pd

# Model constants
SEQUENCE_LENGTH = 60
FEATURE_COUNT = 24

# Regime thresholds (match AppConfig.swift defaults)
VOLATILITY_LOW_THRESHOLD = 0.33
VOLATILITY_HIGH_THRESHOLD = 0.67
TREND_STRONG_THRESHOLD = 0.5
TREND_WEAK_THRESHOLD = 0.1

# Feature windows
VOLATILITY_WINDOW = 20
TREND_WINDOW = 60
VIX_LOOKBACK_DAYS = 252

# Fallback VIX percentile values when VIX data is unavailable
VIX_PERCENTILE_FALLBACK_HIGH = 0.6
VIX_PERCENTILE_FALLBACK_LOW = 0.4
VIX_PERCENTILE_FALLBACK_DEFAULT = 0.5

# Macro regime index mapping
MACRO_REGIME_MAP = {
    "expansion": 0,
    "slowdown": 1,
    "recession": 2,
    "recovery": 3,
    "stagflation": 4,
}


class FeatureEngineer:
    """
    Converts raw OHLCV + VIX + macro data into the [seq_len, feature_count]
    tensor expected by the LSTM model.
    """

    def __init__(
        self,
        sequence_length: int = SEQUENCE_LENGTH,
        volatility_window: int = VOLATILITY_WINDOW,
        trend_window: int = TREND_WINDOW,
    ):
        self.sequence_length = sequence_length
        self.volatility_window = volatility_window
        self.trend_window = trend_window

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def build_inference_sequence(
        self,
        price_df: pd.DataFrame,
        vix_prices: np.ndarray,
        macro_df: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """
        Build the most-recent [sequence_length, FEATURE_COUNT] feature matrix
        for model inference.

        Args:
            price_df: DataFrame with columns [date, adjusted_close, volume, ...]
                      Must have at least sequence_length + volatility_window rows.
            vix_prices: 1D array of VIX close prices aligned to price_df dates.
            macro_df:   Optional DataFrame indexed by date with macro indicators.

        Returns:
            np.ndarray of shape (sequence_length, FEATURE_COUNT)
        """
        prices = price_df["adjusted_close"].values.astype(float)
        volumes = price_df["volume"].values.astype(float)

        min_needed = self.sequence_length + self.volatility_window
        if len(prices) < min_needed:
            raise ValueError(
                f"Need at least {min_needed} price rows, got {len(prices)}"
            )

        # Use the last (sequence_length + 2*volatility_window) rows to ensure
        # we have enough lookback for vol-of-vol calculation.
        lookback = self.sequence_length + 2 * self.volatility_window
        prices = prices[-lookback:]
        volumes = volumes[-lookback:]

        if len(vix_prices) > 0:
            vix_prices = vix_prices[-lookback:]

        # Pre-compute full-array statistics
        all_returns = _log_returns(prices)  # len = len(prices) - 1
        all_realized_vols = _realized_volatility(all_returns, self.volatility_window)
        all_vol_of_vols = _volatility_of_volatility(
            all_returns, self.volatility_window, self.volatility_window
        )

        # Volume normalisation parameters (whole window)
        vol_mean = np.mean(volumes)
        vol_std = np.std(volumes) if len(volumes) > 1 else 1.0

        # Align macro_df dates with price_df dates for the lookback window
        aligned_macro: Optional[pd.DataFrame] = None
        if macro_df is not None and not macro_df.empty:
            price_dates = price_df["date"].values[-lookback:]
            aligned_macro = self._align_macro(macro_df, price_dates)

        # We want the LAST `sequence_length` timesteps of the lookback window
        seq_start = len(prices) - self.sequence_length

        sequence_features = []
        for i in range(self.sequence_length):
            price_idx = seq_start + i  # index into the lookback window
            features = self._build_timestep_features(
                price_idx=price_idx,
                prices=prices,
                volumes=volumes,
                vol_mean=vol_mean,
                vol_std=vol_std,
                all_returns=all_returns,
                all_realized_vols=all_realized_vols,
                all_vol_of_vols=all_vol_of_vols,
                vix_prices=vix_prices,
                aligned_macro=aligned_macro,
                seq_start=seq_start,
            )
            sequence_features.append(features)

        arr = np.array(sequence_features)  # (seq_len, FEATURE_COUNT)
        assert arr.shape == (self.sequence_length, FEATURE_COUNT), (
            f"Feature shape mismatch: {arr.shape} vs "
            f"({self.sequence_length}, {FEATURE_COUNT})"
        )
        return arr

    # -------------------------------------------------------------------------
    # Per-timestep feature builder
    # -------------------------------------------------------------------------

    def _build_timestep_features(
        self,
        price_idx: int,
        prices: np.ndarray,
        volumes: np.ndarray,
        vol_mean: float,
        vol_std: float,
        all_returns: np.ndarray,
        all_realized_vols: np.ndarray,
        all_vol_of_vols: np.ndarray,
        vix_prices: np.ndarray,
        aligned_macro: Optional[pd.DataFrame],
        seq_start: int,
    ) -> np.ndarray:
        features = []

        # ------------------------------------------------------------------
        # 1. Log return (normalized)
        # ------------------------------------------------------------------
        if price_idx > 0 and (price_idx - 1) < len(all_returns):
            log_ret = all_returns[price_idx - 1]
            norm_window = all_returns[
                -(self.sequence_length + self.volatility_window) :
            ]
            features.append(_normalize(log_ret, norm_window))
        else:
            features.append(0.0)

        # ------------------------------------------------------------------
        # 2. Realized volatility (normalized)
        # ------------------------------------------------------------------
        vol_idx = price_idx - self.volatility_window
        if 0 <= vol_idx < len(all_realized_vols):
            features.append(_normalize(all_realized_vols[vol_idx], all_realized_vols))
        else:
            features.append(0.0)

        # ------------------------------------------------------------------
        # 3. Volatility-of-volatility (normalized)
        # ------------------------------------------------------------------
        vov_idx = vol_idx - self.volatility_window
        if 0 <= vov_idx < len(all_vol_of_vols):
            features.append(_normalize(all_vol_of_vols[vov_idx], all_vol_of_vols))
        else:
            features.append(0.0)

        # ------------------------------------------------------------------
        # 4-12. Regime one-hots + VIX percentile
        # ------------------------------------------------------------------
        vix_pct = self._compute_vix_percentile(price_idx, vix_prices, all_realized_vols)

        trend_str = _trend_strength(
            prices[max(0, price_idx - self.trend_window + 1) : price_idx + 1],
            window=min(price_idx + 1, self.trend_window),
        )
        if trend_str is None:
            trend_str = 0.0

        vol_regime = _classify_volatility(vix_pct)
        trend_regime = _classify_trend(trend_str)
        risk_regime = _classify_risk_sentiment(vix_pct)

        features.extend(_one_hot(vol_regime, 3))  # [3-5]
        features.extend(_one_hot(trend_regime, 3))  # [6-8]
        features.extend(_one_hot(risk_regime, 3))  # [9-11]
        features.append(vix_pct)  # [12]

        # ------------------------------------------------------------------
        # 13. Normalized volume
        # ------------------------------------------------------------------
        norm_vol = (volumes[price_idx] - vol_mean) / vol_std if vol_std > 0 else 0.0
        features.append(float(norm_vol))  # [13]

        # ------------------------------------------------------------------
        # 14-23. Macro features (or defaults)
        # ------------------------------------------------------------------
        macro_feats = self._get_macro_features(aligned_macro, price_idx - seq_start)
        features.extend(macro_feats)

        return np.array(features, dtype=np.float32)

    # -------------------------------------------------------------------------
    # VIX percentile
    # -------------------------------------------------------------------------

    def _compute_vix_percentile(
        self, price_idx: int, vix_prices: np.ndarray, all_realized_vols: np.ndarray
    ) -> float:
        if len(vix_prices) > 0:
            vix_idx = min(price_idx, len(vix_prices) - 1)
            if vix_idx >= VIX_LOOKBACK_DAYS:
                hist = vix_prices[: vix_idx + 1]
                cur = vix_prices[vix_idx]
                return _vix_percentile(cur, hist, VIX_LOOKBACK_DAYS)
            # Insufficient VIX history; fall back to realized vol proxy
            if len(all_realized_vols) > 20:
                recent = np.mean(all_realized_vols[-20:])
                hist_mean = np.mean(all_realized_vols)
                return (
                    VIX_PERCENTILE_FALLBACK_HIGH
                    if recent > hist_mean
                    else VIX_PERCENTILE_FALLBACK_LOW
                )
        return VIX_PERCENTILE_FALLBACK_DEFAULT

    # -------------------------------------------------------------------------
    # Macro feature helper
    # -------------------------------------------------------------------------

    @staticmethod
    def _align_macro(macro_df: pd.DataFrame, price_dates: np.ndarray) -> pd.DataFrame:
        """
        Reindex macro_df to match the lookback price dates, forward-filling.
        Returns a DataFrame indexed 0..N-1 aligned with the price array.
        """
        # Convert price_dates (numpy datetime64) to pandas DatetimeIndex
        date_index = pd.DatetimeIndex(price_dates)
        # Normalize to date only (remove time component)
        date_index = date_index.normalize()
        macro_index = pd.DatetimeIndex(macro_df.index).normalize()
        macro_df = macro_df.copy()
        macro_df.index = macro_index
        aligned = macro_df.reindex(date_index).ffill().bfill()
        aligned = aligned.reset_index(drop=True)
        return aligned

    @staticmethod
    def _get_macro_features(
        aligned_macro: Optional[pd.DataFrame], row_idx: int
    ) -> list:
        """
        Return 10 macro features for a single timestep.
        Falls back to neutral defaults when data is unavailable.
        """
        defaults_scalar = [0.0, 0.5, 0.2, 0.3, 0.4]  # 5 scalar macro feats
        defaults_regime = [0, 1, 0, 0, 0]  # slowdown one-hot

        if aligned_macro is None or aligned_macro.empty:
            return defaults_scalar + defaults_regime

        if row_idx < 0 or row_idx >= len(aligned_macro):
            return defaults_scalar + defaults_regime

        try:
            row = aligned_macro.iloc[row_idx]

            yield_curve = (
                row.get("yield_curve", 0.0)
                if hasattr(row, "get")
                else (row["yield_curve"] if "yield_curve" in row.index else 0.0)
            )
            hy_spread = (
                row.get("high_yield_spread", 400.0)
                if hasattr(row, "get")
                else (
                    row["high_yield_spread"]
                    if "high_yield_spread" in row.index
                    else 400.0
                )
            )
            ted_spread = (
                row.get("ted_spread", 0.2)
                if hasattr(row, "get")
                else (row["ted_spread"] if "ted_spread" in row.index else 0.2)
            )
            unemployment = (
                row.get("unemployment", 4.0)
                if hasattr(row, "get")
                else (row["unemployment"] if "unemployment" in row.index else 4.0)
            )
            breakeven = (
                row.get("breakeven_5y", 2.0)
                if hasattr(row, "get")
                else (row["breakeven_5y"] if "breakeven_5y" in row.index else 2.0)
            )
            regime_str = (
                row.get("macro_regime", "slowdown")
                if hasattr(row, "get")
                else (
                    row["macro_regime"] if "macro_regime" in row.index else "slowdown"
                )
            )

            # Handle NaN
            def _safe(v, default):
                try:
                    return default if (v is None or np.isnan(float(v))) else float(v)
                except (TypeError, ValueError):
                    return default

            yield_curve = _safe(yield_curve, 0.0)
            hy_spread = _safe(hy_spread, 400.0)
            ted_spread = _safe(ted_spread, 0.2)
            unemployment = _safe(unemployment, 4.0)
            breakeven = _safe(breakeven, 2.0)

            norm_yield = float(np.clip(yield_curve / 2.0, -1.0, 1.0))
            norm_hy = float(np.clip((hy_spread - 300.0) / 500.0, 0.0, 1.0))
            norm_ted = float(np.clip(ted_spread, 0.0, 1.0))
            norm_unemp = float(np.clip((unemployment - 3.0) / 7.0, 0.0, 1.0))
            norm_inf = float(np.clip(breakeven / 5.0, 0.0, 1.0))

            regime_idx = MACRO_REGIME_MAP.get(str(regime_str), 1)
            regime_oh = list(_one_hot(regime_idx, 5))

            return [norm_yield, norm_hy, norm_ted, norm_unemp, norm_inf] + regime_oh

        except Exception:
            return defaults_scalar + defaults_regime


# =============================================================================
# Pure-function helpers (mirroring train_lstm_model.py)
# =============================================================================


def _log_returns(prices: np.ndarray) -> np.ndarray:
    """Calculate log returns from price series."""
    if len(prices) < 2:
        return np.array([])
    ratios = np.divide(
        prices[1:],
        prices[:-1],
        out=np.zeros(len(prices) - 1, dtype=float),
        where=(prices[:-1] > 0),
    )
    return np.log(ratios, out=np.zeros_like(ratios), where=(ratios > 0))


def _realized_volatility(returns: np.ndarray, window: int = 20) -> np.ndarray:
    """Annualized rolling realized volatility."""
    if len(returns) < window:
        return np.array([])
    s = pd.Series(returns)
    vols = s.rolling(window=window, min_periods=window).std() * np.sqrt(252.0)
    return vols.values[window - 1 :]


def _volatility_of_volatility(
    returns: np.ndarray, window: int = 20, vol_window: int = 20
) -> np.ndarray:
    vols = _realized_volatility(returns, window)
    if len(vols) < vol_window:
        return np.array([])
    s = pd.Series(vols)
    vov = s.rolling(window=vol_window, min_periods=vol_window).std()
    return vov.values[vol_window - 1 :]


def _trend_strength(prices: np.ndarray, window: int = 60) -> Optional[float]:
    if len(prices) < 2:
        return None
    w = prices[-window:] if len(prices) >= window else prices
    n = len(w)
    x = np.arange(n, dtype=float)
    x_m, y_m = np.mean(x), np.mean(w)
    denom = np.sum((x - x_m) ** 2)
    if denom == 0:
        return None
    slope = np.sum((x - x_m) * (w - y_m)) / denom
    rets = _log_returns(w)
    if len(rets) == 0:
        return None
    std = np.std(rets)
    if std == 0:
        return None
    return slope / std


def _vix_percentile(
    current: float, historical: np.ndarray, lookback: int = 252
) -> float:
    recent = historical[-lookback:] if len(historical) >= lookback else historical
    if len(recent) == 0:
        return 0.5
    below = np.sum(np.sort(recent) < current)
    return float(below) / float(len(recent))


def _classify_volatility(vix_pct: float) -> int:
    """0=low, 1=medium, 2=high"""
    if vix_pct < VOLATILITY_LOW_THRESHOLD:
        return 0
    elif vix_pct < VOLATILITY_HIGH_THRESHOLD:
        return 1
    return 2


def _classify_trend(trend_str: float) -> int:
    """0=trending, 1=meanReverting, 2=neutral"""
    a = abs(trend_str)
    if a > TREND_STRONG_THRESHOLD:
        return 0
    elif a < TREND_WEAK_THRESHOLD:
        return 2
    return 1


def _classify_risk_sentiment(vix_pct: float) -> int:
    """0=riskOn, 1=riskOff, 2=neutral"""
    if vix_pct > VOLATILITY_HIGH_THRESHOLD:
        return 1
    elif vix_pct < VOLATILITY_LOW_THRESHOLD:
        return 0
    return 2


def _one_hot(value: int, num_classes: int) -> np.ndarray:
    enc = np.zeros(num_classes, dtype=np.float32)
    if 0 <= value < num_classes:
        enc[value] = 1.0
    return enc


def _normalize(value: float, values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    mean, std = np.mean(values), np.std(values)
    if std == 0:
        return 0.0
    return float((value - mean) / std)


# Re-export for use by other modules
from typing import Optional  # noqa: E402 (already imported above, harmless)
