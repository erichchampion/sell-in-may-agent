"""
Output Formatter for Sell-in-May Agent

Formats analysis results as JSON or plain text, matching the schema
produced by the Swift CLI (Sources/CLI/OutputFormatter.swift) so that
bsky-poster.js can consume the Python agent output without modification.

JSON schema produced:
{
  "symbol":       string,
  "analysisDate": ISO-8601,
  "price":        float,
  "date":         string,          (human-readable, e.g. "Apr 9, 2026, 3:00 PM")

  "marketRegime": {
    "volatility":    "low"|"medium"|"high",
    "trend":         "trending"|"meanReverting"|"neutral",
    "riskSentiment": "riskOn"|"riskOff"|"neutral"
  },

  "macroContext": {                 (omitted when FRED data unavailable)
    "regime":               string,
    "recessionProbability": float,
    "yieldCurve":           float|null,
    "highYieldSpread":      float|null,
    "unemployment":         float|null
  },

  "confidence": {
    "matchCount":         int,
    "averageSimilarity":  float,    (0-100 %)
    "regimeConsistency":  float,    (0-100 %)
    "overallConfidence":  float,    (0-100 %)
    "macroConsistency":   float|null
  },

  "scenarioDistribution": {
    "percentiles": { "p10": float, "p25": float, "p50": float, "p75": float, "p90": float },
    "horizon5d":   { expectedReturn, confidenceInterval, probNeg, probDrawdown },
    "horizon10d":  { ... },
    "horizon20d":  { ... }
  },

  "lstmForecast": {
    "forecasts": [
      { "horizon": int, "expectedPrice": float, "expectedReturn": float,
        "volatilityForecast": float,
        "confidenceInterval": { "lower": float, "upper": float } }
    ],
    "modelMetadata": { "version": str, "meanAbsoluteError": float, "rootMeanSquaredError": float }
  },

  "topMatches": [
    { "similarity": float (0-100 %), "startDate": ISO, "endDate": ISO,
      "forwardReturn5d": float|null, "forwardReturn20d": float|null,
      "regime": { "volatility": str, "trend": str, "riskSentiment": str } }
  ],

  "explanation": string,    (AI narrative from Claude; present in ai-analysis mode)
  "timing":      string|null
}
"""

import json
from datetime import datetime
from typing import Any, Dict, Optional

from .lstm_model import LSTMForecastResult
from .pattern_matcher import PatternAnalysisResult
from .regime_detector import MacroContext, MarketRegime


# =============================================================================
# Main formatter
# =============================================================================


class OutputFormatter:
    """Serialises analysis results to JSON or formatted text."""

    # -------------------------------------------------------------------------
    # JSON (primary format; consumed by bsky-poster.js)
    # -------------------------------------------------------------------------

    @staticmethod
    def to_json(
        symbol: str,
        forecast: LSTMForecastResult,
        pattern_analysis: PatternAnalysisResult,
        market_regime: MarketRegime,
        macro_context: MacroContext,
        explanation: Optional[str] = None,
        timing: Optional[str] = None,
        max_character_count: Optional[int] = None,
    ) -> str:
        obj: Dict[str, Any] = {}

        obj["symbol"] = symbol
        obj["analysisDate"] = datetime.now().isoformat()
        obj["price"] = forecast.current_price

        # Format date matching Swift CLI: "Apr 9, 2026, 3:00:00 PM"
        obj["date"] = forecast.price_date.strftime("%b %-d, %Y, %-I:%M:%S %p")

        # Market regime
        obj["marketRegime"] = {
            "volatility": market_regime.volatility,
            "trend": market_regime.trend,
            "riskSentiment": market_regime.risk_sentiment,
        }

        # Macro context
        if macro_context.is_complete:
            mc: Dict[str, Any] = {}
            if macro_context.macro_regime:
                mc["regime"] = macro_context.macro_regime
            if macro_context.recession_probability is not None:
                mc["recessionProbability"] = round(
                    macro_context.recession_probability, 4
                )
            if macro_context.yield_curve is not None:
                mc["yieldCurve"] = round(macro_context.yield_curve, 4)
            if macro_context.high_yield_spread is not None:
                mc["highYieldSpread"] = round(macro_context.high_yield_spread, 2)
            if macro_context.unemployment is not None:
                mc["unemployment"] = round(macro_context.unemployment, 2)
            obj["macroContext"] = mc

        # Confidence metrics
        conf = pattern_analysis.confidence
        conf_obj: Dict[str, Any] = {
            "matchCount": conf.match_count,
            "averageSimilarity": round(conf.average_similarity * 100, 2),
            "regimeConsistency": round(conf.regime_consistency * 100, 2),
            "overallConfidence": round(conf.overall_confidence * 100, 2),
        }
        if conf.macro_consistency is not None:
            conf_obj["macroConsistency"] = round(conf.macro_consistency * 100, 2)
        obj["confidence"] = conf_obj

        # Scenario distribution
        dist = pattern_analysis.scenario_distribution
        sd: Dict[str, Any] = {
            "percentiles": {
                "p10": round(dist.percentiles.p10, 4),
                "p25": round(dist.percentiles.p25, 4),
                "p50": round(dist.percentiles.p50, 4),
                "p75": round(dist.percentiles.p75, 4),
                "p90": round(dist.percentiles.p90, 4),
            }
        }
        for attr, key in [
            ("horizon_5d", "horizon5d"),
            ("horizon_10d", "horizon10d"),
            ("horizon_20d", "horizon20d"),
        ]:
            hd = getattr(dist, attr)
            if hd is not None:
                sd[key] = {
                    "expectedReturn": round(hd.expected_return, 4),
                    "confidenceInterval": {
                        "lower": round(hd.ci_lower, 4),
                        "upper": round(hd.ci_upper, 4),
                    },
                    "probabilityNegativeReturn": round(
                        hd.probability_negative_return * 100, 2
                    ),
                    "probabilityHighDrawdown": round(
                        hd.probability_high_drawdown * 100, 2
                    ),
                }
        obj["scenarioDistribution"] = sd

        # LSTM forecast
        forecasts_list = []
        for f in forecast.forecasts:
            entry: Dict[str, Any] = {
                "horizon": f.horizon,
                "expectedPrice": round(f.expected_price, 2),
                "expectedReturn": round(f.expected_return, 4),
                "volatilityForecast": round(f.volatility_forecast, 4),
                "confidenceInterval": {
                    "lower": round(f.confidence_lower, 2),
                    "upper": round(f.confidence_upper, 2),
                },
            }
            forecasts_list.append(entry)
        obj["lstmForecast"] = {
            "forecasts": forecasts_list,
            "modelMetadata": {
                "version": forecast.model_version,
                "meanAbsoluteError": round(forecast.mae, 4),
                "rootMeanSquaredError": round(forecast.rmse, 4),
            },
        }

        # Top pattern matches
        top_matches = []
        for match in pattern_analysis.top_matches[:5]:
            m: Dict[str, Any] = {
                "similarity": round(match.similarity * 100, 2),
                "startDate": match.pattern.start_date.isoformat(),
                "endDate": match.pattern.end_date.isoformat(),
                "forwardReturn5d": (
                    round(match.pattern.outcomes.return_5d, 4)
                    if match.pattern.outcomes.return_5d is not None
                    else None
                ),
                "forwardReturn20d": (
                    round(match.pattern.outcomes.return_20d, 4)
                    if match.pattern.outcomes.return_20d is not None
                    else None
                ),
                "regime": (
                    {
                        "volatility": match.pattern.regime.volatility,
                        "trend": match.pattern.regime.trend,
                        "riskSentiment": match.pattern.regime.risk_sentiment,
                    }
                    if match.pattern.regime
                    else {
                        "volatility": "unknown",
                        "trend": "unknown",
                        "riskSentiment": "unknown",
                    }
                ),
            }
            top_matches.append(m)
        obj["topMatches"] = top_matches

        # AI explanation (optional)
        if explanation is not None:
            obj["explanation"] = explanation
            obj["actualCharacterCount"] = len(explanation)
            if max_character_count is not None:
                obj["maxCharacterCount"] = max_character_count
        if timing is not None:
            obj["timing"] = timing

        return json.dumps(obj, indent=2, ensure_ascii=False)

    # -------------------------------------------------------------------------
    # Plain text (human-readable CLI output)
    # -------------------------------------------------------------------------

    @staticmethod
    def to_text(
        symbol: str,
        forecast: LSTMForecastResult,
        pattern_analysis: PatternAnalysisResult,
        market_regime: MarketRegime,
        macro_context: MacroContext,
        explanation: Optional[str] = None,
        timing: Optional[str] = None,
    ) -> str:
        W = 80
        SEP = "=" * W
        SUB = "-" * W
        lines = []

        lines += [
            SEP,
            f"Stock Analysis: {symbol}",
            f"Analysis Date: {datetime.now().strftime('%b %-d, %Y %-I:%M %p')}",
            SEP,
            "",
        ]

        # Market Regime
        lines += [
            "MARKET REGIME",
            SUB,
            f"Volatility:      {market_regime.volatility}",
            f"Trend:           {market_regime.trend}",
            f"Risk Sentiment:  {market_regime.risk_sentiment}",
            f"VIX Percentile:  {market_regime.vix_percentile:.1%}",
            "",
        ]

        # Macro Context
        if macro_context.is_complete:
            lines += ["MACRO ECONOMIC CONTEXT", SUB]
            if macro_context.macro_regime:
                lines.append(f"Regime: {macro_context.macro_regime}")
            if macro_context.recession_probability is not None:
                lines.append(
                    f"Recession Probability: {macro_context.recession_probability:.1%}"
                )
            lines.append("")

        # Confidence
        conf = pattern_analysis.confidence
        lines += [
            "CONFIDENCE METRICS",
            SUB,
            f"Pattern Matches:     {conf.match_count}",
            f"Average Similarity:  {conf.average_similarity:.1%}",
            f"Regime Consistency:  {conf.regime_consistency:.1%}",
            f"Overall Confidence:  {conf.overall_confidence:.1%}",
            "",
        ]

        # Scenario Distribution
        dist = pattern_analysis.scenario_distribution
        pct = dist.percentiles
        lines += [
            "SCENARIO DISTRIBUTION",
            SUB,
            "Return Percentiles:",
            f"  10th: {_fmt_pct(pct.p10)}",
            f"  25th: {_fmt_pct(pct.p25)}",
            f"  Median (50th): {_fmt_pct(pct.p50)}",
            f"  75th: {_fmt_pct(pct.p75)}",
            f"  90th: {_fmt_pct(pct.p90)}",
            "",
        ]

        for label, hd in [
            ("5-Day", dist.horizon_5d),
            ("10-Day", dist.horizon_10d),
            ("20-Day", dist.horizon_20d),
        ]:
            if hd is not None:
                lines += [
                    f"{label} Forecast:",
                    f"  Expected Return: {_fmt_pct(hd.expected_return)}",
                    f"  95% CI: {_fmt_pct(hd.ci_lower)} to {_fmt_pct(hd.ci_upper)}",
                    f"  P(Negative Return): {hd.probability_negative_return:.1%}",
                    f"  P(High Drawdown >5%): {hd.probability_high_drawdown:.1%}",
                    "",
                ]

        # LSTM Forecast
        lines += ["LSTM DEEP LEARNING FORECAST", SUB]
        for f in forecast.forecasts:
            lines += [
                f"{f.horizon}-Day Forecast:",
                f"  Expected Price:  ${f.expected_price:.2f}",
                f"  Expected Return: {_fmt_pct(f.expected_return)}",
                f"  Volatility:      {f.volatility_forecast:.2f}%",
                f"  95% CI:          ${f.confidence_lower:.2f} – ${f.confidence_upper:.2f}",
                "",
            ]
        lines += [
            "Model Information:",
            f"  Version: {forecast.model_version}",
            f"  MAE: {forecast.mae:.4f}",
            f"  RMSE: {forecast.rmse:.4f}",
            "",
        ]

        # Top Pattern Matches
        lines += ["TOP PATTERN MATCHES", SUB]
        for idx, match in enumerate(pattern_analysis.top_matches[:5]):
            p = match.pattern
            lines += [
                f"Match {idx + 1}:",
                f"  Similarity: {match.similarity:.1%}",
                f"  Date Range: {p.start_date.strftime('%m/%d/%y')} – "
                f"{p.end_date.strftime('%m/%d/%y')}",
            ]
            if p.outcomes.return_5d is not None:
                lines.append(f"  Forward Return (5d): {_fmt_pct(p.outcomes.return_5d)}")
            if p.outcomes.return_20d is not None:
                lines.append(
                    f"  Forward Return (20d): {_fmt_pct(p.outcomes.return_20d)}"
                )
            lines.append("")

        # AI Analysis
        if explanation is not None:
            lines += [
                SEP,
                f"AI Analysis: {symbol}",
                SEP,
                "",
                "AI ANALYSIS",
                SUB,
                explanation,
                "",
            ]
            if timing is not None:
                lines.append(f"[{timing}]")

        return "\n".join(lines)


# =============================================================================
# Helpers
# =============================================================================


def _fmt_pct(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f}%"
