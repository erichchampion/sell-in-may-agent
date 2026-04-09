"""
Sell-in-May Forecaster Package

Provides stock market analysis using:
- LSTM deep learning model (PyTorch)
- k-NN DTW pattern matching
- Market regime detection
- Macro economic context (optional FRED data)
"""

from .data_fetcher import DataFetcher
from .feature_engineer import FeatureEngineer
from .regime_detector import RegimeDetector
from .lstm_model import LSTMForecaster
from .pattern_matcher import PatternMatcher
from .output_formatter import OutputFormatter

__all__ = [
    "DataFetcher",
    "FeatureEngineer",
    "RegimeDetector",
    "LSTMForecaster",
    "PatternMatcher",
    "OutputFormatter",
]
