"""
LSTM Model Loader and Inference Engine

Loads the pre-trained PyTorch model from training/models/lstm_model.pt
and runs inference to produce multi-horizon price forecasts.

Architecture (must match training/train_lstm_model.py LSTMForecastModel):
  Input:  [batch=1, seq_len=60, features=24]
  LSTM:   2 layers, hidden=64, dropout=0.2
  Heads:  horizon_5, horizon_10, horizon_20
          each → Linear(64→32) → ReLU → Dropout → Linear(32→2)
  Output per head: [expected_return%, volatility%]

Ported from:
  training/train_lstm_model.py  (LSTMForecastModel class)
  Sources/Analytics/Forecasting/LSTMForecaster.swift
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import math
import numpy as np
import torch
import torch.nn as nn

# Model constants — must match training configuration exactly
SEQUENCE_LENGTH = 60
FEATURE_COUNT = 24
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
OUTPUT_HORIZONS = [5, 10, 20]

# Path to saved weights — bundled inside sell-in-may-agent/models/
# Path: forecaster/lstm_model.py -> forecaster/ -> sell-in-may-agent/ -> models/
DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "models" / "lstm_model.pt"


# =============================================================================
# Model architecture (identical copy from training/train_lstm_model.py)
# =============================================================================


class LSTMForecastModel(nn.Module):
    """
    Multi-horizon LSTM forecasting model.
    Must exactly match the architecture used during training.
    """

    def __init__(
        self,
        input_size: int = FEATURE_COUNT,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        output_horizons: List[int] = None,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        if output_horizons is None:
            output_horizons = OUTPUT_HORIZONS
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_horizons = output_horizons

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )

        self.output_heads = nn.ModuleDict(
            {
                f"horizon_{h}": nn.Sequential(
                    nn.Linear(hidden_size, hidden_size // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size // 2, 2),  # [expected_return, volatility]
                )
                for h in output_horizons
            }
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        lstm_out, _ = self.lstm(x)
        last = lstm_out[:, -1, :]  # (batch, hidden_size)
        return {
            f"horizon_{h}": self.output_heads[f"horizon_{h}"](last)
            for h in self.output_horizons
        }


# =============================================================================
# Data classes for forecast results
# =============================================================================


@dataclass
class HorizonForecast:
    horizon: int  # trading days (5, 10, or 20)
    expected_return: float  # percentage return (e.g. +0.5 means +0.5%)
    volatility_forecast: float  # annualized volatility percentage
    expected_price: float  # absolute price forecast
    confidence_lower: float  # 95% CI lower bound
    confidence_upper: float  # 95% CI upper bound


@dataclass
class LSTMForecastResult:
    symbol: str
    price_date: datetime
    current_price: float
    forecasts: List[HorizonForecast] = field(default_factory=list)
    model_version: str = "1.0"
    mae: float = 0.0
    rmse: float = 0.0


# =============================================================================
# Forecaster
# =============================================================================


class LSTMForecaster:
    """
    Loads the trained model from disk and runs inference.
    """

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._model: Optional[LSTMForecastModel] = None
        self._device = torch.device("cpu")

    def load_model(self) -> None:
        """Load model weights from disk. Call once before predict()."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"LSTM model not found at {self.model_path}.\n"
                f"Train the model first: cd training && python train_lstm_model.py"
            )

        model = LSTMForecastModel()
        state = torch.load(
            self.model_path, map_location=self._device, weights_only=False
        )

        # The checkpoint may be a raw state_dict or wrapped in a dict
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]

        model.load_state_dict(state)
        model.eval()
        self._model = model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def predict(
        self,
        feature_sequence: np.ndarray,
        current_price: float,
        price_date: datetime,
        symbol: str,
    ) -> LSTMForecastResult:
        """
        Run inference on a single [seq_len, feature_count] feature matrix.

        Args:
            feature_sequence: np.ndarray of shape (60, 24)
            current_price:    The current price (used to derive absolute prices)
            price_date:       Date of the most recent price bar
            symbol:           Ticker symbol

        Returns:
            LSTMForecastResult with per-horizon forecasts and confidence intervals.
        """
        if not self.is_loaded:
            self.load_model()

        if feature_sequence.shape != (SEQUENCE_LENGTH, FEATURE_COUNT):
            raise ValueError(
                f"Expected feature shape ({SEQUENCE_LENGTH}, {FEATURE_COUNT}), "
                f"got {feature_sequence.shape}"
            )

        x = torch.FloatTensor(feature_sequence).unsqueeze(0)  # (1, 60, 24)

        with torch.no_grad():
            outputs = self._model(x)

        forecasts = []
        for horizon in OUTPUT_HORIZONS:
            key = f"horizon_{horizon}"
            pred = outputs[key].squeeze(0).numpy()  # [expected_return, volatility]
            expected_return = float(pred[0])
            volatility = float(pred[1])

            expected_price = current_price * (1.0 + expected_return / 100.0)

            # 95% CI: ±2σ where σ = price * vol/100 * sqrt(horizon/252)
            sigma = current_price * (volatility / 100.0) * math.sqrt(horizon / 252.0)
            ci_lower = expected_price - 2 * sigma
            ci_upper = expected_price + 2 * sigma

            forecasts.append(
                HorizonForecast(
                    horizon=horizon,
                    expected_return=expected_return,
                    volatility_forecast=abs(volatility),
                    expected_price=expected_price,
                    confidence_lower=ci_lower,
                    confidence_upper=ci_upper,
                )
            )

        return LSTMForecastResult(
            symbol=symbol,
            price_date=price_date,
            current_price=current_price,
            forecasts=forecasts,
            model_version="1.0",
        )
