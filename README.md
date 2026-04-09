# Sell-in-May Agent

A self-contained Claude Managed Agent that performs quantitative stock market
analysis using a pre-trained LSTM model, DTW k-NN pattern matching, and market
regime detection. Claude synthesises the statistical output into a plain-text
market narrative.

The agent mirrors the interface of the original Swift CLI (`sell-in-may`) and
produces identical JSON output, so it can be used as a drop-in replacement for
`scripts/bsky-poster.js`.

---

## Directory Structure

```
sell-in-may-agent/
├── agent.py                    # Main entry point (CLI + Managed Agent orchestration)
├── requirements.txt            # Python dependencies
├── config.yml.example          # Configuration template — copy to config.yml
├── .env                        # API keys (not in git)
├── .gitignore
│
├── forecaster/                 # Self-contained analysis engine
│   ├── __init__.py
│   ├── data_fetcher.py         # Yahoo Finance + FRED price / macro data
│   ├── macro_data_fetcher.py   # FRED series fetcher (FREDDataFetcher class)
│   ├── feature_engineer.py     # 24-feature [60×24] sequence builder
│   ├── regime_detector.py      # Volatility / trend / risk / macro regime
│   ├── lstm_model.py           # PyTorch LSTM inference
│   ├── pattern_matcher.py      # DTW k-NN pattern matching + scenario distribution
│   └── output_formatter.py     # JSON / text output (Swift CLI–compatible schema)
│
├── models/
│   └── lstm_model.pt           # Pre-trained PyTorch weights (253 KB)
│
├── data/
│   └── sp500.txt               # S&P 500 symbol list (501 tickers)
│
└── cache/                      # Auto-created at runtime
    ├── price_data/             # Per-symbol OHLCV CSV + metadata
    ├── macro/                  # FRED parquet cache
    └── patterns/               # Pattern library pickle (refreshed daily)
```

---

## Quick Start

### 1. Set up the Python environment

```bash
cd sell-in-may-agent
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp config.yml.example config.yml
# Edit config.yml and add your Anthropic API key (required)
# Optionally add a FRED API key for macro-economic features
```

Or export environment variables directly:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export FRED_API_KEY="your_fred_key"   # optional
```

Get keys:
- Anthropic: https://console.anthropic.com/settings/keys
- FRED (free): https://fred.stlouisfed.org/docs/api/api_key.html

### 3. Run

```bash
# Default: AI analysis with narrative
python agent.py AAPL

# Stats only (LSTM forecast + regime + pattern matching)
python agent.py ^GSPC --stats

# AI analysis with character limit (for Bluesky)
python agent.py MSFT --ai-analysis --count 400

# JSON output (compatible with bsky-poster.js)
python agent.py ^GSPC --stats --json
python agent.py NVDA --ai-analysis --count 400 --json
```

---

## How It Works

```
agent.py
  └── Claude Managed Agent session
        └── analyze_stock tool call (executed locally)
              ├── DataFetcher     → Yahoo Finance / Stooq OHLCV + FRED macro
              ├── FeatureEngineer → [60 × 24] feature sequence
              ├── RegimeDetector  → volatility / trend / risk sentiment
              ├── LSTMForecaster  → load models/lstm_model.pt → 5d/10d/20d forecasts
              └── PatternMatcher  → DTW k-NN → scenario distribution (p10–p90)
        └── Claude generates narrative from tool result
  └── Print streamed response to stdout
```

**On the first run** the agent and environment are created via the Managed Agents
API and their IDs are saved to `.agent_state.json`. Subsequent runs reuse them.

**The pattern library** is built from 3 years of S&P 500 history on first use
and cached in `cache/patterns/`. It is automatically refreshed every 24 hours.

---

## LSTM Model

- Architecture: 2-layer LSTM (hidden=64), multi-head output for 5d / 10d / 20d horizons
- Input: [batch=1, seq\_len=60, features=24] — 24 features per trading day
- Output: expected return (%) + annualised volatility (%) per horizon
- Weights: `models/lstm_model.pt` (253 KB, PyTorch checkpoint)
- Trained on: 10 years of S&P 500 constituent history

To retrain the model, use the training pipeline in the parent repository:
```bash
cd ../training
python train_lstm_model.py
cp models/lstm_model.pt ../sell-in-may-agent/models/lstm_model.pt
```

---

## Bsky-poster Integration

The JSON output schema matches the original Swift CLI exactly. To use the Python
agent as a drop-in replacement, update `scripts/bsky-poster.js`:

```javascript
// Change this line:
const output = execSync(`sell-in-may ${symbol} --ai-analysis --count ${count} --json`, ...);

// To:
const output = execSync(`python /path/to/sell-in-may-agent/agent.py ${symbol} --ai-analysis --count ${count} --json`, ...);
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `anthropic>=0.49` | Claude Managed Agents API |
| `torch` | LSTM model inference |
| `numpy`, `pandas` | Numerical computation |
| `yfinance` | Yahoo Finance price data |
| `python-dotenv` | `.env` file loading |
| `pyyaml` | `config.yml` loading |
| `pyarrow` | Parquet caching for FRED data (optional) |
