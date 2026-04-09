#!/usr/bin/env python3
"""
Sell-in-May Claude Managed Agent

Recreates the sell-in-may CLI tool as a Claude Managed Agent using the
Anthropic beta Managed Agents API.

Usage (mirrors the Swift CLI):
  python agent.py AAPL
  python agent.py AAPL --stats
  python agent.py AAPL --ai-analysis
  python agent.py ^GSPC --stats --json
  python agent.py ^GSPC --ai-analysis --count 400
  python agent.py ^GSPC --ai-analysis --json --count 400

Environment variables (set in .env):
  ANTHROPIC_API_KEY   Required. Anthropic API key.
  FRED_API_KEY        Optional. Enables macro-economic features.
  AGENT_ID            Reuse an existing agent (auto-stored after first run).
  ENVIRONMENT_ID      Reuse an existing environment (auto-stored after first run).

The agent registers an `analyze_stock` custom tool which Claude calls to
run the local Python forecaster (LSTM model + DTW pattern matching).
Claude then synthesises a natural-language explanation from the results.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Load .env before anything else
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    # python-dotenv not installed; rely on environment variables being set
    pass

import anthropic

# Local forecaster imports
sys.path.insert(0, str(Path(__file__).parent))
from forecaster.data_fetcher import DataFetcher
from forecaster.feature_engineer import FeatureEngineer
from forecaster.regime_detector import RegimeDetector, MacroContext
from forecaster.lstm_model import LSTMForecaster
from forecaster.pattern_matcher import PatternMatcher
from forecaster.output_formatter import OutputFormatter

# =============================================================================
# Configuration
# =============================================================================

AGENT_NAME = "Sell-in-May Forecaster"
MODEL_ID = "claude-sonnet-4-6"
AGENT_ROOT = Path(__file__).parent  # sell-in-may-agent/
AGENT_STATE_FILE = AGENT_ROOT / ".agent_state.json"
CACHE_DIR = AGENT_ROOT / "cache"
MODELS_DIR = AGENT_ROOT / "models"
DATA_DIR = AGENT_ROOT / "data"


def load_config() -> dict:
    """
    Load optional configuration from config.yml (or config.local.yml) in the
    agent root directory. These values supplement environment variables; env vars
    take precedence.
    """
    try:
        import yaml

        for name in ("config.yml", "config.local.yml"):
            config_file = AGENT_ROOT / name
            if config_file.exists():
                with open(config_file) as f:
                    cfg = yaml.safe_load(f) or {}
                return cfg
    except Exception:
        pass
    return {}


SYSTEM_PROMPT = """\
You are a quantitative finance assistant specialising in equity market analysis.

You have access to the `analyze_stock` tool which runs a full statistical analysis
of any stock ticker using:
  - A pre-trained LSTM deep learning model (multi-horizon forecasts: 5d, 10d, 20d)
  - Dynamic Time Warping (DTW) k-nearest-neighbour pattern matching against
    10 years of S&P 500 history
  - Market regime detection (volatility, trend, risk sentiment)
  - Optional macro-economic context (FRED indicators)

When asked to analyse a stock, ALWAYS call `analyze_stock` first to obtain the
quantitative data, then write a clear, informative explanation of the forecast.

Guidelines for your explanation:
- Lead with the LSTM model's 5-day expected return and the current market regime.
- Mention the most relevant historical pattern matches and what they imply.
- Include the 20-day scenario distribution percentiles (bear / base / bull case).
- Flag any macro economic risks if data is available.
- Be concise and factual. Avoid hype or excessive hedging.
- Use plain text — no markdown headers or bullet points (these will be posted
  to Bluesky where markdown does not render).
"""

ANALYZE_STOCK_TOOL = {
    "type": "custom",
    "name": "analyze_stock",
    "description": (
        "Run a full quantitative analysis of a stock ticker. "
        "Fetches 10 years of price history, runs the pre-trained LSTM model, "
        "performs DTW k-NN pattern matching, and detects the current market regime. "
        "Returns structured JSON with LSTM forecasts (5d/10d/20d), confidence "
        "intervals, scenario distribution percentiles (p10–p90), top 5 historical "
        "pattern matches, and optional macro-economic context. "
        "Call this tool FIRST before writing any analysis. "
        "Always pass the symbol exactly as provided by the user (e.g. AAPL, ^GSPC, MSFT)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {
                "type": "string",
                "description": "Stock ticker symbol, e.g. 'AAPL', '^GSPC', 'MSFT'",
            },
            "include_pattern_matching": {
                "type": "boolean",
                "description": (
                    "Whether to include DTW pattern matching (slower, ~30s). "
                    "Defaults to true."
                ),
            },
        },
        "required": ["symbol"],
    },
}


# =============================================================================
# Core forecasting logic (the tool implementation)
# =============================================================================


def run_analysis(
    symbol: str,
    include_pattern_matching: bool = True,
    fred_api_key: Optional[str] = None,
) -> dict:
    """
    Run the full analysis pipeline for a symbol.
    Returns a dict that will be serialised and sent back to Claude as tool result.
    """
    fetcher = DataFetcher(
        cache_dir=CACHE_DIR / "price_data",
        fred_api_key=fred_api_key,
        data_provider="auto",
    )
    engineer = FeatureEngineer()
    regime_detector = RegimeDetector()
    lstm_forecaster = LSTMForecaster()
    formatter = OutputFormatter()

    print(f"  Fetching price data for {symbol}...", file=sys.stderr)
    price_df = fetcher.fetch_price_data(symbol)
    if price_df.empty:
        raise ValueError(f"No price data returned for {symbol}")

    print(f"  Fetching VIX data...", file=sys.stderr)
    vix_df = fetcher.fetch_vix_data()
    vix_prices = vix_df["close"].values if not vix_df.empty else []

    # Align VIX to same length as price data
    vix_arr = np.array(vix_prices, dtype=float)

    # Macro data (optional)
    print(f"  Loading macro data...", file=sys.stderr)
    trading_index = None
    try:
        trading_index = pd.DatetimeIndex(price_df["date"].values).normalize()
    except Exception:
        pass
    macro_df = fetcher.fetch_macro_data(trading_day_index=trading_index)

    # Detect current regime
    print(f"  Detecting market regime...", file=sys.stderr)
    regime_result = regime_detector.detect(price_df, vix_arr, macro_df)

    # Build feature sequence for LSTM
    print(f"  Building feature sequence...", file=sys.stderr)
    feature_seq = engineer.build_inference_sequence(price_df, vix_arr, macro_df)

    # Run LSTM inference
    print(f"  Running LSTM inference...", file=sys.stderr)
    current_price = float(price_df["adjusted_close"].iloc[-1])
    price_date = pd.to_datetime(price_df["date"].iloc[-1]).to_pydatetime()

    lstm_result = lstm_forecaster.predict(
        feature_sequence=feature_seq,
        current_price=current_price,
        price_date=price_date,
        symbol=symbol,
    )

    # Pattern matching (optional, slow)
    pattern_analysis = None
    if include_pattern_matching:
        print(
            f"  Building pattern library (may take ~30s on first run)...",
            file=sys.stderr,
        )
        pattern_matcher = PatternMatcher(cache_dir=CACHE_DIR / "patterns")
        # Use S&P 500 as the pattern library source; fall back to the symbol itself
        try:
            lib_df = fetcher.fetch_price_data("^GSPC")
        except Exception:
            lib_df = price_df
        pattern_matcher.build_library(lib_df, regime_result.market_regime)
        pattern_analysis = pattern_matcher.analyze(
            price_df["adjusted_close"].values,
            regime_result.market_regime,
        )

    # If pattern matching was skipped, build a minimal placeholder
    if pattern_analysis is None:
        from forecaster.pattern_matcher import (
            PatternAnalysisResult,
            ScenarioDistribution,
            ScenarioPercentiles,
            ConfidenceMetrics,
        )

        pattern_analysis = PatternAnalysisResult(
            top_matches=[],
            scenario_distribution=ScenarioDistribution(
                percentiles=ScenarioPercentiles(
                    p10=-2.0, p25=-1.0, p50=0.0, p75=1.0, p90=2.0
                )
            ),
            confidence=ConfidenceMetrics(
                match_count=0,
                average_similarity=0.0,
                regime_consistency=0.0,
                overall_confidence=0.0,
            ),
            analysis_date=datetime.now(),
        )

    # Format as JSON dict (not string) so Claude can read it
    json_str = formatter.to_json(
        symbol=symbol,
        forecast=lstm_result,
        pattern_analysis=pattern_analysis,
        market_regime=regime_result.market_regime,
        macro_context=regime_result.macro_context,
    )
    return json.loads(json_str)


# =============================================================================
# Managed Agent lifecycle
# =============================================================================


def load_agent_state() -> dict:
    if AGENT_STATE_FILE.exists():
        try:
            with open(AGENT_STATE_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_agent_state(state: dict) -> None:
    try:
        with open(AGENT_STATE_FILE, "w") as f:
            json.dump(state, f, indent=2)
    except Exception:
        pass


def get_or_create_agent(client: anthropic.Anthropic, state: dict) -> str:
    """Return an existing agent ID or create a new one."""
    agent_id = os.getenv("AGENT_ID") or state.get("agent_id")
    if agent_id:
        try:
            agent = client.beta.agents.retrieve(agent_id)
            if not agent.archived_at:
                print(f"Using existing agent: {agent_id}", file=sys.stderr)
                return agent_id
        except Exception:
            print("Existing agent not found; creating new agent.", file=sys.stderr)

    print("Creating Managed Agent...", file=sys.stderr)
    agent = client.beta.agents.create(
        name=AGENT_NAME,
        model=MODEL_ID,
        system=SYSTEM_PROMPT,
        tools=[
            {"type": "agent_toolset_20260401"},
            ANALYZE_STOCK_TOOL,
        ],
    )
    print(f"Created agent: {agent.id} (version {agent.version})", file=sys.stderr)
    state["agent_id"] = agent.id
    state["agent_version"] = agent.version
    save_agent_state(state)
    return agent.id


def get_or_create_environment(client: anthropic.Anthropic, state: dict) -> str:
    """Return an existing environment ID or create a new one."""
    env_id = os.getenv("ENVIRONMENT_ID") or state.get("environment_id")
    if env_id:
        try:
            env = client.beta.environments.retrieve(env_id)
            if not getattr(env, "archived_at", None):
                print(f"Using existing environment: {env_id}", file=sys.stderr)
                return env_id
        except Exception:
            print(
                "Existing environment not found; creating new environment.",
                file=sys.stderr,
            )

    print("Creating environment...", file=sys.stderr)
    env = client.beta.environments.create(
        name="sell-in-may-env",
        config={"type": "cloud", "networking": {"type": "unrestricted"}},
    )
    print(f"Created environment: {env.id}", file=sys.stderr)
    state["environment_id"] = env.id
    save_agent_state(state)
    return env.id


# =============================================================================
# Session runner
# =============================================================================


def run_session(
    client: anthropic.Anthropic,
    agent_id: str,
    environment_id: str,
    user_message: str,
    fred_api_key: Optional[str],
    output_json: bool,
) -> None:
    """
    Create a session, send the user message, handle tool calls locally,
    and stream the agent response.
    """
    print("Starting session...", file=sys.stderr)
    session = client.beta.sessions.create(
        agent=agent_id,
        environment_id=environment_id,
        title=f"Analysis session {datetime.now().isoformat()}",
    )
    print(f"Session: {session.id}", file=sys.stderr)

    # Open stream, then send message
    with client.beta.sessions.events.stream(session.id) as stream:
        client.beta.sessions.events.send(
            session.id,
            events=[
                {
                    "type": "user.message",
                    "content": [{"type": "text", "text": user_message}],
                }
            ],
        )

        pending_tool_results = (
            0  # track outstanding tool calls awaiting Claude's response
        )
        received_agent_message = False

        for event in stream:
            etype = event.type

            if etype == "agent.message":
                # Print text content
                received_agent_message = True
                for block in event.content:
                    text = getattr(block, "text", None)
                    if text:
                        print(text, end="", flush=True)

            elif etype == "agent.custom_tool_use":
                # Custom tools (e.g. analyze_stock) — we execute locally
                tool_name = getattr(event, "name", "")
                custom_tool_use_id = getattr(event, "id", None)
                tool_input = getattr(event, "input", {}) or {}

                if tool_name == "analyze_stock":
                    symbol = tool_input.get("symbol", "")
                    include_pm = tool_input.get("include_pattern_matching", True)
                    print(f"\n[Running analyze_stock for {symbol}]", file=sys.stderr)
                    try:
                        result = run_analysis(symbol, include_pm, fred_api_key)
                        tool_result_content = json.dumps(result)
                        tool_result_is_error = False
                    except Exception as e:
                        tool_result_content = f"Error running analysis: {e}"
                        tool_result_is_error = True

                    pending_tool_results += 1
                    # Return tool result to the agent using the correct event type
                    client.beta.sessions.events.send(
                        session.id,
                        events=[
                            {
                                "type": "user.custom_tool_result",
                                "custom_tool_use_id": custom_tool_use_id,
                                "content": [
                                    {"type": "text", "text": tool_result_content}
                                ],
                                "is_error": tool_result_is_error,
                            }
                        ],
                    )
                else:
                    print(f"\n[Custom tool called: {tool_name}]", file=sys.stderr)

            elif etype == "agent.tool_use":
                # Built-in toolset tools (bash, web_fetch, etc.) — executed by the cloud
                tool_name = getattr(event, "name", "")
                print(f"\n[Using tool: {tool_name}]", file=sys.stderr)

            elif etype == "session.status_idle":
                # Only finish if Claude has responded after all tool results were sent.
                # The first idle fires when the agent issues the tool call; we must wait
                # for Claude to process the tool result and emit its agent.message before
                # treating the session as done.
                if pending_tool_results > 0 and not received_agent_message:
                    # Claude is still processing the tool result — keep streaming
                    continue
                print("\n", file=sys.stderr)
                print("Analysis complete.", file=sys.stderr)
                break

            elif etype == "session.status_error":
                error_msg = getattr(event, "error", "Unknown error")
                print(f"\nSession error: {error_msg}", file=sys.stderr)
                sys.exit(1)


# =============================================================================
# CLI interface
# =============================================================================


def build_user_message(symbol: str, args: argparse.Namespace) -> str:
    """
    Construct the user message to send to the agent, mirroring the Swift CLI options.
    """
    parts = [f"Analyse {symbol}"]

    if args.stats and not args.ai_analysis:
        parts.append(
            "Provide a detailed stats-only analysis: market regime, "
            "LSTM forecast (5d/10d/20d), scenario distribution, and top pattern matches. "
            "Do NOT include an AI narrative — return just the quantitative data. "
            "Call analyze_stock, then summarise the key numbers in plain text."
        )
    elif args.ai_analysis:
        parts.append(
            "Provide a complete AI analysis: call analyze_stock to get the "
            "quantitative data, then write a clear narrative explanation of the forecast."
        )
        if args.count:
            parts.append(
                f"Keep the explanation to {args.count} characters or fewer "
                f"(suitable for Bluesky)."
            )
    else:
        # Default: both stats and AI analysis
        parts.append(
            "Provide a complete analysis including the quantitative stats and "
            "a clear AI narrative explanation."
        )
        if args.count:
            parts.append(f"Keep the explanation to {args.count} characters or fewer.")

    if args.json:
        parts.append(
            "After writing the explanation, also output the raw JSON analysis "
            "data exactly as returned by analyze_stock."
        )

    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sell-in-May Stock Analysis Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python agent.py AAPL
  python agent.py ^GSPC --stats --json
  python agent.py MSFT --ai-analysis --count 400
  python agent.py NVDA --stats --ai-analysis --json

Environment variables:
  ANTHROPIC_API_KEY  (required)
  FRED_API_KEY       (optional, enables macro features)
  AGENT_ID           (optional, reuse existing agent)
  ENVIRONMENT_ID     (optional, reuse existing environment)
        """,
    )
    parser.add_argument("symbol", help="Stock ticker symbol (e.g. AAPL, ^GSPC)")
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Run LSTM forecast + regime detection + pattern matching",
    )
    parser.add_argument(
        "--ai-analysis",
        action="store_true",
        help="Run stats and generate AI narrative (default when no flags)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Include raw JSON in output"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Maximum character count for AI explanation",
    )
    args = parser.parse_args()

    # Default: run ai-analysis when no flags given
    if not args.stats and not args.ai_analysis:
        args.ai_analysis = True

    cfg = load_config()

    api_key = os.getenv("ANTHROPIC_API_KEY") or cfg.get("anthropicApiKey")
    if not api_key:
        print(
            "Error: ANTHROPIC_API_KEY not set.\n"
            "  Option 1: export ANTHROPIC_API_KEY=sk-ant-...\n"
            "  Option 2: add 'anthropicApiKey: sk-ant-...' to sell-in-may-agent/config.yml\n"
            "  Option 3: add ANTHROPIC_API_KEY=... to sell-in-may-agent/.env",
            file=sys.stderr,
        )
        sys.exit(1)

    # FRED API key: env var > config.yml > None (macro features disabled)
    fred_api_key = os.getenv("FRED_API_KEY") or cfg.get("fredAPIKey")

    client = anthropic.Anthropic(api_key=api_key)

    # Load / create agent & environment (reuse across runs)
    state = load_agent_state()
    agent_id = get_or_create_agent(client, state)
    environment_id = get_or_create_environment(client, state)

    # Build user message
    user_message = build_user_message(args.symbol, args)
    print(f"\nAnalysing {args.symbol}...\n", file=sys.stderr)

    # Run the session
    run_session(
        client=client,
        agent_id=agent_id,
        environment_id=environment_id,
        user_message=user_message,
        fred_api_key=fred_api_key,
        output_json=args.json,
    )


if __name__ == "__main__":
    main()
