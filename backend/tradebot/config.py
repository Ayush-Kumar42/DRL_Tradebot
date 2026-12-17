"""Single source of truth for paths, feature lists and runtime settings.

Every value that depends on the machine can be overridden with an environment
variable. A ``.env`` file in the repository root, if there is one, is loaded
automatically.
"""

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


def _load_dotenv(path: Path) -> None:
    """Minimal ``KEY=VALUE`` loader; never overrides variables already set."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv(REPO_ROOT / ".env")


def _path(var: str, default: Path) -> Path:
    return Path(os.getenv(var, default)).expanduser()


# --- Files ------------------------------------------------------------------
DATA_DIR = _path("TRADEBOT_DATA_DIR", REPO_ROOT / "data")
DATA_FILE = _path("TRADEBOT_DATA_FILE", DATA_DIR / "processed" / "best_cluster_similar_price.zip")
MODEL_PATH = _path("TRADEBOT_MODEL_PATH", REPO_ROOT / "models" / "ppo_trading_bot_enhanced.zip")
RESULTS_DIR = _path("TRADEBOT_RESULTS_DIR", REPO_ROOT / "results")

# --- Flask API --------------------------------------------------------------
# "local": step TradingEnv in-process. "remote": step it on env_service.py.
ENV_BACKEND = os.getenv("TRADEBOT_ENV_BACKEND", "local").lower()
ENV_SERVICE_URL = os.getenv("TRADING_API_URL", "http://127.0.0.1:8000")
ENV_SERVICE_API_KEY = os.getenv("TRADING_API_KEY") or None

# --- Backtest defaults --------------------------------------------------------
INITIAL_BALANCE = 10_000
MIN_ROWS = 100                     # TradingEnv needs >= 100 rows for the Hurst exponent
STREAM_EVERY = 10                  # send a progress event every N steps
SUPPORTED_COINS = ["XRPJPY", "LINKJPY", "AVAXTRY", "ADAJPY"]

# --- Model inputs (must match what the PPO model was trained with) -----------
T_INDICATORS = ["HA_signal", "MACD_signal", "MA_signal", "OBV_signal"]          # trend regime
MR_INDICATORS = ["RSI_signal", "STOCH_signal", "BBANDS_signal", "CCI_signal"]   # mean-reversion regime
CONTINUOUS_FEATURES = [
    "RSI", "CMF", "VWAP", "ATR", "VOLATILITY",
    "PARKINSON", "dist_from_high", "dist_from_low", "PRICE_ACTION",
    "Taker Buy Quote", "Taker Buy Base", "Number of Trades", "Quote Asset Volume",
]
