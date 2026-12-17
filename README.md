# Tradebot: crypto trading with deep reinforcement learning

An end-to-end research project that:

1. **picks a coherent group of crypto pairs** with Hierarchical Equal Risk Contribution (HERC) clustering,
2. **trains a PPO agent** (stable-baselines3) in a custom, regime-switching Gymnasium environment
   that decides *which technical indicators to trust* and *how much to trade*,
3. **serves backtests** through a Flask API that streams progress to a React website, and
4. **collects live Binance data** for paper trading.

![Architecture](docs/diagrams/architecture.png)

> ⚠️ **Research code, not financial advice.** Nothing here places real orders; the live
> notebook only paper-trades.

---

## Contents

- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
  - [1. Asset selection (HERC)](#1-asset-selection-herc)
  - [2. Features](#2-features)
  - [3. The trading environment](#3-the-trading-environment)
  - [4. Training](#4-training)
  - [5. Backtesting API](#5-backtesting-api)
  - [6. Environment service (optional, remote)](#6-environment-service-optional-remote)
  - [7. Website](#7-website)
  - [8. Live data and paper trading](#8-live-data-and-paper-trading)
- [Configuration](#configuration)
- [Outputs](#outputs)
- [Deployment](#deployment)
- [Known limitations](#known-limitations)
- [Project history](#project-history)

---

## Repository layout

```
tradebot/
├── backend/
│   ├── tradebot/                 # shared Python package (used by API, scripts and notebooks)
│   │   ├── config.py             #   paths, feature lists, env-var settings, .env loader
│   │   ├── indicators.py         #   technical-indicator feature engineering
│   │   ├── env.py                #   TradingEnv: the Gymnasium environment
│   │   ├── data.py               #   cached dataset loading + backtest windows
│   │   ├── analyzer.py           #   trade extraction, metrics, CSV/TXT reports
│   │   └── sessions.py           #   run TradingEnv locally or via the env service
│   ├── app.py                    # Flask API for the website (port 5000)
│   ├── env_service.py            # FastAPI service hosting TradingEnv over HTTP (port 8000)
│   ├── compare_strategies.py     # CLI: PPO vs random actions vs buy & hold
│   ├── requirements.txt          # API + scripts
│   ├── requirements-env-service.txt
│   └── Dockerfile                # container for env_service.py
├── frontend/                     # React + Vite + Tailwind website
├── notebooks/
│   ├── 01_asset_selection_herc.ipynb
│   ├── 02_train_ppo.ipynb
│   ├── 03_live_trading.ipynb
│   ├── experiments/ppo_env_v2.ipynb
│   └── requirements.txt          # extra packages for the notebooks
├── models/
│   └── ppo_trading_bot_enhanced.zip   # production PPO model (tracked)
├── data/                         # datasets (git-ignored; see data/README.md)
├── results/                      # generated reports (git-ignored)
├── scripts/parse_herc_folds.py   # summarise the HERC walk-forward log
├── docs/                         # diagrams, figures, frontend design spec
├── render.yaml                   # Render blueprint for env_service.py
└── .env.example                  # template for secrets and settings
```

---

## Quick start

**Requirements:** Python 3.10, Node.js 18+, and the dataset
`data/processed/best_cluster_similar_price.zip` (see [data/README.md](data/README.md)).

### 1. Backend

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt

cd backend
python app.py                     # Flask API on http://localhost:5000
```

The first backtest request computes indicators for the whole dataset (about a minute).
After that they are cached in memory.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev                       # opens http://localhost:3000
```

Open **Backtest** in the navigation, pick a coin and a date range, and press **Run Backtest**.
Progress streams in live, and the trade log and metrics report are written to `results/backtests/`.

### 3. Command-line comparison

```bash
cd backend
python compare_strategies.py --coin XRPJPY --start "2025-06-01" --end "2025-07-31 23:59:59"
```

### 4. Notebooks

```bash
pip install -r notebooks/requirements.txt
jupyter lab notebooks/
```

---

## How it works

```mermaid
flowchart LR
    A[merged_crypto_data.csv<br/>30 pairs, 15-min bars] -->|01 HERC clustering| B[best_cluster_data.csv<br/>19 coins]
    B -->|price-outlier removal*| C[best_cluster_no_price_outliers.csv<br/>11 coins]
    B -->|price-similarity filter| D[best_cluster_similar_price.zip<br/>4 coins]
    C -->|02 indicators + PPO training| M[(ppo_trading_bot_enhanced.zip)]
    D --> API[Flask API<br/>backend/app.py]
    M --> API
    API -->|Server-Sent Events| W[React website]
    L[Binance live klines] -->|03 collector| P[Paper trading]
    M --> P
```
<sub>* the step that produced `best_cluster_no_price_outliers.csv` is not in the repository; see [Known limitations](#known-limitations).</sub>

### 1. Asset selection (HERC)

`notebooks/01_asset_selection_herc.ipynb` starts from 30 JPY/TRY pairs
([full list](docs/figures/coin_universe.png)) and uses **skfolio**:

- **Walk-forward clustering** (train 252 / test 60 observations) with Pearson distance and
  Ward linkage. For every fold it logs the clusters, the HERC weights, the in-sample CVaR and
  the Sharpe ratio. `scripts/parse_herc_folds.py` turns that log into `results/herc/fold_summary.csv`.
- **Tightest cluster:** clusters with more than two coins are ranked by mean intra-cluster
  distance. The winner (19 coins) becomes `best_cluster_data.csv`.
- **Price-similarity filter:** keeps coins whose median price is within 10x of the cluster
  median, giving 4 coins (ADAJPY, AVAXTRY, LINKJPY, XRPJPY) → `best_cluster_similar_price.zip`,
  the dataset the API backtests on.
- **Gap statistic:** estimates how many clusters the return structure supports, against
  references with independently shuffled returns.
- **Configuration search:** 3 distances × 3 risk measures × 4 linkages = 36 HERC variants plus
  an equal-weighted baseline, ranked by out-of-sample Sharpe, with a paired t-test against the
  baseline. The chosen configuration (**Spearman + Ward + CDaR**) is used for the final asset ranking.

| Configuration search | Asset ranking |
|---|---|
| ![](docs/figures/herc_all_combinations_comparison.png) | ![](docs/figures/best_assets_analysis.png) |

### 2. Features

`backend/tradebot/indicators.py` (`TechnicalIndicators`) adds two families of columns to OHLCV data:

| Kind | Indicators | Columns |
|---|---|---|
| **Signal indicators** | RSI, MACD, MA (20/50), Heikin-Ashi, Stochastic, Bollinger Bands, CCI, OBV | `X_signal` ∈ {+1 entry, −1 exit, 0}, `X_strength` ∈ [0, 1] |
| **Continuous features** | RSI, CMF, VWAP, ATR, volatility, Parkinson volatility, price action, distance from 20-bar high/low | raw values |

The signals are split into two **regime families** (`backend/tradebot/config.py`):

- **Trend:** `HA_signal`, `MACD_signal`, `MA_signal`, `OBV_signal`
- **Mean reversion:** `RSI_signal`, `STOCH_signal`, `BBANDS_signal`, `CCI_signal`

### 3. The trading environment

`backend/tradebot/env.py` (`TradingEnv`) is a long-only, single-asset Gymnasium environment.

**Observation** (22 values): 13 continuous features (the indicators above plus taker volumes,
trade count and quote volume), the bar's OHLCV, and the 4 signals of one regime family.

**Action** (5 values in [0, 1]):

| Index | Meaning |
|---|---|
| 0–3 | weight of each indicator in the active regime family; only weights > 0.5 count |
| 4 | volume fraction: share of affordable units to buy, or of held units to sell |

**Each step:**

1. **Trailing stops:** every open long is closed if the price falls 5 % below its highest price
   since entry. If any stop fires, that is the step's whole outcome.
2. **Regime detection:** the Hurst exponent of all closes so far (minimum 100). H > 0.5 means
   *trending*, otherwise *mean-reverting*.
3. **Decision:** net signal = Σ (weight × signal) over the switched-on indicators.
   Above +0.3 means **buy**, below −0.3 means **sell**, anything else means hold.
4. **Execution:** buys spend `volume_fraction` × affordable units. Sells close `volume_fraction`
   of held units, starting with the position with the largest |unrealised PnL|, then older
   orders. Shorting is disabled.
5. **Reward:** realised PnL of the positions closed this step. At the end of the episode
   everything still open is closed at the last close price.

`info` returns `portfolio_value` (cash + open positions at the current price), `cash`,
`current_price` and `position_changes` (opened and closed positions, with PnL, holding period
and close reason: `trailing_stop`, `manual_sell` or `force_close_end`).

### 4. Training

`notebooks/02_train_ppo.ipynb`:

- data: `best_cluster_no_price_outliers.csv` (11 coins), indicators computed, NaN rows dropped;
- chronological 90 / 10 train / test split;
- `PPO("MlpPolicy")` with default hyper-parameters on `VecNormalize(DummyVecEnv(TradingEnv))`
  (normalised observations and rewards, clip ±10), starting balance 100 000, 465 632 timesteps;
- evaluation on the test period with a starting balance of 10 000, trade log, PnL scatter and
  win/loss split; PPO loss curves parsed from the training log.

The notebook evaluates the existing model by default. Set `TRAIN = True` to retrain.

![Reward per trade on the test period](docs/figures/reward_per_trade.png)

### 5. Backtesting API

`backend/app.py` (Flask, port 5000):

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/health` | none | status, env backend, remote status |
| GET | `/api/cryptocurrencies` | none | `{"cryptocurrencies": [...]}` |
| POST | `/api/timerange` | `{"crypto"}` | first/last timestamp and row count |
| POST | `/api/backtest/stream` | `{"crypto", "start_time", "end_time"}` | `text/event-stream` |

The stream sends `data: {json}` events:

| `type` | Fields |
|---|---|
| `info` | `message` |
| `init` | `total_steps` |
| `step` | `step`, `total_steps`, `portfolio_value`, `pnl`, `initial_balance`, `timestamp`, `reward` (every 10 steps) |
| `complete` | `results`: final balance, total PnL / return, reward, trade count, win rate, max drawdown, paths of the saved reports |
| `error` | `message`, `trace` |

```bash
curl -N -X POST localhost:5000/api/backtest/stream -H "Content-Type: application/json" \
     -d '{"crypto":"XRPJPY","start_time":"2024-05-01 00:00:00","end_time":"2024-05-07 00:00:00"}'
```

The backtest uses the **stochastic** policy (`deterministic=False`), so repeated runs differ slightly.

### 6. Environment service (optional, remote)

`backend/env_service.py` (FastAPI) hosts `TradingEnv` instances over HTTP, so the environment
can run on another machine (for example on Render's free tier) while the model runs in the API:

```bash
cd backend
uvicorn env_service:app --port 8000
# in another shell
TRADEBOT_ENV_BACKEND=remote TRADING_API_URL=http://127.0.0.1:8000 python app.py
```

Endpoints: `POST /create_environment` (multipart: CSV `file` + JSON `config`), `POST /reset`,
`POST /step`, `GET /environment/{id}/info`, `GET /environment/{id}/positions`,
`GET /environments`, `DELETE /environment/{id}`, `GET /health`. If `TRADING_API_KEY` is set,
requests must send the same value in `X-API-Key`. Environments are kept in memory.

> On Windows use `127.0.0.1` rather than `localhost`. `localhost` tries IPv6 first and adds
> about 2 s to every request.

### 7. Website

`frontend/` is a React 18 + Vite + Tailwind site, originally exported from Figma Make and built
on shadcn/ui components. Only the **Backtest** page (`src/components/PortfolioPage.tsx`) talks to
the backend. The other pages (home, features, pricing, dashboard, KYC, legal) are static mock-ups.
Set `VITE_API_URL` in `frontend/.env` to point the site at another backend. The design spec is in
[docs/frontend_design_spec.md](docs/frontend_design_spec.md).

### 8. Live data and paper trading

`notebooks/03_live_trading.ipynb` runs a background thread that polls Binance every 10 s and
appends new 1-minute klines to `data/raw/<symbol>_live.csv`. Once a few hundred candles are in,
it replays the PPO agent over them in `TradingEnv` and reports the trades. **No orders are
placed.** Credentials come from `BINANCE_API_KEY` and `BINANCE_API_SECRET` (in `.env`).

---

## Configuration

Settings are environment variables. A `.env` file in the repository root is loaded automatically
(copy [.env.example](.env.example)). `.env` is git-ignored: never commit keys.

| Variable | Default | Used by |
|---|---|---|
| `TRADEBOT_ENV_BACKEND` | `local` | `app.py`: `local` runs TradingEnv in-process, `remote` uses the env service |
| `TRADING_API_URL` | `http://127.0.0.1:8000` | env service URL (remote mode) |
| `TRADING_API_KEY` | unset | shared secret between `app.py` and `env_service.py` |
| `TRADEBOT_DATA_DIR` | `data/` | data root |
| `TRADEBOT_DATA_FILE` | `data/processed/best_cluster_similar_price.zip` | backtest dataset (`.csv` or single-file `.zip`) |
| `TRADEBOT_MODEL_PATH` | `models/ppo_trading_bot_enhanced.zip` | PPO model |
| `TRADEBOT_RESULTS_DIR` | `results/` | where reports are written |
| `PORT`, `FLASK_DEBUG` | `5000`, `0` | Flask server |
| `BINANCE_API_KEY`, `BINANCE_API_SECRET` | unset | live notebook |
| `VITE_API_URL` (in `frontend/.env`) | `http://localhost:5000` | website |

Feature lists, the starting balance (10 000), the minimum window (100 bars) and the supported
coins live in `backend/tradebot/config.py`.

---

## Outputs

| Path | Written by |
|---|---|
| `results/backtests/trades_*.csv`, `trading_metrics_*.txt` | API backtests |
| `results/comparisons/strategy_comparison_*.txt`, `*_trades_*.csv` | `compare_strategies.py` |
| `results/herc/*.csv` | notebook 01, `parse_herc_folds.py` |
| `results/training/` | notebook 02 |
| `docs/figures/*.png` | notebook 01 |

Metrics (`backend/tradebot/analyzer.py`): final balance, total return, number of trades,
win rate, average win/loss, profit factor, expectancy, max drawdown (on portfolio value),
total reward, and a count of close reasons.

---

## Deployment

- **Env service on Render:** `render.yaml` is a blueprint (`rootDir: backend`, start command
  `uvicorn env_service:app`). Set `TRADING_API_KEY` in the Render dashboard and the same value
  for the API.
- **Docker:** `docker build -t trading-env backend/ && docker run -p 8000:8000 trading-env`.
- **Frontend:** `npm run build` writes a static bundle to `frontend/build/`.

---

## Known limitations

These come from how the original model was trained. They are kept on purpose so the existing
model stays valid, and each one is marked in the code.

- **Observation always uses the mean-reversion signals.** `get_observation()` compares the regime
  with `"trending"`, but receives `"Trending"`. The trading logic itself does switch regimes.
  The model was trained this way. Fixing it means retraining.
- **VecNormalize statistics were not saved.** Training normalised observations, but the API feeds
  raw observations to the model. Notebook 02 now saves the statistics
  (`models/ppo_trading_bot_vecnormalize.pkl`) for future models. Load them at inference if you retrain.
- **Indicators span coin boundaries.** Indicators are computed over the multi-coin file before
  filtering by coin, so rolling windows and VWAP mix coins at the boundaries. Training did the
  same, so the API matches it.
- **Train/test coins differ.** The model was trained on 11 coins; the backtest set has 4, three
  of which (ADAJPY, LINKJPY, XRPJPY) were never seen in training.
- **Missing preprocessing step.** The script that produced `best_cluster_no_price_outliers.csv`
  was never committed (see `data/README.md`).
- **Feature drift (minor).** The original training notebook left NaN in `CMF` and `PRICE_ACTION`
  (dropping those rows); the shared module fills 0, and uses slightly different `*_strength`
  formulas. Every column the model observes is identical wherever training had a value, and
  `*_strength` is not observed. Notebook 02 now uses the shared module, so retraining removes
  this difference.
- **Costs.** No fees, spread or slippage are modelled. Hurst is recomputed every step (O(n²)),
  so long backtests are slow.
- **Retraining** - Many improvements have been made since the best trained model, but training requires an immense amount of time for loss to plateau, and is too expensive to be carried out under the scope of this project.

---

## Project history

The repository was restructured in December 2026. The pre-cleanup tree is not published, because it
contained credentials and data files over 100 MB; it is kept in the author's local repository.
Earlier commits in this repository hold a separate iteration of the project (`src/`: Optuna
hyper-parameter search, normalised reward, unit tests), which this version replaced.

- **Prototype v1 (Apr–Jun 2025):** stock data (AAPL via yfinance/Alpaca), an A2C agent and a
  VaR-based environment (`testing/`, [flow chart](docs/diagrams/prototype_flow.png)).
- **Prototype v2 (Jul 2025):** Indian equities (RELIANCE, GRSE via Groww), A2C/PPO
  (`Live_markets/test1-3.ipynb`).
- **Current (Aug–Nov 2025):** crypto + HERC + regime-switching PPO, the Flask/FastAPI backend and
  the website. Earlier API iterations (`app.py`–`app4.py`), duplicate notebooks and two duplicate
  copies of the website were merged or removed during the cleanup.
- `backend/` used to be a separate git repository; its files are now tracked here directly.
