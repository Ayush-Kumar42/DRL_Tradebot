# data/

Datasets are **not committed** (several are over 100 MB). Everything in this folder
except this README is git-ignored. Put the files at the paths below, or point the
code elsewhere with `TRADEBOT_DATA_DIR` / `TRADEBOT_DATA_FILE`.

All crypto data is Binance spot klines on **15-minute bars, 2024-01-01 → 2025-07-29**,
for JPY- and TRY-quoted pairs. Columns follow the Binance kline layout:

`Open Time, Open, High, Low, Close, Volume, Close Time, Quote Asset Volume,
Number of Trades, Taker Buy Base, Taker Buy Quote, Ignore, cryptocoin`

## raw/

| File | Rows | Contents | Produced by |
|---|---|---|---|
| `merged_crypto_data.csv` | 1.23 M | 30 pairs, the full universe | external download (not in repo) |
| `AVAXTRY_15m_full_history.zip`, `PEPETRY_15m_full_history.csv` | | single-pair histories | external download |
| `<symbol>_live.csv` (e.g. `xrptry_live.csv`) | | 1-minute klines collected live; `Open Time` in epoch ms | `notebooks/03_live_trading.ipynb` |

## processed/

| File | Rows | Coins | Used by | Produced by |
|---|---|---|---|---|
| `best_cluster_data.csv` | 805 k | 19 (tightest HERC cluster) | n/a | notebook 01, §2 |
| `best_cluster_similar_price.zip` | 158 k | 4: ADAJPY, AVAXTRY, LINKJPY, XRPJPY | **backend API** (default `TRADEBOT_DATA_FILE`), `compare_strategies.py` | notebook 01, §3 |
| `best_cluster_no_price_outliers.csv` | 578 k | 11 (AVAXTRY, BNBJPY, BONKTRY, BTCJPY, BTCTRY, ENATRY, ETHJPY, ETHTRY, PEPETRY, SOLTRY, XRPTRY); time column is `Datetime` | **model training** (notebook 02) | ⚠️ no script in the repo; see below |
| `best_cluster_cleaned.csv` / `.zip` | 331 k | 6 TRY pairs | n/a | ⚠️ no script in the repo |
| `cluster_assignments.csv` | | per-fold HERC cluster labels and weights | n/a | notebook 01, §6 |
| `features.csv`, `indicators.csv` | | cached indicator outputs from earlier runs | n/a | older notebook versions |

⚠️ `best_cluster_no_price_outliers.csv` and `best_cluster_cleaned.csv` are subsets of
`best_cluster_data.csv` with price outliers removed. The step that produced them was
never committed, so keep these files: they cannot be regenerated from the repository.

## legacy/

Data from the earlier prototypes (US equities such as QQQ/AAPL, Indian equities such
as RELIANCE/GRSE, intermediate CSVs). Nothing in the current code reads it.
