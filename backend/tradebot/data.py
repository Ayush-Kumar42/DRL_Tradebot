"""Loading the market dataset and slicing backtest windows."""

from functools import lru_cache

import pandas as pd

from . import config


@lru_cache(maxsize=4)
def load_market_data(path=None) -> pd.DataFrame:
    """Read the multi-coin OHLCV file once and add all technical indicators.

    The result is cached per path, so the slow indicator step runs once per
    process rather than once per request. Treat the returned frame as read-only.

    Indicators are computed over the whole multi-coin file, before it is
    filtered by coin. That is how the production model's training data was
    built, so it is kept here for consistency (see README, "Known limitations").
    """
    from .indicators import TechnicalIndicators

    df = TechnicalIndicators().calculate_from_csv(path or config.DATA_FILE)
    return df.dropna()


def backtest_window(df: pd.DataFrame, coin: str, start, end) -> pd.DataFrame:
    """Rows for one coin between ``start`` and ``end`` (inclusive), re-indexed from 0."""
    rows = df[df["cryptocoin"] == coin]
    times = pd.to_datetime(rows["Open Time"])
    window = rows[(times >= pd.to_datetime(start)) & (times <= pd.to_datetime(end))].copy()
    window["Open Time"] = pd.to_datetime(window["Open Time"])
    return window.reset_index(drop=True)


def coin_time_range(coin: str, path=None):
    """(first timestamp, last timestamp, row count) for ``coin``, or None if absent."""
    df = _raw(path or config.DATA_FILE)
    times = pd.to_datetime(df.loc[df["cryptocoin"] == coin, "Open Time"])
    if times.empty:
        return None
    return times.min(), times.max(), len(times)


@lru_cache(maxsize=4)
def _raw(path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["cryptocoin", "Open Time"])
