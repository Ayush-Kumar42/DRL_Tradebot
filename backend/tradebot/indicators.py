"""Technical-indicator feature engineering.

For each *signal indicator* the output gets three columns:

* ``<NAME>_signal``: +1 entry, -1 exit, 0 nothing (the environment trades on these);
* ``<NAME>_strength``: signal confidence in ``[0, 1]``;
* plus any raw value the indicator exposes (e.g. ``RSI``).

*Continuous indicators* (CMF, VWAP, ATR, ...) are added as plain feature columns.

Usage::

    from tradebot.indicators import TechnicalIndicators
    df = TechnicalIndicators().calculate_from_csv("data.csv")   # or .calculate_from_dataframe(df)
"""

import numpy as np
import pandas as pd
import vectorbt as vbt

SIGNAL_INDICATORS = ["RSI", "MACD", "MA", "HA", "STOCH", "BBANDS", "CCI", "OBV"]
CONTINUOUS_INDICATORS = ["CMF", "VWAP", "ATR", "VOLATILITY", "PARKINSON", "PRICE_ACTION"]
_INTERMEDIATE_COLUMNS = ["HA_Close", "HA_Open", "HA_High", "HA_Low",
                         "MA_short", "MA_long", "%K", "%D", "BB_lower", "BB_upper", "BB_std"]


class TechnicalIndicators:
    signal_indicators = SIGNAL_INDICATORS
    continuous_indicators = CONTINUOUS_INDICATORS

    def calculate_from_csv(self, csv_file) -> pd.DataFrame:
        """Read OHLCV data (``.csv`` or a ``.zip`` holding one CSV) and add indicators."""
        df = pd.read_csv(csv_file)
        if "Open Time" in df.columns:
            df["Open Time"] = pd.to_datetime(df["Open Time"])
        elif "Datetime" in df.columns:
            df["Open Time"] = pd.to_datetime(df["Datetime"])
        return self.calculate_from_dataframe(df)

    def calculate_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` (needs Open/High/Low/Close/Volume) with indicators added."""
        df = df.reset_index(drop=True)
        for name in SIGNAL_INDICATORS:
            df[f"{name}_strength"] = 0.0

        for calc in (self._calc_RSI, self._calc_MACD, self._calc_MA, self._calc_HA,
                     self._calc_OBV, self._calc_STOCH, self._calc_BBANDS, self._calc_CCI,
                     self._calc_CMF, self._calc_VWAP, self._calc_ATR, self._calc_VOLATILITY,
                     self._calc_PARKINSON, self._calc_PRICE_ACTION):
            calc(df)

        df.drop(columns=_INTERMEDIATE_COLUMNS, errors="ignore", inplace=True)
        self._create_signal_columns(df)
        df.drop(columns=[f"{n}_{s}" for n in SIGNAL_INDICATORS for s in ("entries", "exits")],
                errors="ignore", inplace=True)

        for name in SIGNAL_INDICATORS:
            df[f"{name}_strength"] = df[f"{name}_strength"].clip(0, 1).fillna(0)
        return df

    # ----------------------------------------------------------- signal indicators
    @staticmethod
    def _calc_RSI(df):
        df["RSI"] = vbt.RSI.run(df["Close"], window=14).rsi
        df["RSI_entries"] = df["RSI"] < 30
        df["RSI_exits"] = df["RSI"] > 70
        df.loc[df["RSI_entries"], "RSI_strength"] = ((30 - df["RSI"]) / 30).clip(0, 1)
        df.loc[df["RSI_exits"], "RSI_strength"] = ((df["RSI"] - 70) / 30).clip(0, 1)

    @staticmethod
    def _calc_MACD(df):
        macd = vbt.MACD.run(df["Close"], fast_window=12, slow_window=26, signal_window=9)
        df["MACD_entries"] = macd.macd_crossed_above(macd.signal)
        df["MACD_exits"] = macd.macd_crossed_below(macd.signal)
        diff = (macd.macd - macd.signal).abs()
        span = diff.max() - diff.min()
        norm = ((diff - diff.min()) / span).clip(0, 1) if span > 0 else pd.Series(0.0, index=df.index)
        mask = df["MACD_entries"] | df["MACD_exits"]
        df.loc[mask, "MACD_strength"] = norm[mask]

    @staticmethod
    def _calc_MA(df):
        short = vbt.MA.run(df["Close"], window=20).ma
        long_ = vbt.MA.run(df["Close"], window=50).ma
        df["MA_short"], df["MA_long"] = short, long_
        df["MA_entries"] = short > long_
        df["MA_exits"] = short < long_
        diff = (short - long_).abs()
        diff_max = diff.max() if diff.max() != 0 else 1
        changed = ((df["MA_entries"] != df["MA_entries"].shift(1))
                   | (df["MA_exits"] != df["MA_exits"].shift(1)))
        df.loc[changed, "MA_strength"] = (diff / diff_max).clip(0, 1)

    @staticmethod
    def _calc_HA(df):
        """Heikin-Ashi candles; entry on a flat-bottom green bar, exit on a flat-top red bar."""
        ha_close = ((df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4).to_numpy()
        ha_open = df["Open"].to_numpy(dtype=float).copy()
        for i in range(1, len(ha_open)):
            ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2
        df["HA_Close"], df["HA_Open"] = ha_close, ha_open
        df["HA_High"] = df[["High", "HA_Open", "HA_Close"]].max(axis=1)
        df["HA_Low"] = df[["Low", "HA_Open", "HA_Close"]].min(axis=1)

        green_flat_bottom = (df["HA_Close"] > df["HA_Open"]) & (df["HA_Low"] == df["HA_Open"])
        red_flat_top = (df["HA_Close"] < df["HA_Open"]) & (df["HA_High"] == df["HA_Open"])
        df["HA_entries"], df["HA_exits"] = green_flat_bottom, red_flat_top

        body = (df["HA_Close"] - df["HA_Open"]).abs()
        strength = (body / (df["HA_High"] - df["HA_Low"]).replace(0, np.nan)).fillna(0).clip(0, 1)
        mask = green_flat_bottom | red_flat_top
        df.loc[mask, "HA_strength"] = strength[mask]

    @staticmethod
    def _calc_OBV(df):
        obv_diff = vbt.OBV.run(df["Close"], df["Volume"]).obv.diff()
        df["OBV_entries"] = obv_diff > 0
        df["OBV_exits"] = obv_diff < 0
        magnitude = obv_diff.abs()
        norm = (magnitude / magnitude.max()).clip(0, 1) if magnitude.max() > 0 else pd.Series(0.0, index=df.index)
        mask = df["OBV_entries"] | df["OBV_exits"]
        df.loc[mask, "OBV_strength"] = norm[mask]

    @staticmethod
    def _calc_STOCH(df):
        stoch = vbt.STOCH.run(df["High"], df["Low"], df["Close"])
        df["%K"], df["%D"] = stoch.percent_k, stoch.percent_d
        df["STOCH_entries"] = df["%K"] > df["%D"]
        df["STOCH_exits"] = df["%K"] < df["%D"]
        strength = ((df["%K"] - df["%D"]).abs() / 100).clip(0, 1)
        changed = ((df["STOCH_entries"] != df["STOCH_entries"].shift(1))
                   | (df["STOCH_exits"] != df["STOCH_exits"].shift(1)))
        df.loc[changed, "STOCH_strength"] = strength[changed]

    @staticmethod
    def _calc_BBANDS(df):
        bb = vbt.BBANDS.run(df["Close"])
        df["BB_lower"], df["BB_upper"], df["BB_std"] = bb.lower, bb.upper, bb.bandwidth
        df["BBANDS_entries"] = df["Close"] < df["BB_lower"]
        df["BBANDS_exits"] = df["Close"] > df["BB_upper"]
        width = df["BB_std"].replace(0, np.nan).fillna(1)
        entry = ((df["BB_lower"] - df["Close"]) / width).clip(0, 1)
        exit_ = ((df["Close"] - df["BB_upper"]) / width).clip(0, 1)
        df.loc[df["BBANDS_entries"], "BBANDS_strength"] = entry[df["BBANDS_entries"]]
        df.loc[df["BBANDS_exits"], "BBANDS_strength"] = exit_[df["BBANDS_exits"]]

    @staticmethod
    def _calc_CCI(df, window=20, constant=0.015):
        tp = (df["High"] + df["Low"] + df["Close"]) / 3
        mean_dev = tp.rolling(window).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
        cci = (tp - tp.rolling(window).mean()) / (constant * mean_dev.replace(0, np.nan).fillna(1))
        df["CCI_entries"] = (cci < -100) | (cci > 100)
        df["CCI_exits"] = ((cci > -50) & (cci < 0)) | ((cci < 50) & (cci > 0))
        norm = (cci.clip(-300, 300) / 300 * 0.5 + 0.5).clip(0, 1)
        mask = df["CCI_entries"] | df["CCI_exits"]
        df.loc[mask, "CCI_strength"] = norm[mask]

    # ------------------------------------------------------- continuous indicators
    @staticmethod
    def _calc_CMF(df, window=20):
        mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (df["High"] - df["Low"]).replace(0, np.nan)
        df["CMF"] = ((mfm * df["Volume"]).rolling(window).sum()
                     / df["Volume"].rolling(window).sum()).clip(-1, 1).fillna(0)

    @staticmethod
    def _calc_VWAP(df):
        df["VWAP"] = (df["Close"] * df["Volume"]).cumsum() / df["Volume"].cumsum()

    @staticmethod
    def _calc_ATR(df, window=14):
        true_range = df[["High", "Close"]].max(axis=1) - df[["Low", "Close"]].min(axis=1)
        df["ATR"] = true_range.rolling(window).mean()

    @staticmethod
    def _calc_VOLATILITY(df, window=20):
        df["VOLATILITY"] = df["Close"].pct_change().rolling(window).std()

    @staticmethod
    def _calc_PARKINSON(df, window=20):
        parkinson = (1 / (4 * np.log(2))) * (np.log(df["High"] / df["Low"]) ** 2)
        df["PARKINSON"] = parkinson.rolling(window).mean()

    @staticmethod
    def _calc_PRICE_ACTION(df, window=20):
        high = df["High"].rolling(window).max()
        low = df["Low"].rolling(window).min()
        df["dist_from_high"] = (df["Close"] - high) / high
        df["dist_from_low"] = (df["Close"] - low) / low
        body = (df["Close"] - df["Open"]).abs()
        df["PRICE_ACTION"] = (body / (df["High"] - df["Low"]).replace(0, np.nan)).fillna(0).clip(0, 1)

    # ----------------------------------------------------------------- signals
    @staticmethod
    def _create_signal_columns(df):
        """+1 on entry, -1 on exit (entry wins if both fire), else 0."""
        for name in SIGNAL_INDICATORS:
            entries, exits = df[f"{name}_entries"], df[f"{name}_exits"]
            signal = pd.Series(0, index=df.index)
            signal[entries] = 1
            signal[exits & (signal != 1)] = -1
            df[f"{name}_signal"] = signal
