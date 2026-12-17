"""Regime-switching, long-only trading environment (Gymnasium API).

At every step the agent outputs a vector of ``len(T_indicators) + 1`` numbers
in ``[0, 1]``:

* the first ``N`` values are *weights* for the indicators of the active
  regime. An indicator only counts if its weight is above 0.5, and its
  ``*_signal`` value (+1 buy / -1 sell / 0 none) is scaled by that weight;
* the last value is the *volume fraction*: the share of affordable units to
  buy, or of held units to sell.

The market regime comes from the Hurst exponent of the close prices seen so far:
``H > 0.5`` means trending (use ``T_indicators``), otherwise mean-reverting (use
``MR_indicators``).

Every open position has a 5 % trailing stop. The reward is the realised profit
of the positions closed in that step, and any positions still open at the end
of the episode are closed at the last close price.
"""

import gymnasium as gym
import numpy as np
import ruptures as rpt
from gymnasium import spaces
from hurst import compute_Hc
from scipy.stats import entropy

HURST_WINDOW = 100          # minimum number of closes needed for a Hurst estimate
SIGNAL_THRESHOLD = 0.3      # |weighted net signal| needed to act
WEIGHT_THRESHOLD = 0.5      # indicator weight needed for an indicator to count
TRAILING_STOP = 0.05        # 5 % below the highest price since entry


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, df, T_indicators, MR_indicators, continuous_features, initial_balance):
        super().__init__()
        if len(T_indicators) != len(MR_indicators):
            raise ValueError("T_indicators and MR_indicators must have the same length")

        self.df = df.reset_index(drop=True)
        self.T_indicators = list(T_indicators)
        self.MR_indicators = list(MR_indicators)
        self.continuous_features = list(continuous_features)
        self.initial_balance = initial_balance

        self.current_step = 0
        self.cash = initial_balance
        self.positions = []
        self.order_counter = 0
        self.Hurst = 0.5

        # indicator weights + 1 volume fraction
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(len(self.T_indicators) + 1,), dtype=np.float32
        )
        # continuous features + OHLCV + one indicator family
        obs_dim = len(self.continuous_features) + 5 + len(self.T_indicators)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def calculate_entropy(series):
        value_counts = series.value_counts(normalize=True)
        return entropy(value_counts, base=2) if len(value_counts) > 1 else 0

    @staticmethod
    def calculate_hurst(time_series):
        H, _, _ = compute_Hc(time_series, kind="price", simplified=True)
        return H

    @staticmethod
    def detect_change_points(time_series, penalty=10):
        algo = rpt.Pelt(model="l2").fit(time_series.values.reshape(-1, 1))
        return algo.predict(pen=penalty)

    def _price(self, column="Open", step=None):
        return self.df.iloc[self.current_step if step is None else step][column]

    def get_observation(self, regime):
        row = self.df.iloc[self.current_step]
        # NOTE: callers pass "Trending" / "Mean Reverting" (capitalised), so this
        # comparison is never true and the observation always contains the
        # mean-reversion indicators. The production model was trained with this
        # behaviour; do not "fix" it without retraining.
        indicators = self.T_indicators if regime == "trending" else self.MR_indicators
        obs = np.concatenate([
            row[self.continuous_features].values,
            row[["Open", "High", "Low", "Close", "Volume"]].values,
            row[indicators].values,
        ])
        return obs.astype(np.float32)

    def calculate_volume(self):
        """Maximum whole units affordable with the current cash."""
        return int(self.cash // self._price())

    def portfolio_value(self, price):
        """Cash plus the market value of all open positions."""
        return self.cash + sum(pos["volume"] * price for pos in self.positions)

    def _closed_record(self, pos, exit_price, quantity, reason):
        pnl = (exit_price - pos["price"]) * quantity
        return {
            "id": pos["id"],
            "entry_price": pos["price"],
            "exit_price": exit_price,
            "quantity": quantity,
            "pnl": pnl,
            "pnl_percent": (exit_price - pos["price"]) / pos["price"] * 100 if pos["price"] > 0 else 0,
            "holding_period": self.current_step - pos["entry_step"],
            "close_reason": reason,
        }

    def _open_long(self, price, units, trail_pct):
        self.order_counter += 1
        position = {
            "id": self.order_counter,
            "order": self.order_counter,
            "price": price,
            "volume": units,
            "signal": 1,
            "highest_price": price,
            "trail_pct": trail_pct,
            "entry_step": self.current_step,
        }
        self.positions.append(position)
        self.cash -= price * units
        return {"id": position["id"], "entry_price": price, "quantity": units,
                "entry_step": self.current_step}

    def _info(self, price, opened, closed):
        changes = {"opened": opened, "closed": closed} if (opened or closed) else None
        return {
            "portfolio_value": self.portfolio_value(price),
            "cash": self.cash,
            "position_changes": changes,
            "current_price": price,
        }

    # ------------------------------------------------------------------ trading
    def check_trailing_stops(self, margin=TRAILING_STOP):
        """Close every long whose price fell ``margin`` below its running high."""
        price = self._price()
        closed_profit, closed = 0.0, []
        for pos in list(self.positions):
            if pos["signal"] != 1:
                continue
            pos["highest_price"] = max(pos["highest_price"], price)
            if price <= pos["highest_price"] - pos["highest_price"] * margin:
                record = self._closed_record(pos, price, pos["volume"], "trailing_stop")
                self.cash += price * pos["volume"]
                closed_profit += record["pnl"]
                closed.append(record)
                self.positions.remove(pos)
        return closed_profit, closed

    def execute_trade(self, action, regime, trail_pct=TRAILING_STOP):
        """Turn the agent's action into buys/sells. Returns (reward, opened, closed)."""
        reward, opened, closed = 0, [], []
        row = self.df.iloc[self.current_step]
        price = row["Open"]
        weights, volume_fraction = action[:-1], action[-1]
        indicators = self.T_indicators if regime == "trending" else self.MR_indicators

        # 1. weighted vote of the indicators the agent switched on
        net_signal = sum(
            weight * row[indicator]
            for indicator, weight in zip(indicators, weights)
            if weight > WEIGHT_THRESHOLD
        )
        if net_signal > SIGNAL_THRESHOLD:
            decision = 1        # buy
        elif net_signal < -SIGNAL_THRESHOLD:
            decision = -1       # sell (close longs; shorting is disabled)
        else:
            decision = 0        # hold

        # 2. long-only execution
        if not self.positions:
            units = int(np.floor(volume_fraction * self.calculate_volume()))
            if units > 0 and decision == 1:
                opened.append(self._open_long(price, units, trail_pct))
            return reward, opened, closed

        if self.positions[-1]["signal"] != 1:
            return reward, opened, closed

        if decision == -1:
            longs_held = sum(pos["volume"] for pos in self.positions if pos["signal"] == 1)
            units_to_sell = max(0, min(int(np.floor(volume_fraction * longs_held)), longs_held))
            while units_to_sell > 0:
                longs = [pos for pos in self.positions if pos["signal"] == 1]
                if not longs:
                    break
                # Sell first the position with the largest |unrealised PnL|,
                # preferring older orders on ties.
                max_order = max(pos["order"] for pos in self.positions)
                for pos in longs:
                    profit = (price - pos["price"]) * pos["volume"]
                    pos["priority"] = profit ** 2 + 10 * (max_order - pos["order"]) + 100
                candidate = max(longs, key=lambda pos: pos["priority"])

                sell_qty = min(units_to_sell, candidate["volume"])
                record = self._closed_record(candidate, price, sell_qty, "manual_sell")
                reward += record["pnl"]
                self.cash += price * sell_qty
                closed.append(record)

                candidate["volume"] -= sell_qty
                units_to_sell -= sell_qty
                if candidate["volume"] == 0:
                    self.positions.remove(candidate)

        elif decision == 1:
            units = int(np.floor(volume_fraction * self.calculate_volume()))
            if units > 0:
                opened.append(self._open_long(price, units, trail_pct))
            else:
                # An add that buys nothing still consumes an order id (original
                # behaviour; order ids feed the sell-priority calculation).
                self.order_counter += 1

        return reward, opened, closed

    def force_close_position(self):
        """Liquidate everything at the previous bar's close (end of episode)."""
        if not self.positions:
            return 0, []
        price = self._price("Close", self.current_step - 1)
        total, closed = 0.0, []
        for pos in self.positions:
            if pos["signal"] == 1:
                record = self._closed_record(pos, price, pos["volume"], "force_close_end")
                self.cash += price * pos["volume"]
                total += record["pnl"]
                closed.append(record)
        self.positions.clear()
        return total, closed

    # ------------------------------------------------------------- gym methods
    def _regime(self):
        return "Mean Reverting" if self.Hurst <= 0.5 else "Trending"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if len(self.df) < HURST_WINDOW:
            raise ValueError(f"DataFrame must have at least {HURST_WINDOW} rows for the Hurst exponent")
        self.current_step = 0
        self.positions = []
        self.cash = self.initial_balance
        self.order_counter = 0
        self.Hurst = self.calculate_hurst(self.df["Close"].iloc[:HURST_WINDOW])
        return self.get_observation(self._regime()), self._info(self._price(), [], [])

    def step(self, action):
        price = self._price()
        opened, closed = [], []

        stop_profit, stopped = self.check_trailing_stops()
        closed.extend(stopped)

        # Hurst exponent over all closes seen so far (first window until enough history)
        if self.current_step == 0:
            self.Hurst = self.calculate_hurst(self.df["Close"][:HURST_WINDOW])
        elif self.current_step >= HURST_WINDOW:
            self.Hurst = self.calculate_hurst(self.df["Close"][:self.current_step])
        regime = self._regime()

        # A triggered trailing stop consumes the step: no new trade is placed.
        if stop_profit != 0:
            obs = self.get_observation(regime)
            terminated = self.current_step >= len(self.df) - 1
            info = self._info(price, [], closed)
            self.current_step += 1
            return obs, stop_profit, terminated, False, info

        reward = 0
        indicators = self.T_indicators if regime.lower() == "trending" else self.MR_indicators
        strong = [indicators[i] for i, weight in enumerate(action[:-1]) if weight > WEIGHT_THRESHOLD]
        row = self.df.iloc[self.current_step]
        any_signal = any(row[name] != 0 for name in strong if name in self.df.columns)

        if strong and any_signal:
            reward, opened_now, closed_now = self.execute_trade(action, regime=regime.lower())
            opened.extend(opened_now)
            closed.extend(closed_now)

        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1
        if terminated and self.positions:
            close_reward, force_closed = self.force_close_position()
            reward += close_reward
            closed.extend(force_closed)

        obs = self.get_observation(regime)
        return obs, reward, terminated, False, self._info(price, opened, closed)
