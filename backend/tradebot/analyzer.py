"""Collects per-step backtest output and turns it into trades, metrics and reports."""

from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

TRADE_COLUMNS = ["trade_number", "timestamp", "step", "entry_price", "exit_price", "quantity",
                 "pnl", "pnl_percent", "win_loss", "holding_period", "close_reason", "portfolio_value"]
_ROUNDING = {"entry_price": 4, "exit_price": 4, "quantity": 6, "pnl": 2, "pnl_percent": 2,
             "portfolio_value": 2}


class TradingAnalyzer:
    """Feed it every ``env.step`` result via :meth:`record_step`, then call :meth:`calculate_metrics`."""

    def __init__(self, initial_balance=10_000):
        self.initial_balance = initial_balance
        self.history = []

    def record_step(self, step, timestamp, info, reward, action=None):
        self.history.append({"step": step, "timestamp": timestamp, "info": info or {},
                             "reward": float(reward), "action": action})

    # ------------------------------------------------------------------ trades
    def trades(self):
        """Every closed position, in the order it was closed."""
        trades = []
        for record in self.history:
            changes = record["info"].get("position_changes") or {}
            for closed in changes.get("closed") or []:
                trades.append({
                    "timestamp": record["timestamp"],
                    "step": record["step"],
                    "entry_price": closed.get("entry_price", 0),
                    "exit_price": closed.get("exit_price", 0),
                    "quantity": closed.get("quantity", 0),
                    "pnl": closed.get("pnl", 0),
                    "pnl_percent": closed.get("pnl_percent", 0),
                    "holding_period": closed.get("holding_period", 0),
                    "close_reason": closed.get("close_reason", "unknown"),
                    "portfolio_value": record["info"].get("portfolio_value", 0),
                })
        return trades

    def portfolio_values(self):
        return [h["info"]["portfolio_value"] for h in self.history if "portfolio_value" in h["info"]]

    # ----------------------------------------------------------------- metrics
    def calculate_metrics(self):
        """Return ``(metrics, trades)``; ``metrics`` holds plain numbers (see :func:`format_metrics`)."""
        values = self.portfolio_values()
        trades = self.trades()
        final_value = values[-1] if values else self.initial_balance
        total_return = final_value - self.initial_balance

        pnls = np.array([t["pnl"] for t in trades], dtype=float)
        wins, losses = pnls[pnls > 0], pnls[pnls < 0]
        win_rate = len(wins) / len(pnls) * 100 if len(pnls) else 0.0
        avg_win = wins.mean() if len(wins) else 0.0
        avg_loss = losses.mean() if len(losses) else 0.0
        gross_loss = abs(losses.sum())

        metrics = {
            "initial_balance": self.initial_balance,
            "final_balance": final_value,
            "total_return": total_return,
            "total_return_pct": total_return / self.initial_balance * 100,
            "total_trades": len(trades),
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate": win_rate,
            "total_pnl": pnls.sum() if len(pnls) else 0.0,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": wins.sum() / gross_loss if gross_loss > 0 else 0.0,
            "expectancy": win_rate / 100 * avg_win + (1 - win_rate / 100) * avg_loss,
            "max_drawdown": max_drawdown_pct(values),
            "total_steps": len(self.history),
            "total_reward": sum(h["reward"] for h in self.history),
            "close_reasons": dict(Counter(t["close_reason"] for t in trades)),
        }
        return metrics, trades

    # ----------------------------------------------------------------- reports
    def save_trades_csv(self, trades, save_dir):
        """Write ``trades_<timestamp>.csv``; returns the path, or None when there are no trades."""
        if not trades:
            return None
        df = pd.DataFrame(trades)
        df.insert(0, "trade_number", range(1, len(df) + 1))
        df["win_loss"] = np.select([df["pnl"] > 0, df["pnl"] < 0], ["WIN", "LOSS"], "BREAKEVEN")
        df = df[TRADE_COLUMNS].round(_ROUNDING)
        path = _timestamped(save_dir, "trades", "csv")
        df.to_csv(path, index=False)
        return path

    def save_metrics_report(self, metrics, trades, save_dir, title="TRADING PERFORMANCE METRICS"):
        """Write a human-readable ``trading_metrics_<timestamp>.txt``; returns the path."""
        shown = format_metrics(metrics)
        lines = ["=" * 80, title, "=" * 80,
                 f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}", "=" * 80, ""]
        sections = {
            "PORTFOLIO SUMMARY": ["Initial Balance", "Final Balance", "Total Return", "Total Return (%)",
                                  "Max Drawdown"],
            "TRADE STATISTICS": ["Total Trades", "Winning Trades", "Losing Trades", "Win Rate", "Total PnL",
                                 "Avg Win", "Avg Loss", "Profit Factor", "Expectancy"],
            "EXECUTION DETAILS": ["Total Steps", "Total Reward"],
        }
        for heading, keys in sections.items():
            lines += [heading, "-" * 80] + [f"{k:.<40} {shown[k]:>20}" for k in keys] + [""]
        if metrics["close_reasons"]:
            lines += ["POSITION CLOSE REASONS", "-" * 80]
            lines += [f"{reason:.<40} {count:>20}" for reason, count in metrics["close_reasons"].items()]
            lines.append("")
        if trades:
            lines += ["", "=" * 80, "DETAILED TRADE LOG", "=" * 80, ""]
            for i, t in enumerate(trades, 1):
                lines += [
                    f"Trade #{i}",
                    f"  Timestamp: {t['timestamp']}",
                    f"  Step: {t['step']}",
                    f"  Entry Price: {t['entry_price']:.4f}",
                    f"  Exit Price: {t['exit_price']:.4f}",
                    f"  Quantity: {t['quantity']:.4f}",
                    f"  PnL: {t['pnl']:.2f} ({t['pnl_percent']:.2f}%)",
                    f"  Holding Period: {t['holding_period']} steps",
                    f"  Close Reason: {t['close_reason']}",
                    f"  Portfolio Value: {t['portfolio_value']:.2f}",
                    "-" * 40,
                ]
        path = _timestamped(save_dir, "trading_metrics", "txt")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def max_drawdown_pct(values):
    """Largest peak-to-trough fall of a value series, in percent (0 for empty input)."""
    if len(values) == 0:
        return 0.0
    values = np.asarray(values, dtype=float)
    peaks = np.maximum.accumulate(values)
    return float(np.max((peaks - values) / peaks) * 100)


def format_metrics(m):
    """Display strings for a metrics dict from :meth:`TradingAnalyzer.calculate_metrics`."""
    return {
        "Initial Balance": f"{m['initial_balance']:,.2f}",
        "Final Balance": f"{m['final_balance']:,.2f}",
        "Total Return": f"{m['total_return']:,.2f}",
        "Total Return (%)": f"{m['total_return_pct']:.2f}%",
        "Max Drawdown": f"{m['max_drawdown']:.2f}%",
        "Total Trades": f"{m['total_trades']:,}",
        "Winning Trades": f"{m['winning_trades']:,}",
        "Losing Trades": f"{m['losing_trades']:,}",
        "Win Rate": f"{m['win_rate']:.2f}%",
        "Total PnL": f"{m['total_pnl']:,.2f}",
        "Avg Win": f"{m['avg_win']:.2f}",
        "Avg Loss": f"{m['avg_loss']:.2f}",
        "Profit Factor": f"{m['profit_factor']:.3f}",
        "Expectancy": f"{m['expectancy']:.2f}",
        "Total Steps": f"{m['total_steps']:,}",
        "Total Reward": f"{m['total_reward']:.2f}",
    }


def _timestamped(save_dir, stem, ext):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir / f"{stem}_{datetime.now():%Y%m%d_%H%M%S}.{ext}"
