"""Compare the PPO agent with random actions and buy & hold on one backtest window.

Example:
    python compare_strategies.py --coin XRPJPY --start "2025-06-01" --end "2025-07-31 23:59:59"

Prints a comparison table and writes a report plus per-strategy trade CSVs to
``results/comparisons/``.
"""

import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from tradebot import config
from tradebot.analyzer import TradingAnalyzer, max_drawdown_pct
from tradebot.data import backtest_window, load_market_data
from tradebot.env import TradingEnv

ROWS = [  # (label, metric key, unit)
    ("Initial Balance", "initial_balance", "money"),
    ("Final Balance", "final_balance", "money"),
    ("Total Return", "total_return", "money"),
    ("Return %", "total_return_pct", "pct"),
    ("Total Trades", "total_trades", "num"),
    ("Winning Trades", "winning_trades", "num"),
    ("Losing Trades", "losing_trades", "num"),
    ("Win Rate", "win_rate", "pct"),
    ("Avg Win", "avg_win", "money"),
    ("Avg Loss", "avg_loss", "money"),
    ("Profit Factor", "profit_factor", "num"),
    ("Max Drawdown", "max_drawdown", "pct"),
    ("Expectancy", "expectancy", "money"),
    ("Total Steps", "total_steps", "num"),
    ("Total Reward", "total_reward", "num"),
]


def run_policy(df, initial_balance, choose_action, label):
    """Step a fresh TradingEnv to the end, choosing actions with ``choose_action(env, obs)``."""
    print(f"\nRunning {label} ...")
    env = TradingEnv(df, config.T_INDICATORS, config.MR_INDICATORS, config.CONTINUOUS_FEATURES,
                     initial_balance=initial_balance)
    analyzer = TradingAnalyzer(initial_balance)
    obs, _ = env.reset()
    done, step = False, 0
    while not done and step < len(df):
        action = choose_action(env, obs)
        obs, reward, done, _, info = env.step(action)
        analyzer.record_step(step, df["Open Time"].iloc[min(step, len(df) - 1)], info, reward, action)
        step += 1
        if step % 500 == 0:
            print(f"  step {step}/{len(df)}  portfolio {info['portfolio_value']:,.2f}")
    metrics, trades = analyzer.calculate_metrics()
    print(f"  done: {step} steps, {len(trades)} trades")
    return metrics, trades


def run_ppo(df, initial_balance, deterministic=False):
    from stable_baselines3 import PPO

    model = PPO.load(str(config.MODEL_PATH))
    return run_policy(df, initial_balance,
                      lambda env, obs: model.predict(obs, deterministic=deterministic)[0], "PPO agent")


def run_random(df, initial_balance, seed):
    rng = np.random.default_rng(seed)
    return run_policy(df, initial_balance,
                      lambda env, obs: rng.uniform(0, 1, env.action_space.shape).astype(np.float32),
                      "random actions")


def run_buy_and_hold(df, initial_balance):
    """Buy at the first close, sell at the last (fractional units, no fees)."""
    units = initial_balance / df["Close"].iloc[0]
    values = units * df["Close"].to_numpy()
    total_return = values[-1] - initial_balance
    won = total_return > 0
    return {
        "initial_balance": initial_balance, "final_balance": values[-1],
        "total_return": total_return, "total_return_pct": total_return / initial_balance * 100,
        "total_trades": 1, "winning_trades": int(won), "losing_trades": int(total_return < 0),
        "win_rate": 100.0 if won else 0.0, "total_pnl": total_return,
        "avg_win": total_return if won else 0.0, "avg_loss": total_return if total_return < 0 else 0.0,
        "profit_factor": 0.0, "expectancy": total_return, "max_drawdown": max_drawdown_pct(values),
        "total_steps": len(df), "total_reward": 0.0,
    }, []


def comparison_table(results):
    names = list(results)
    lines = [f"{'Metric':<20}" + "".join(f"{n:>20}" for n in names), "-" * (20 + 20 * len(names))]
    for label, key, unit in ROWS:
        cells = []
        for name in names:
            value = results[name][key]
            if unit == "pct":
                cells.append(f"{value:>19,.2f}%")
            elif float(value).is_integer() and unit == "num":
                cells.append(f"{value:>20,.0f}")
            else:
                cells.append(f"{value:>20,.2f}")
        lines.append(f"{label:<20}" + "".join(cells))
    ranking = sorted(names, key=lambda n: results[n]["total_return_pct"], reverse=True)
    lines += ["", "Return ranking:"]
    lines += [f"  {i}. {n:<18} {results[n]['total_return_pct']:>8.2f}%" for i, n in enumerate(ranking, 1)]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coin", default="XRPJPY", choices=config.SUPPORTED_COINS)
    parser.add_argument("--start", default="2025-06-01 00:00:00")
    parser.add_argument("--end", default="2025-07-31 23:59:59")
    parser.add_argument("--balance", type=float, default=config.INITIAL_BALANCE)
    parser.add_argument("--seed", type=int, default=42, help="seed for the random-action baseline")
    parser.add_argument("--deterministic", action="store_true", help="use the PPO policy's mean action")
    args = parser.parse_args()

    print(f"Loading {config.DATA_FILE} ...")
    df = backtest_window(load_market_data(), args.coin, args.start, args.end)
    if len(df) < config.MIN_ROWS:
        raise SystemExit(f"Only {len(df)} rows for {args.coin} in that window; need >= {config.MIN_ROWS}.")
    print(f"{len(df)} bars  {df['Open Time'].iloc[0]} -> {df['Open Time'].iloc[-1]}")

    ppo_metrics, ppo_trades = run_ppo(df, args.balance, args.deterministic)
    random_metrics, random_trades = run_random(df, args.balance, args.seed)
    bh_metrics, _ = run_buy_and_hold(df, args.balance)
    results = {"PPO agent": ppo_metrics, "Random": random_metrics, "Buy & Hold": bh_metrics}

    table = comparison_table(results)
    print("\n" + table)

    out_dir = config.RESULTS_DIR / "comparisons"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = out_dir / f"strategy_comparison_{stamp}.txt"
    report.write_text(f"Coin: {args.coin}\nPeriod: {args.start} -> {args.end}\n\n{table}\n", encoding="utf-8")
    for name, trades in (("ppo", ppo_trades), ("random", random_trades)):
        if trades:
            pd.DataFrame(trades).to_csv(out_dir / f"{name}_trades_{stamp}.csv", index=False)
    print(f"\nReport written to {report}")


if __name__ == "__main__":
    main()
