"""Flask API behind the website's Backtest page.

Endpoints
---------
GET  /api/health           liveness, plus env-service status in remote mode
GET  /api/cryptocurrencies coins that can be backtested
POST /api/timerange        {"crypto"} -> first/last timestamp and row count
POST /api/backtest/stream  {"crypto", "start_time", "end_time"} -> Server-Sent Events

Run:  python app.py        (port 5000; see README for configuration)
"""

import json
import os
import traceback
from functools import lru_cache

from flask import Flask, Response, jsonify, request, stream_with_context
from flask_cors import CORS

from tradebot import config
from tradebot.analyzer import TradingAnalyzer
from tradebot.data import backtest_window, coin_time_range, load_market_data
from tradebot.sessions import EnvServiceClient, open_session

app = Flask(__name__)
CORS(app)

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


@lru_cache(maxsize=1)
def load_model():
    from stable_baselines3 import PPO

    return PPO.load(str(config.MODEL_PATH))


def sse(event_type, **payload):
    return f"data: {json.dumps({'type': event_type, **payload})}\n\n"


@app.get("/api/health")
def health_check():
    body = {"status": "ok", "message": "Flask backend is running", "env_backend": config.ENV_BACKEND}
    if config.ENV_BACKEND == "remote":
        body["remote_api_url"] = config.ENV_SERVICE_URL
        body["remote_api_status"] = "connected" if EnvServiceClient().health_check() else "disconnected"
    return jsonify(body)


@app.get("/api/cryptocurrencies")
def get_cryptocurrencies():
    return jsonify({"cryptocurrencies": config.SUPPORTED_COINS})


@app.post("/api/timerange")
def get_timerange():
    crypto = (request.get_json(silent=True) or {}).get("crypto")
    if not crypto:
        return jsonify({"error": "Cryptocurrency not specified"}), 400
    try:
        time_range = coin_time_range(crypto)
    except FileNotFoundError:
        return jsonify({"error": f"Dataset not found at {config.DATA_FILE}"}), 500
    if time_range is None:
        return jsonify({"error": f"No data found for {crypto}"}), 404
    first, last, rows = time_range
    return jsonify({"crypto": crypto, "min_timestamp": first.strftime(TIME_FORMAT),
                    "max_timestamp": last.strftime(TIME_FORMAT), "total_rows": rows})


@app.post("/api/backtest/stream")
def run_backtest_stream():
    params = request.get_json(silent=True) or {}
    return Response(
        stream_with_context(_backtest_events(params)),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


def _backtest_events(params):
    """Generator of SSE messages: info / init / step / complete / error."""
    crypto, start, end = params.get("crypto"), params.get("start_time"), params.get("end_time")
    if not all([crypto, start, end]):
        yield sse("error", message="Missing required parameters: crypto, start_time, end_time")
        return

    session = None
    try:
        yield sse("info", message="Loading data and computing indicators...")
        df = backtest_window(load_market_data(), crypto, start, end)
        if df.empty:
            yield sse("error", message=f"No data for {crypto} in the selected time range")
            return
        if len(df) < config.MIN_ROWS:
            yield sse("error", message=f"Insufficient data points (need at least {config.MIN_ROWS})")
            return

        total_steps, balance = len(df), config.INITIAL_BALANCE
        yield sse("init", message="Initializing backtest...", total_steps=total_steps)

        session = open_session(df, balance)
        yield sse("info", message=f"Using {session.description}")
        obs = session.reset()
        model = load_model()
        analyzer = TradingAnalyzer(initial_balance=balance)
        yield sse("info", message="Starting backtest...")

        done, step = False, 0
        while not done and step < total_steps:
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, done, info = session.step(action)
            timestamp = df["Open Time"].iloc[min(step, total_steps - 1)].strftime(TIME_FORMAT)
            analyzer.record_step(step, timestamp, info, reward)
            step += 1
            if step % config.STREAM_EVERY == 0:
                value = float(info["portfolio_value"])
                yield sse("step", step=step, total_steps=total_steps, portfolio_value=value,
                          initial_balance=float(balance), pnl=value - balance,
                          timestamp=timestamp, reward=float(reward))

        yield sse("info", message="Calculating metrics...")
        metrics, trades = analyzer.calculate_metrics()
        out_dir = config.RESULTS_DIR / "backtests"
        trades_file = analyzer.save_trades_csv(trades, out_dir)
        metrics_file = analyzer.save_metrics_report(metrics, trades, out_dir,
                                                    title=f"BACKTEST {crypto}  {start} -> {end}")

        yield sse("complete", results={
            "crypto": crypto,
            "start_time": start,
            "end_time": end,
            "steps": step,
            "initial_balance": float(balance),
            "final_balance": float(metrics["final_balance"]),
            "total_pnl": float(metrics["total_return"]),
            "total_return": round(metrics["total_return_pct"], 2),
            "total_reward": round(metrics["total_reward"], 2),
            "num_trades": metrics["total_trades"],
            "win_rate": round(metrics["win_rate"], 2),
            "max_drawdown": round(metrics["max_drawdown"], 2),
            "metrics_saved": str(metrics_file),
            "trades_csv_saved": str(trades_file) if trades_file else None,
        })
    except Exception as exc:  # report any failure to the client instead of dropping the stream
        trace = traceback.format_exc()
        app.logger.error(trace)
        yield sse("error", message=str(exc), trace=trace)
    finally:
        if session is not None:
            session.close()


if __name__ == "__main__":
    print(f"Environment backend: {config.ENV_BACKEND}"
          + (f" ({config.ENV_SERVICE_URL})" if config.ENV_BACKEND == "remote" else ""))
    print(f"Dataset: {config.DATA_FILE}\nModel:   {config.MODEL_PATH}")
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)),
            debug=os.getenv("FLASK_DEBUG", "0") == "1", threaded=True)
