"""FastAPI service that hosts TradingEnv instances over HTTP.

Used when the Flask API runs with ``TRADEBOT_ENV_BACKEND=remote``, so the
environment can live on another machine (e.g. Render; see ``render.yaml``).
Environments are kept in memory and are lost on restart.

If ``TRADING_API_KEY`` is set, every request except ``/`` and ``/health``
must send it in the ``X-API-Key`` header.

Run:  uvicorn env_service:app --port 8000
"""

import io
import json
import os
import uuid
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from tradebot.env import TradingEnv

API_KEY = os.getenv("TRADING_API_KEY") or None

app = FastAPI(title="Trading Environment API", version="1.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

environments = {}   # env_id -> {"env": TradingEnv, "config": EnvironmentConfig}


class EnvironmentConfig(BaseModel):
    T_indicators: List[str]
    MR_indicators: List[str]
    continuous_features: List[str]
    initial_balance: float


class ActionRequest(BaseModel):
    env_id: str
    action: List[float]


class ResetRequest(BaseModel):
    env_id: str
    seed: Optional[int] = None


def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def get_env(env_id: str):
    if env_id not in environments:
        raise HTTPException(status_code=404, detail="Environment not found")
    return environments[env_id]


@app.get("/")
def root():
    return {"message": "Trading Environment API", "status": "running", "version": app.version}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/create_environment", dependencies=[Depends(require_api_key)])
async def create_environment(file: UploadFile = File(...), config: str = Form(...)):
    """Create an environment from an uploaded CSV (with indicators) and a JSON config."""
    try:
        env_config = EnvironmentConfig(**json.loads(config))
        df = pd.read_csv(io.BytesIO(await file.read()))
        env = TradingEnv(df, env_config.T_indicators, env_config.MR_indicators,
                         env_config.continuous_features, env_config.initial_balance)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    env_id = str(uuid.uuid4())
    environments[env_id] = {"env": env, "config": env_config}
    return {
        "env_id": env_id,
        "message": "Environment created successfully",
        "data_shape": list(df.shape),
        "observation_space": list(env.observation_space.shape),
        "action_space": list(env.action_space.shape),
    }


@app.post("/reset", dependencies=[Depends(require_api_key)])
def reset_environment(request: ResetRequest):
    env = get_env(request.env_id)["env"]
    obs, info = env.reset(seed=request.seed)
    return {"observation": obs.tolist(), "info": info, "message": "Environment reset successfully"}


@app.post("/step", dependencies=[Depends(require_api_key)])
def step_environment(request: ActionRequest):
    env = get_env(request.env_id)["env"]
    action = np.array(request.action, dtype=np.float32)
    expected = env.action_space.shape[0]
    if action.shape[0] != expected:
        raise HTTPException(status_code=400,
                            detail=f"Action shape mismatch. Expected {expected}, got {action.shape[0]}")
    obs, reward, terminated, truncated, info = env.step(action)
    return {"observation": obs.tolist(), "reward": float(reward), "terminated": bool(terminated),
            "truncated": bool(truncated), "info": info}


@app.get("/environment/{env_id}/info", dependencies=[Depends(require_api_key)])
def get_environment_info(env_id: str):
    entry = get_env(env_id)
    env, cfg = entry["env"], entry["config"]
    return {
        "env_id": env_id,
        "current_step": env.current_step,
        "cash": float(env.cash),
        "initial_balance": float(env.initial_balance),
        "positions_count": len(env.positions),
        "data_length": len(env.df),
        "observation_space": list(env.observation_space.shape),
        "action_space": list(env.action_space.shape),
        "config": cfg.model_dump(exclude={"initial_balance"}),
    }


@app.get("/environment/{env_id}/positions", dependencies=[Depends(require_api_key)])
def get_positions(env_id: str):
    env = get_env(env_id)["env"]
    positions = [{
        "id": int(pos["id"]),
        "price": float(pos["price"]),
        "volume": int(pos["volume"]),
        "signal": int(pos["signal"]),
        "highest_price": float(pos["highest_price"]),
        "trail_pct": float(pos["trail_pct"]),
        "entry_step": int(pos["entry_step"]),
    } for pos in env.positions]
    return {"positions": positions, "total_positions": len(positions)}


@app.get("/environments", dependencies=[Depends(require_api_key)])
def list_environments():
    return {"environments": list(environments), "count": len(environments)}


@app.delete("/environment/{env_id}", dependencies=[Depends(require_api_key)])
def delete_environment(env_id: str):
    get_env(env_id)
    del environments[env_id]
    return {"message": f"Environment {env_id} deleted successfully"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
