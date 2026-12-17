"""Uniform ``reset`` / ``step`` / ``close`` over a local or a remote TradingEnv.

The Flask API uses :func:`open_session` and does not need to know where the
environment runs:

* ``local``: TradingEnv runs inside the API process (the default; simplest).
* ``remote``: TradingEnv runs on ``env_service.py`` (e.g. deployed on Render)
  and is driven over HTTP by :class:`EnvServiceClient`.
"""

import io
import json

import numpy as np
import requests

from . import config


class EnvServiceClient:
    """Thin HTTP client for ``env_service.py``."""

    def __init__(self, base_url=config.ENV_SERVICE_URL, api_key=config.ENV_SERVICE_API_KEY, timeout=30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.http = requests.Session()            # keep-alive: one connection for all steps
        if api_key:
            self.http.headers["X-API-Key"] = api_key

    def _request(self, method, path, **kwargs):
        response = self.http.request(method, f"{self.base_url}{path}", timeout=self.timeout, **kwargs)
        response.raise_for_status()
        return response.json()

    def health_check(self):
        try:
            return self.http.get(f"{self.base_url}/health", timeout=5).ok
        except requests.RequestException:
            return False

    def create_environment(self, df, initial_balance):
        env_config = {
            "T_indicators": config.T_INDICATORS,
            "MR_indicators": config.MR_INDICATORS,
            "continuous_features": config.CONTINUOUS_FEATURES,
            "initial_balance": initial_balance,
        }
        buffer = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
        result = self._request("POST", "/create_environment",
                               files={"file": ("data.csv", buffer, "text/csv")},
                               data={"config": json.dumps(env_config)})
        return result["env_id"]

    def reset(self, env_id, seed=None):
        return self._request("POST", "/reset", json={"env_id": env_id, "seed": seed})

    def step(self, env_id, action):
        return self._request("POST", "/step", json={"env_id": env_id, "action": list(map(float, action))})

    def info(self, env_id):
        return self._request("GET", f"/environment/{env_id}/info")

    def positions(self, env_id):
        return self._request("GET", f"/environment/{env_id}/positions")

    def delete(self, env_id):
        return self._request("DELETE", f"/environment/{env_id}")


class LocalEnvSession:
    description = "local environment"

    def __init__(self, df, initial_balance):
        from .env import TradingEnv

        self.env = TradingEnv(df, config.T_INDICATORS, config.MR_INDICATORS,
                              config.CONTINUOUS_FEATURES, initial_balance=initial_balance)

    def reset(self):
        obs, _ = self.env.reset()
        return obs

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated or truncated, info

    def close(self):
        pass


class RemoteEnvSession:
    def __init__(self, df, initial_balance, client=None):
        self.client = client or EnvServiceClient()
        if not self.client.health_check():
            raise ConnectionError(f"Cannot reach env service at {self.client.base_url}")
        self.env_id = self.client.create_environment(df, initial_balance)
        self.description = f"remote environment {self.env_id[:8]} at {self.client.base_url}"

    def reset(self):
        return np.asarray(self.client.reset(self.env_id)["observation"], dtype=np.float32)

    def step(self, action):
        result = self.client.step(self.env_id, action)
        obs = np.asarray(result["observation"], dtype=np.float32)
        return obs, result["reward"], result["terminated"] or result["truncated"], result["info"]

    def close(self):
        try:
            self.client.delete(self.env_id)
        except requests.RequestException:
            pass


def open_session(df, initial_balance=config.INITIAL_BALANCE, backend=None):
    backend = (backend or config.ENV_BACKEND).lower()
    if backend == "local":
        return LocalEnvSession(df, initial_balance)
    if backend == "remote":
        return RemoteEnvSession(df, initial_balance)
    raise ValueError(f"Unknown TRADEBOT_ENV_BACKEND {backend!r}; expected 'local' or 'remote'")
