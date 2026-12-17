"""Shared library for the trading bot: environment, indicators, analytics, config.

Submodules are imported explicitly (``from tradebot.env import TradingEnv``) so
that light consumers such as ``env_service.py`` do not pull in heavy
dependencies like vectorbt or stable-baselines3.
"""
