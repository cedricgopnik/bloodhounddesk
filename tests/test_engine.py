from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from bloodhound.config import load_config
from bloodhound.data_manager import load_close_prices
from bloodhound.feature_engine import compute_nasdaq_features
from bloodhound.engine import BacktestEngine
from bloodhound.invariants import validate_backtest_invariants
from bloodhound.strategies.nasdaq_v2 import NasdaqV2Strategy, NasdaqV2Params


def _make_prices(n=400, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    # mild random walk, strictly positive
    qqq = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    qld = 2.0 * qqq
    tqqq = 3.0 * qqq
    return idx, qqq, qld, tqqq


def _strategy_from_cfg(cfg):
    p = cfg.strategy.params
    ps = cfg.strategy.position_sizing
    params = NasdaqV2Params(
        discount_level1=float(p["discount_level1"]),
        discount_level2=float(p["discount_level2"]),
        discount_level3=float(p["discount_level3"]),
        discount_level4=float(p["discount_level4"]),
        rsi_weekly_max_for_3x=float(p["rsi_weekly_max_for_3x"]),
        rsi_weekly_exit=float(p["rsi_weekly_exit"]),
        use_hysteresis=bool(p.get("use_hysteresis", True)),
        hysteresis_pct=float(p.get("hysteresis_pct", 1.5)),
        target_volatility=float(ps.get("target_volatility", 0.18)),
        min_volatility_floor=float(ps.get("min_volatility_floor", 0.08)),
    )
    return NasdaqV2Strategy(params)


def test_turnover_net_leq_gross_and_invariants(tmp_path: Path):
    # config
    cfg_path = Path("configs/nasdaq.yaml")
    cfg = load_config(cfg_path)

    idx, qqq, qld, tqqq = _make_prices(n=450, seed=1)
    prices = pd.DataFrame({"QQQ": qqq, "QLD": qld, "TQQQ": tqqq}, index=idx)

    features = compute_nasdaq_features(
        close_daily=prices[cfg.features.base_symbol],
        rsi_period_weeks=cfg.features.rsi_period_weeks,
        sma_weeks=cfg.features.sma_weeks,
        volatility_lookback_days=cfg.features.volatility_lookback_days,
        volatility_ffill_limit_days=cfg.features.volatility_ffill_limit_days,
        rsi_neutral_fill=cfg.features.rsi_neutral_fill,
        bear_buffer=cfg.features.bear_buffer,
    )
    strat = _strategy_from_cfg(cfg)
    eng = BacktestEngine(cfg=cfg, prices=prices, features=features, strategy=strat)
    res = eng.run()

    validate_backtest_invariants(res.daily)
    assert (res.daily["daily_turnover_net"] <= res.daily["daily_turnover"] + 1e-12).all()


def test_reproducibility(tmp_path: Path):
    cfg = load_config(Path("configs/nasdaq.yaml"))
    idx, qqq, qld, tqqq = _make_prices(n=450, seed=2)
    prices = pd.DataFrame({"QQQ": qqq, "QLD": qld, "TQQQ": tqqq}, index=idx)

    features = compute_nasdaq_features(
        close_daily=prices[cfg.features.base_symbol],
        rsi_period_weeks=cfg.features.rsi_period_weeks,
        sma_weeks=cfg.features.sma_weeks,
        volatility_lookback_days=cfg.features.volatility_lookback_days,
        volatility_ffill_limit_days=cfg.features.volatility_ffill_limit_days,
        rsi_neutral_fill=cfg.features.rsi_neutral_fill,
        bear_buffer=cfg.features.bear_buffer,
    )
    strat = _strategy_from_cfg(cfg)

    res1 = BacktestEngine(cfg=cfg, prices=prices, features=features, strategy=strat).run()
    res2 = BacktestEngine(cfg=cfg, prices=prices, features=features, strategy=strat).run()

    np.testing.assert_allclose(
        res1.daily["equity"].to_numpy(),
        res2.daily["equity"].to_numpy(),
        rtol=1e-3,
        atol=1e-3,
    )


def test_leverage_cap_reasonable():
    cfg = load_config(Path("configs/nasdaq.yaml"))
    # lower warmup so trades can happen early (this is only for test)
    cfg = cfg.__class__(
        version=cfg.version,
        name=cfg.name,
        backtest=cfg.backtest.__class__(
            initial_capital=cfg.backtest.initial_capital,
            lag_days=cfg.backtest.lag_days,
            warmup_days=0,
            risk_free_rate=cfg.backtest.risk_free_rate,
        ),
        features=cfg.features,
        strategy=cfg.strategy,
        execution=cfg.execution,
        risk_limits=cfg.risk_limits,
    )

    idx, qqq, qld, tqqq = _make_prices(n=350, seed=3)
    prices = pd.DataFrame({"QQQ": qqq, "QLD": qld, "TQQQ": tqqq}, index=idx)
    features = compute_nasdaq_features(
        close_daily=prices[cfg.features.base_symbol],
        rsi_period_weeks=cfg.features.rsi_period_weeks,
        sma_weeks=cfg.features.sma_weeks,
        volatility_lookback_days=cfg.features.volatility_lookback_days,
        volatility_ffill_limit_days=cfg.features.volatility_ffill_limit_days,
        rsi_neutral_fill=cfg.features.rsi_neutral_fill,
        bear_buffer=cfg.features.bear_buffer,
    )
    strat = _strategy_from_cfg(cfg)
    res = BacktestEngine(cfg=cfg, prices=prices, features=features, strategy=strat).run()

    max_lev = float(cfg.risk_limits.max_leverage)
    assert (res.daily["leverage_effective"] <= max_lev + 1e-3).all()
