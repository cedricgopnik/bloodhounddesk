from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd

from bloodhound.config import load_config
from bloodhound.data_manager import load_close_prices
from bloodhound.feature_engine import compute_nasdaq_features
from bloodhound.engine import BacktestEngine
from bloodhound.metrics import compute_basic_metrics
from bloodhound.artifacts import make_run_dir, write_run_artifacts
from bloodhound.hashing import sha256_file
from bloodhound.invariants import validate_backtest_invariants
from bloodhound.strategies.nasdaq_v2 import NasdaqV2Strategy, NasdaqV2Params


def main() -> int:
    ap = argparse.ArgumentParser(description="Run BloodhoundDesk backtest (deterministic, FO-grade).")
    ap.add_argument("--data-dir", required=True, help="Directory with <SYMBOL>.csv (date, close).")
    ap.add_argument("--config", required=True, help="YAML config file.")
    ap.add_argument("--runs-dir", required=True, help="Directory to write run artifacts.")
    ap.add_argument("--run-name", default=None, help="Optional run directory name.")
    ap.add_argument("--symbols", nargs="*", default=None, help="Override symbols list (default: QQQ QLD TQQQ).")
    args = ap.parse_args()

    cfg = load_config(args.config)

    symbols = args.symbols if args.symbols else ["QQQ", "QLD", "TQQQ"]

    lr = load_close_prices(
        data_dir=args.data_dir,
        symbols=symbols,
        ffill_limit=int(cfg.features.volatility_ffill_limit_days),
        require_all=True,
    )
    prices = lr.prices

    # Base symbol features
    base = cfg.features.base_symbol
    if base not in prices.columns:
        raise SystemExit(f"Base symbol {base} not present in loaded prices: {list(prices.columns)}")

    features = compute_nasdaq_features(
        close_daily=prices[base],
        rsi_period_weeks=cfg.features.rsi_period_weeks,
        sma_weeks=cfg.features.sma_weeks,
        volatility_lookback_days=cfg.features.volatility_lookback_days,
        volatility_ffill_limit_days=cfg.features.volatility_ffill_limit_days,
        rsi_neutral_fill=cfg.features.rsi_neutral_fill,
        bear_buffer=cfg.features.bear_buffer,
    )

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
    strat = NasdaqV2Strategy(params)

    eng = BacktestEngine(cfg=cfg, prices=prices, features=features, strategy=strat)
    res = eng.run()

    # Invariants (tamper-proof sanity)
    validate_backtest_invariants(res.daily)

    metrics = compute_basic_metrics(res.daily, risk_free_rate=cfg.backtest.risk_free_rate)

    # Meta: config hash + data file hashes
    data_dir = Path(args.data_dir)
    data_hashes = {f"{s}.csv": sha256_file(data_dir / f"{s}.csv") for s in symbols}
    meta: Dict[str, Any] = {
        "version": cfg.version,
        "name": cfg.name,
        "config_path": str(Path(args.config)),
        "config_hash": cfg.semantic_hash(),
        "symbols": symbols,
        "data_hashes": data_hashes,
    }

    paths = make_run_dir(args.runs_dir, name=args.run_name)
    write_run_artifacts(paths=paths, daily=res.daily, trades=res.trades, metrics=metrics, meta=meta)

    # Print a short summary
    print(json.dumps({"run_dir": str(paths.run_dir), "metrics": metrics}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
