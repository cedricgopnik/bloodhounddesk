from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd


def _max_drawdown(eq: np.ndarray) -> float:
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak) - 1.0
    return float(np.min(dd))


def compute_basic_metrics(daily: pd.DataFrame, risk_free_rate: float) -> Dict[str, float]:
    eq = daily["equity"].to_numpy(dtype=np.float64)
    if len(eq) < 252:
        return {
            "cagr": 0.0,
            "max_dd": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "win_rate": 0.0,
            "loss_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "profit_factor": 0.0,
        }

    rets = np.full(len(eq), 0.0, dtype=np.float64)
    rets[1:] = (eq[1:] / eq[:-1]) - 1.0

    ann = 252.0
    rf_daily = float(risk_free_rate) / ann
    excess = rets - rf_daily

    mean = float(np.mean(excess)) * ann
    vol = float(np.std(excess, ddof=0)) * np.sqrt(ann)
    sharpe = mean / vol if vol > 1e-12 else 0.0

    downside = excess[excess < 0]
    downside_vol = float(np.std(downside, ddof=0)) * np.sqrt(ann) if len(downside) > 1 else 0.0
    sortino = mean / downside_vol if downside_vol > 1e-12 else 0.0

    years = len(eq) / ann
    cagr = float((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) if eq[0] > 0 and years > 0 else 0.0
    max_dd = _max_drawdown(eq)
    calmar = cagr / abs(max_dd) if max_dd < -1e-12 else 0.0

    wins = rets[rets > 0]
    losses = rets[rets < 0]
    win_rate = float(len(wins)) / float(len(rets)) if len(rets) > 0 else 0.0
    loss_rate = 1.0 - win_rate
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0

    sum_wins = float(np.sum(wins)) if len(wins) > 0 else 0.0
    sum_losses = float(np.sum(losses)) if len(losses) > 0 else 0.0
    profit_factor = (
        float(sum_wins / abs(sum_losses))
        if sum_losses < -1e-12
        else (float("inf") if sum_wins > 0 else 0.0)
    )

    return {
        "cagr": cagr,
        "max_dd": float(max_dd),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "win_rate": float(win_rate),
        "loss_rate": float(loss_rate),
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "profit_factor": float(profit_factor),
    }
