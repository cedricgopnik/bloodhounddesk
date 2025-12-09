from __future__ import annotations

import numpy as np
import pandas as pd

from .errors import IntegrityError


def _clamp_near_zero(x: float, eps: float = 1e-9) -> float:
    return 0.0 if abs(float(x)) < eps else float(x)


def validate_backtest_invariants(daily: pd.DataFrame, *, tol: float = 1e-9) -> None:
    cash = daily["cash"].to_numpy(dtype=np.float64)
    held_qty = daily["held_qty"].to_numpy(dtype=np.float64)
    held_cost = daily["held_cost_basis"].to_numpy(dtype=np.float64)
    gross = daily["daily_turnover"].to_numpy(dtype=np.float64)
    net = daily["daily_turnover_net"].to_numpy(dtype=np.float64)
    lev = daily["leverage_effective"].to_numpy(dtype=np.float64)

    if np.any(cash < -tol):
        i = int(np.where(cash < -tol)[0][0])
        raise IntegrityError("Invariant violated: cash < 0", {"i": i, "cash": float(cash[i])})

    if np.any(held_qty < -tol):
        i = int(np.where(held_qty < -tol)[0][0])
        raise IntegrityError("Invariant violated: held_qty < 0", {"i": i, "held_qty": float(held_qty[i])})

    if np.any(held_cost < -tol):
        i = int(np.where(held_cost < -tol)[0][0])
        raise IntegrityError("Invariant violated: held_cost_basis < 0", {"i": i, "held_cost_basis": float(held_cost[i])})

    if np.any(net - gross > tol):
        i = int(np.where(net - gross > tol)[0][0])
        raise IntegrityError("Invariant violated: daily_turnover_net > daily_turnover", {"i": i, "net": float(net[i]), "gross": float(gross[i])})

    if np.any(~np.isfinite(lev)):
        i = int(np.where(~np.isfinite(lev))[0][0])
        raise IntegrityError("Invariant violated: leverage_effective not finite", {"i": i, "leverage_effective": float(lev[i])})
