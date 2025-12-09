from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


FEATURE_COLUMNS: List[str] = [
    "close",
    "ath",
    "discount_pct",
    "weekly_close",
    "rsi_weekly",
    "sma_weekly",
    "vol_20d",
    "in_bear",
    "features_available",
]


@dataclass(frozen=True)
class FeatureFrame:
    values: np.ndarray  # shape (n, m)
    colmap: Dict[str, int]
    index: pd.DatetimeIndex


def _rsi_wilder(x: np.ndarray, period: int, neutral_fill: float) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period + 1:
        return out

    delta = np.diff(x)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    avg_gain = np.full(n, np.nan, dtype=np.float64)
    avg_loss = np.full(n, np.nan, dtype=np.float64)

    # initial average (first period)
    g0 = gains[:period].mean()
    l0 = losses[:period].mean()
    avg_gain[period] = g0
    avg_loss[period] = l0

    alpha = 1.0 / float(period)
    for i in range(period + 1, n):
        g = gains[i - 1]
        l = losses[i - 1]
        avg_gain[i] = (1 - alpha) * avg_gain[i - 1] + alpha * g
        avg_loss[i] = (1 - alpha) * avg_loss[i - 1] + alpha * l

    rs = np.where(avg_loss > 0, avg_gain / avg_loss, np.inf)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    out[:] = rsi

    # keep NaNs before period as NaN (caller will fill neutral if desired)
    out[:period] = np.nan
    return out


def compute_nasdaq_features(
    *,
    close_daily: pd.Series,
    rsi_period_weeks: int,
    sma_weeks: int,
    volatility_lookback_days: int,
    volatility_ffill_limit_days: int,
    rsi_neutral_fill: float,
    bear_buffer: float = 1.0,
) -> FeatureFrame:
    idx = close_daily.index
    close = close_daily.to_numpy(dtype=np.float64)

    ath = np.maximum.accumulate(close)
    ath_shift = np.roll(ath, 1)
    ath_shift[0] = np.nan
    discount_pct = (ath_shift - close) / ath_shift * 100.0
    discount_pct = np.where(np.isfinite(discount_pct), discount_pct, 0.0)

    # Weekly close uses last business day within the week ending Fri.
    # NOTE: shift(1) is a conservative extra-lag (strategy invariant). Do not remove.
    weekly_close = close_daily.resample("W-FRI").last().shift(1)

    # Align weekly_close back to daily (ffill limited).
    weekly_close_d = weekly_close.reindex(idx, method="ffill", limit=int(volatility_ffill_limit_days))

    # Weekly RSI (Wilder) computed on weekly_close series.
    w = weekly_close.to_numpy(dtype=np.float64)
    rsi_w = _rsi_wilder(w, int(rsi_period_weeks), float(rsi_neutral_fill))
    rsi_w_s = pd.Series(rsi_w, index=weekly_close.index).fillna(float(rsi_neutral_fill))
    rsi_weekly_d = rsi_w_s.reindex(idx, method="ffill", limit=int(volatility_ffill_limit_days)).to_numpy(dtype=np.float64)

    # Weekly SMA on weekly close
    sma_w = weekly_close.rolling(window=int(sma_weeks)).mean()
    sma_w_d = sma_w.reindex(idx, method="ffill", limit=int(volatility_ffill_limit_days)).to_numpy(dtype=np.float64)

    # Daily volatility on returns
    rets = np.full_like(close, np.nan)
    rets[1:] = np.log(close[1:] / close[:-1])
    vol = pd.Series(rets, index=idx).rolling(window=int(volatility_lookback_days)).std() * np.sqrt(252.0)
    vol = vol.ffill(limit=int(volatility_ffill_limit_days))
    vol_20d = vol.to_numpy(dtype=np.float64)

    # bear_buffer is deadband anti-whipsaw around SMA weekly.
    bb = float(bear_buffer)
    thresh = sma_w_d * bb
    in_bear = (close < thresh) & np.isfinite(thresh)

    # features_available: require core weekly features finite + vol finite.
    avail = np.isfinite(weekly_close_d.to_numpy(dtype=np.float64)) & np.isfinite(sma_w_d) & np.isfinite(vol_20d)

    colmap = {c: i for i, c in enumerate(FEATURE_COLUMNS)}
    vals = np.zeros((len(idx), len(FEATURE_COLUMNS)), dtype=np.float64)

    vals[:, colmap["close"]] = close
    vals[:, colmap["ath"]] = ath
    vals[:, colmap["discount_pct"]] = discount_pct
    vals[:, colmap["weekly_close"]] = weekly_close_d.to_numpy(dtype=np.float64)
    vals[:, colmap["rsi_weekly"]] = rsi_weekly_d
    vals[:, colmap["sma_weekly"]] = sma_w_d
    vals[:, colmap["vol_20d"]] = vol_20d
    vals[:, colmap["in_bear"]] = in_bear.astype(np.float64)
    vals[:, colmap["features_available"]] = avail.astype(np.float64)

    return FeatureFrame(values=vals, colmap=colmap, index=idx)
