from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from .errors import DataError


@dataclass(frozen=True)
class LoadResult:
    prices: pd.DataFrame  # index: DatetimeIndex (daily), cols: symbols
    dates_iso: List[str]


def _read_csv_close(path: Path, symbol: str) -> pd.Series:
    if not path.exists():
        raise DataError("Missing data file", {"symbol": symbol, "path": str(path)})

    txt = path.read_text(encoding="utf-8").strip()
    if not txt:
        raise DataError("Empty data file", {"symbol": symbol, "path": str(path)})

    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise DataError("Failed reading CSV", {"symbol": symbol, "path": str(path), "error": repr(e)})

    cols = [c.lower().strip() for c in df.columns]
    if "date" not in cols or "close" not in cols:
        raise DataError(
            "Invalid data file schema",
            {"symbol": symbol, "path": str(path), "cols": list(df.columns), "required": ["date", "close"]},
        )

    # Normalize col names
    df.columns = [c.lower().strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        bad = int(df["date"].isna().sum())
        raise DataError("Invalid date values", {"symbol": symbol, "path": str(path), "bad_dates": bad})

    s = pd.Series(df["close"].to_numpy(dtype="float64"), index=pd.DatetimeIndex(df["date"]))
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.name = symbol
    return s


def load_close_prices(*, data_dir: str | Path, symbols: List[str], ffill_limit: int, require_all: bool) -> LoadResult:
    """
    Charge et aligne les séries de prix depuis des CSV (date, close).
    - Aligne sur l'union des dates.
    - Forward fill avec limite (ffill_limit).
    - Drop lignes avec NaN restant (safe).
    - Rejette valeurs <= 0.
    """
    data_dir = Path(data_dir)
    frames = []
    for sym in symbols:
        s = _read_csv_close(data_dir / f"{sym}.csv", sym)
        frames.append(s)

    prices = pd.concat(frames, axis=1).sort_index()

    # Forward fill limité (évite de "fabriquer" des prix des semaines entières).
    if ffill_limit > 0:
        prices = prices.ffill(limit=int(ffill_limit))

    # Safe: on refuse les NaN restants.
    # require_all=False n'est utile que si le feature engine gère explicitement les trous.
    # Ici l'infra est "no footgun": pas de NaN qui passent.
    prices = prices.dropna(how="any")

    if prices.empty:
        raise DataError(
            "No overlapping data after alignment/ffill",
            {"symbols": symbols, "ffill_limit": int(ffill_limit), "require_all": bool(require_all)},
        )

    # Validation valeurs positives
    if (prices <= 0).any().any():
        non_positive = (prices <= 0).sum()
        raise DataError("Non-positive values detected", {"non_positive_counts": non_positive.to_dict()})

    dates_iso = prices.index.strftime("%Y-%m-%d").tolist()
    return LoadResult(prices=prices, dates_iso=dates_iso)
