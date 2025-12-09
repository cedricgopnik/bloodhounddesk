from pathlib import Path
import pandas as pd
import numpy as np
import pytest

from bloodhound.data_manager import load_close_prices
from bloodhound.errors import DataError


def _write_csv(path: Path, dates, closes):
    df = pd.DataFrame({"date": dates, "close": closes})
    df.to_csv(path, index=False)


def test_load_close_prices_ffill_and_positive(tmp_path: Path):
    d = tmp_path
    dates = pd.date_range("2020-01-01", periods=5, freq="D").strftime("%Y-%m-%d").tolist()
    _write_csv(d / "QQQ.csv", dates, [100, 101, 102, 103, 104])
    _write_csv(d / "QLD.csv", dates, [200, np.nan, 202, 203, 204])
    _write_csv(d / "TQQQ.csv", dates, [300, 301, 302, 303, 304])

    res = load_close_prices(data_dir=d, symbols=["QQQ", "QLD", "TQQQ"], ffill_limit=2, require_all=True)
    assert not res.prices.isna().any().any()
    assert (res.prices > 0).all().all()
    assert res.dates_iso[0] == "2020-01-01"


def test_invalid_dates_raise(tmp_path: Path):
    d = tmp_path
    _write_csv(d / "QQQ.csv", ["2020-01-01", "bad-date", "2020-01-03"], [100, 101, 102])
    _write_csv(d / "QLD.csv", ["2020-01-01", "2020-01-02", "2020-01-03"], [200, 201, 202])
    _write_csv(d / "TQQQ.csv", ["2020-01-01", "2020-01-02", "2020-01-03"], [300, 301, 302])

    with pytest.raises(DataError):
        load_close_prices(data_dir=d, symbols=["QQQ", "QLD", "TQQQ"], ffill_limit=1, require_all=True)
