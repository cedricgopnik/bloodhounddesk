import pytest
from pathlib import Path

from bloodhound.config import load_config
from bloodhound.errors import ValidationError


def test_bear_buffer_range(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text(
        """version: "x"
name: "t"
backtest: {initial_capital: 1, lag_days: 0, warmup_days: 250, risk_free_rate: 0.0}
features:
  base_symbol: "QQQ"
  rsi_period_weeks: 14
  sma_weeks: 50
  volatility_lookback_days: 20
  volatility_ffill_limit_days: 5
  rsi_neutral_fill: 50
  bear_buffer: 1.2
strategy: {name: "nasdaq_v2", params: {discount_level1: 8, discount_level2: 12, discount_level3: 16, discount_level4: 22, rsi_weekly_max_for_3x: 38, rsi_weekly_exit: 78, use_hysteresis: true, hysteresis_pct: 1.5, use_cash_on_bear: true}, position_sizing: {target_volatility: 0.18, min_volatility_floor: 0.08}}
execution: {slippage_bps: 2, commission_bps: 1, min_commission_usd: 1}
risk_limits:
  max_leverage: 3
  max_drawdown: -0.35
  stop_loss_hard_pct: 0.27
  max_daily_turnover: 0.2
  leverage_mapping: {QQQ: 1, QLD: 2, TQQQ: 3}
  max_weight_per_symbol: {QQQ: 1, QLD: 1, TQQQ: 1}
  blackout_periods: []
""",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_config(p)
