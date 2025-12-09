from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping
from pathlib import Path
import json
import re
import yaml

from .errors import ValidationError


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class BacktestCfg:
    initial_capital: float
    lag_days: int
    warmup_days: int
    risk_free_rate: float


@dataclass(frozen=True)
class FeaturesCfg:
    base_symbol: str
    rsi_period_weeks: int
    sma_weeks: int
    volatility_lookback_days: int
    volatility_ffill_limit_days: int
    rsi_neutral_fill: float
    bear_buffer: float


@dataclass(frozen=True)
class StrategyCfg:
    name: str
    params: Dict[str, Any]
    position_sizing: Dict[str, Any]


@dataclass(frozen=True)
class ExecutionCfg:
    slippage_bps: float
    commission_bps: float
    min_commission_usd: float


@dataclass(frozen=True)
class RiskLimitsCfg:
    max_leverage: float
    max_drawdown: float
    stop_loss_hard_pct: float
    max_daily_turnover: float
    leverage_mapping: Dict[str, float]
    max_weight_per_symbol: Dict[str, float]
    blackout_periods: List[Dict[str, str]]


@dataclass(frozen=True)
class Config:
    version: str
    name: str
    backtest: BacktestCfg
    features: FeaturesCfg
    strategy: StrategyCfg
    execution: ExecutionCfg
    risk_limits: RiskLimitsCfg

    def to_semantic_dict(self) -> Dict[str, Any]:
        # Stable semantic representation (sorted keys), suitable for hashing.
        return {
            "version": self.version,
            "name": self.name,
            "backtest": {
                "initial_capital": float(self.backtest.initial_capital),
                "lag_days": int(self.backtest.lag_days),
                "warmup_days": int(self.backtest.warmup_days),
                "risk_free_rate": float(self.backtest.risk_free_rate),
            },
            "features": {
                "base_symbol": self.features.base_symbol,
                "rsi_period_weeks": int(self.features.rsi_period_weeks),
                "sma_weeks": int(self.features.sma_weeks),
                "volatility_lookback_days": int(self.features.volatility_lookback_days),
                "volatility_ffill_limit_days": int(self.features.volatility_ffill_limit_days),
                "rsi_neutral_fill": float(self.features.rsi_neutral_fill),
                "bear_buffer": float(self.features.bear_buffer),
            },
            "strategy": {
                "name": self.strategy.name,
                "params": dict(self.strategy.params),
                "position_sizing": dict(self.strategy.position_sizing),
            },
            "execution": {
                "slippage_bps": float(self.execution.slippage_bps),
                "commission_bps": float(self.execution.commission_bps),
                "min_commission_usd": float(self.execution.min_commission_usd),
            },
            "risk_limits": {
                "max_leverage": float(self.risk_limits.max_leverage),
                "max_drawdown": float(self.risk_limits.max_drawdown),
                "stop_loss_hard_pct": float(self.risk_limits.stop_loss_hard_pct),
                "max_daily_turnover": float(self.risk_limits.max_daily_turnover),
                "leverage_mapping": dict(sorted(self.risk_limits.leverage_mapping.items())),
                "max_weight_per_symbol": dict(sorted(self.risk_limits.max_weight_per_symbol.items())),
                "blackout_periods": list(self.risk_limits.blackout_periods),
            },
        }

    def semantic_hash(self) -> str:
        b = json.dumps(self.to_semantic_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        import hashlib
        return hashlib.sha256(b).hexdigest()


def _require(d: Mapping[str, Any], k: str) -> Any:
    if k not in d:
        raise ValidationError(f"Missing config key: {k}", {"missing_key": k})
    return d[k]


def _validate_iso_date(s: str, ctx: Dict[str, Any]) -> None:
    if not isinstance(s, str) or not _ISO_DATE_RE.match(s):
        raise ValidationError("Dates must be ISO YYYY-MM-DD", {**ctx, "value": s})


def _validate_config(cfg: Config) -> None:
    # Must-fix validations (ROI maximal).
    if cfg.backtest.initial_capital <= 0:
        raise ValidationError("backtest.initial_capital must be > 0", {"value": cfg.backtest.initial_capital})

    if cfg.backtest.lag_days < 0:
        raise ValidationError("backtest.lag_days must be >= 0", {"value": cfg.backtest.lag_days})

    # Warmup sanity: weekly SMA needs ~sma_weeks*5 trading days.
    min_warmup = int(cfg.features.sma_weeks) * 5
    if cfg.backtest.warmup_days < min_warmup:
        raise ValidationError(
            "backtest.warmup_days too small for weekly SMA/RSI features",
            {"warmup_days": cfg.backtest.warmup_days, "min_recommended": min_warmup},
        )

    if not (-1.0 <= cfg.risk_limits.max_drawdown <= 0.0):
        raise ValidationError("risk_limits.max_drawdown must be in [-1, 0]", {"max_drawdown": cfg.risk_limits.max_drawdown})

    if not (0.0 < cfg.risk_limits.max_leverage <= 10.0):
        raise ValidationError("risk_limits.max_leverage must be in (0, 10]", {"max_leverage": cfg.risk_limits.max_leverage})

    # Keep [0,1] to allow 0 as 'disable bear regime filter'
    if not (0.0 <= cfg.features.bear_buffer <= 1.0):
        raise ValidationError("features.bear_buffer must be in [0, 1]", {"bear_buffer": cfg.features.bear_buffer})

    if not (0.0 < cfg.risk_limits.stop_loss_hard_pct < 1.0):
        raise ValidationError(
            "risk_limits.stop_loss_hard_pct must be in (0, 1)",
            {"stop_loss_hard_pct": cfg.risk_limits.stop_loss_hard_pct},
        )

    if not (0.0 <= cfg.risk_limits.max_daily_turnover <= 10.0):
        raise ValidationError(
            "risk_limits.max_daily_turnover must be in [0, 10]",
            {"max_daily_turnover": cfg.risk_limits.max_daily_turnover},
        )

    # Validate blackout periods ISO format and ordering.
    for i, b in enumerate(cfg.risk_limits.blackout_periods):
        start = b.get("start")
        end = b.get("end")
        _validate_iso_date(start, {"field": "blackout_periods.start", "index": i})
        _validate_iso_date(end, {"field": "blackout_periods.end", "index": i})
        if start > end:
            raise ValidationError("blackout_periods start must be <= end", {"index": i, "start": start, "end": end})


def load_config(path: str | Path) -> Config:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValidationError("Config root must be a mapping", {"type": str(type(raw))})

    bt = _require(raw, "backtest")
    ft = _require(raw, "features")
    st = _require(raw, "strategy")
    ex = _require(raw, "execution")
    rl = _require(raw, "risk_limits")

    cfg = Config(
        version=str(_require(raw, "version")),
        name=str(_require(raw, "name")),
        backtest=BacktestCfg(
            initial_capital=float(_require(bt, "initial_capital")),
            lag_days=int(_require(bt, "lag_days")),
            warmup_days=int(_require(bt, "warmup_days")),
            risk_free_rate=float(_require(bt, "risk_free_rate")),
        ),
        features=FeaturesCfg(
            base_symbol=str(_require(ft, "base_symbol")),
            rsi_period_weeks=int(_require(ft, "rsi_period_weeks")),
            sma_weeks=int(_require(ft, "sma_weeks")),
            volatility_lookback_days=int(_require(ft, "volatility_lookback_days")),
            volatility_ffill_limit_days=int(_require(ft, "volatility_ffill_limit_days")),
            rsi_neutral_fill=float(_require(ft, "rsi_neutral_fill")),
            bear_buffer=float(_require(ft, "bear_buffer")),
        ),
        strategy=StrategyCfg(
            name=str(_require(st, "name")),
            params=dict(_require(st, "params")),
            position_sizing=dict(_require(st, "position_sizing")),
        ),
        execution=ExecutionCfg(
            slippage_bps=float(_require(ex, "slippage_bps")),
            commission_bps=float(_require(ex, "commission_bps")),
            min_commission_usd=float(_require(ex, "min_commission_usd")),
        ),
        risk_limits=RiskLimitsCfg(
            max_leverage=float(_require(rl, "max_leverage")),
            max_drawdown=float(_require(rl, "max_drawdown")),
            stop_loss_hard_pct=float(_require(rl, "stop_loss_hard_pct")),
            max_daily_turnover=float(_require(rl, "max_daily_turnover")),
            leverage_mapping=dict(_require(rl, "leverage_mapping")),
            max_weight_per_symbol=dict(_require(rl, "max_weight_per_symbol")),
            blackout_periods=list(_require(rl, "blackout_periods")),
        ),
    )

    _validate_config(cfg)
    return cfg
