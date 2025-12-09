from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .errors import ExecutionError
from .feature_engine import FeatureFrame
from .strategy_interface import Strategy, Decision


@dataclass(frozen=True)
class BacktestResult:
    daily: pd.DataFrame
    trades: pd.DataFrame


def _bps(x: float) -> float:
    return float(x) / 10000.0


class BacktestEngine:
    def __init__(self, *, cfg: Config, prices: pd.DataFrame, features: FeatureFrame, strategy: Strategy):
        self.cfg = cfg
        self.prices = prices
        self.features = features
        self.strategy = strategy

        # Pre-built maps (cleaner, avoids future accidental rebuilds)
        self._lev_map = dict(cfg.risk_limits.leverage_mapping)
        self._max_w_map = dict(cfg.risk_limits.max_weight_per_symbol)

        self._slip = _bps(cfg.execution.slippage_bps)
        self._comm = _bps(cfg.execution.commission_bps)
        self._min_comm = float(cfg.execution.min_commission_usd)

        # Micro-caches (no behavior change)
        self._stop_loss_pct = float(cfg.risk_limits.stop_loss_hard_pct)
        self._max_lev = float(cfg.risk_limits.max_leverage)
        self._has_blackouts = bool(cfg.risk_limits.blackout_periods)

    def _is_blackout(self, d_iso: str) -> bool:
        for b in self.cfg.risk_limits.blackout_periods:
            if b["start"] <= d_iso <= b["end"]:
                return True
        return False

    def _commission_usd(self, notional: float) -> float:
        return float(max(self._min_comm, float(notional) * self._comm))

    def _max_affordable_qty(self, cash_usd: float, reference_px: float) -> int:
        if cash_usd <= 0 or reference_px <= 0:
            return 0

        # Upper bound (safe). Binary search is O(log N).
        hi = int(cash_usd / reference_px) + 2
        lo = 0

        def total_cost(q: int) -> float:
            notional = float(q) * float(reference_px)
            fee = self._commission_usd(notional)
            return notional + fee

        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if total_cost(mid) <= cash_usd + 1e-12:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return int(best)

    def run(self) -> BacktestResult:
        idx = self.prices.index
        dates_iso = idx.strftime("%Y-%m-%d").tolist()
        n = len(idx)

        syms = list(self.prices.columns)
        sym_to_col = {s: j for j, s in enumerate(syms)}
        px = self.prices.to_numpy(dtype=np.float64)

        fvals = self.features.values
        fcol = self.features.colmap
        col_avail = fcol["features_available"]
        col_inbear = fcol["in_bear"]

        lag = int(self.cfg.backtest.lag_days)
        warmup = int(self.cfg.backtest.warmup_days)

        cash = np.zeros(n, dtype=np.float64)
        equity = np.zeros(n, dtype=np.float64)
        held_qty = np.zeros(n, dtype=np.int64)
        held_cost_basis = np.zeros(n, dtype=np.float64)
        held_entry_px = np.zeros(n, dtype=np.float64)  # avg entry px (including buy fees), computed EOD
        held_idx = np.full(n, -1, dtype=np.int64)
        leverage_effective = np.zeros(n, dtype=np.float64)
        daily_turnover = np.zeros(n, dtype=np.float64)
        daily_turnover_net = np.zeros(n, dtype=np.float64)
        cur_role: Optional[str] = None

        trades: List[Dict[str, Any]] = []

        cash[0] = float(self.cfg.backtest.initial_capital)
        equity[0] = cash[0]

        for i in range(1, n):
            d_iso = dates_iso[i]

            # carry state (note: held_entry_px is NOT carried on purpose, it's EOD only)
            cash[i] = cash[i - 1]
            held_qty[i] = held_qty[i - 1]
            held_cost_basis[i] = held_cost_basis[i - 1]
            held_idx[i] = held_idx[i - 1]

            # Equity at start-of-day (before trades)
            if held_qty[i] > 0 and held_idx[i] >= 0:
                cur_px = float(px[i, int(held_idx[i])])
                equity0 = float(cash[i] + float(held_qty[i]) * cur_px)
            else:
                equity0 = float(cash[i])

            gross_buy = 0.0
            gross_sell = 0.0

            # compute current effective leverage (start-of-day)
            if held_qty[i] > 0 and held_idx[i] >= 0 and equity0 > 1e-12:
                sym = syms[int(held_idx[i])]
                inst_lev = float(self._lev_map.get(sym, 1.0))
                pos_val = float(held_qty[i]) * float(px[i, int(held_idx[i])])
                leverage_effective[i] = float((pos_val / equity0) * inst_lev)
            else:
                leverage_effective[i] = 0.0

            # Features availability
            fi = i - lag
            available = 0.0
            if fi >= 0:
                available = float(fvals[fi, col_avail])
            if i < warmup:
                available = 0.0

            # Default decision
            decision = Decision(target_role=None, target_weight=0.0, reason="warmup_or_unavailable")

            is_blackout = self._has_blackouts and self._is_blackout(d_iso)

            if available > 0.5 and not is_blackout:
                row = fvals[fi]
                current_weight = 0.0
                if held_qty[i] > 0 and held_idx[i] >= 0 and equity0 > 1e-12:
                    current_weight = (float(held_qty[i]) * float(px[i, int(held_idx[i])])) / float(equity0)
                decision = self.strategy.decide(
                    fi,
                    row,
                    fcol,
                    cur_role,
                    float(current_weight),
                )
            elif is_blackout:
                decision = Decision(target_role=None, target_weight=0.0, reason="blackout")

            target_role = decision.target_role
            target_weight = float(max(0.0, decision.target_weight))

            # Stop-loss hard (based on avg entry), held_entry_px is EOD so i-1 is correct
            if held_qty[i] > 0 and held_idx[i] >= 0:
                entry = float(held_entry_px[i - 1]) if i > 0 else 0.0
                if entry > 0.0:
                    jh = int(held_idx[i])
                    cur_px = float(px[i, jh])
                    pnl_pct = (cur_px / entry) - 1.0
                    if pnl_pct <= -self._stop_loss_pct:
                        target_role = None
                        target_weight = 0.0
                        decision = Decision(target_role=None, target_weight=0.0, reason="stop_loss_hard")

            # Bear regime optional (strategy can also handle it, but this is a safety hook).
            if available > 0.5:
                in_bear = bool(fvals[fi, col_inbear] > 0.5)
                use_cash_on_bear = bool(self.cfg.strategy.params.get("use_cash_on_bear", True))
                if use_cash_on_bear and in_bear:
                    target_role = None
                    target_weight = 0.0
                    decision = Decision(target_role=None, target_weight=0.0, reason="bear_mode_cash")

            # Clamp by per-symbol max weight + max leverage
            if target_role is not None:
                inst_lev = float(self._lev_map.get(target_role, 1.0))
                max_w_lev = (self._max_lev / inst_lev) if inst_lev > 0 else 0.0
                max_w_sym = float(self._max_w_map.get(target_role, 1.0))
                target_weight = min(target_weight, max_w_lev, max_w_sym)

            # Current symbol and value
            cur_symbol = cur_role
            cur_val = 0.0
            if held_qty[i] > 0 and held_idx[i] >= 0 and equity0 > 1e-12:
                cur_val = float(held_qty[i]) * float(px[i, int(held_idx[i])])

            # Target notional
            tgt_val = float(target_weight) * float(equity0) if target_role is not None else 0.0

            # If holding different symbol: liquidate first
            if cur_symbol is not None and (target_role != cur_symbol or tgt_val < 1e-12):
                sold_symbol = cur_symbol  # audit: preserve before cur_role becomes None
                j = int(held_idx[i])
                if j < 0:
                    raise ExecutionError("Invalid held_idx during sell", {"i": i, "held_idx": int(j)})

                qty = int(held_qty[i])
                if qty > 0:
                    fill_px = float(px[i, j]) * (1.0 - self._slip)
                    notional = float(qty) * fill_px
                    fee = self._commission_usd(notional)

                    cash[i] += (notional - fee)
                    gross_sell += notional

                    # Reduce cost basis proportionally by avg entry (incl buy fees).
                    avg_cost = float(held_cost_basis[i] / float(max(1, qty)))
                    held_cost_basis[i] -= float(qty) * avg_cost
                    held_qty[i] = 0
                    held_idx[i] = -1
                    cur_role = None

                    # clamp tiny floating residuals
                    if abs(float(held_cost_basis[i])) < 1e-9:
                        held_cost_basis[i] = 0.0

                    trades.append(
                        {
                            "date": d_iso,
                            "symbol": sold_symbol,
                            "side": "SELL",
                            "qty": qty,
                            "fill_px": fill_px,
                            "notional": notional,
                            "fee": fee,
                            "reason": decision.reason,
                        }
                    )

            # If target_role is set: buy/adjust to target notional
            if target_role is not None and tgt_val > 1e-12:
                j = int(sym_to_col[target_role])
                cur_qty = int(held_qty[i]) if (cur_role == target_role and held_idx[i] == j) else 0
                cur_notional = float(cur_qty) * float(px[i, j])
                desired_notional = float(tgt_val)

                # If already holding same symbol, only add (we don't do partial sells here except via role change).
                add_notional = max(0.0, desired_notional - cur_notional)
                if add_notional > 1e-12:
                    ref_px = float(px[i, j]) * (1.0 + self._slip)
                    # approximate qty from notional, then cap by cash
                    est_qty = int(add_notional / ref_px)
                    if est_qty > 0:
                        max_qty = self._max_affordable_qty(float(cash[i]), float(ref_px))
                        qty = int(min(est_qty, max_qty))
                    else:
                        qty = 0

                    if qty > 0:
                        fill_px = ref_px
                        notional = float(qty) * fill_px
                        fee = self._commission_usd(notional)

                        cash[i] -= (notional + fee)
                        gross_buy += notional

                        # Update holdings (avg entry via cost basis)
                        if cur_role != target_role:
                            cur_role = target_role
                            held_idx[i] = j
                            held_qty[i] = 0
                            held_cost_basis[i] = 0.0

                        held_qty[i] = int(held_qty[i] + qty)
                        held_cost_basis[i] = float(held_cost_basis[i] + notional + fee)

                        trades.append(
                            {
                                "date": d_iso,
                                "symbol": target_role,
                                "side": "BUY",
                                "qty": qty,
                                "fill_px": fill_px,
                                "notional": notional,
                                "fee": fee,
                                "reason": decision.reason,
                            }
                        )

            # Final equity end-of-day
            if held_qty[i] > 0 and held_idx[i] >= 0:
                pos_val = float(held_qty[i]) * float(px[i, int(held_idx[i])])
                equity[i] = float(cash[i] + pos_val)
            else:
                equity[i] = float(cash[i])

            # avg entry px (EOD)
            if held_qty[i] > 0:
                held_entry_px[i] = float(held_cost_basis[i] / float(max(1, int(held_qty[i]))))
            else:
                held_entry_px[i] = 0.0
                held_cost_basis[i] = 0.0
                held_idx[i] = -1
                cur_role = None

            # Deterministic daily turnover using equity0 (start-of-day)
            if equity0 > 1e-12:
                daily_turnover[i] = float((gross_buy + gross_sell) / equity0)
                daily_turnover_net[i] = float(abs(gross_buy - gross_sell) / equity0)
            else:
                daily_turnover[i] = 0.0
                daily_turnover_net[i] = 0.0

            # recompute effective leverage end-of-day
            if held_qty[i] > 0 and held_idx[i] >= 0 and equity[i] > 1e-12:
                sym = syms[int(held_idx[i])]
                inst_lev = float(self._lev_map.get(sym, 1.0))
                pos_val = float(held_qty[i]) * float(px[i, int(held_idx[i])])
                leverage_effective[i] = float((pos_val / equity[i]) * inst_lev)
            else:
                leverage_effective[i] = 0.0

        daily = pd.DataFrame(
            {
                "date": dates_iso,
                "cash": cash,
                "equity": equity,
                "held_qty": held_qty,
                "held_cost_basis": held_cost_basis,
                "held_entry_px": held_entry_px,
                "held_idx": held_idx,
                "leverage_effective": leverage_effective,
                "daily_turnover": daily_turnover,
                "daily_turnover_net": daily_turnover_net,
            }
        )
        trades_df = (
            pd.DataFrame(trades)
            if trades
            else pd.DataFrame(columns=["date", "symbol", "side", "qty", "fill_px", "notional", "fee", "reason"])
        )
        return BacktestResult(daily=daily, trades=trades_df)
