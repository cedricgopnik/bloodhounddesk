from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from ..strategy_interface import Decision


@dataclass(frozen=True)
class NasdaqV2Params:
    discount_level1: float
    discount_level2: float
    discount_level3: float
    discount_level4: float
    rsi_weekly_max_for_3x: float
    rsi_weekly_exit: float
    use_hysteresis: bool
    hysteresis_pct: float
    target_volatility: float
    min_volatility_floor: float


class NasdaqV2Strategy:
    """
    Simple, auditable, deterministic.

    Decision hierarchy:
    - RSI weekly exit => cash
    - Discount tiers => QQQ/QLD/TQQQ
    - Optional hysteresis => reduce churn near thresholds
    - Vol targeting => weight <= 1
    """

    def __init__(self, params: NasdaqV2Params):
        self.p = params

    def _tier(self, discount_pct: float, rsi_weekly: float) -> Optional[str]:
        p = self.p
        if rsi_weekly >= p.rsi_weekly_exit:
            return None

        if discount_pct >= p.discount_level4 and rsi_weekly <= p.rsi_weekly_max_for_3x:
            return "TQQQ"
        if discount_pct >= p.discount_level3:
            return "QLD"
        if discount_pct >= p.discount_level2:
            return "QQQ"
        if discount_pct >= p.discount_level1:
            return "QQQ"
        return None

    def _hysteresis_hold(self, current_role: Optional[str], discount_pct: float) -> Optional[str]:
        """
        Very simple deadband on discount thresholds (in pct points).
        If we already hold a role, we keep it until discount drops below (entry_threshold - hysteresis_pct).
        """
        if not self.p.use_hysteresis or current_role is None:
            return current_role

        h = float(self.p.hysteresis_pct)

        if current_role == "TQQQ":
            if discount_pct >= (self.p.discount_level4 - h):
                return "TQQQ"
        elif current_role == "QLD":
            if discount_pct >= (self.p.discount_level3 - h):
                return "QLD"
        elif current_role == "QQQ":
            if discount_pct >= (self.p.discount_level2 - h) or discount_pct >= (self.p.discount_level1 - h):
                return "QQQ"

        return None

    def _weight(self, vol_20d: float, role: Optional[str]) -> float:
        if role is None:
            return 0.0
        vol = float(vol_20d)
        floor = float(self.p.min_volatility_floor)
        denom = max(vol, floor, 1e-12)
        w = float(self.p.target_volatility) / denom
        return float(min(1.0, max(0.0, w)))

    def decide(self, i: int, row: np.ndarray, colmap: Dict[str, int], current_role: Optional[str], current_weight: float) -> Decision:
        discount = float(row[colmap["discount_pct"]])
        rsi_w = float(row[colmap["rsi_weekly"]])
        vol = float(row[colmap["vol_20d"]])

        desired = self._tier(discount, rsi_w)

        # Hysteresis: keep current role unless we clearly exit.
        held = self._hysteresis_hold(current_role, discount)
        if held is not None and desired is None:
            desired = held

        w = self._weight(vol, desired)

        reason = "cash"
        if desired is None:
            if rsi_w >= self.p.rsi_weekly_exit:
                reason = "rsi_weekly_exit"
            else:
                reason = "no_discount"
            return Decision(target_role=None, target_weight=0.0, reason=reason)

        # tag reason by tier
        if desired == "TQQQ":
            reason = "discount_L4_3x"
        elif desired == "QLD":
            reason = "discount_L3_2x"
        else:
            reason = "discount_L2_or_L1_1x"

        return Decision(target_role=desired, target_weight=w, reason=reason)
