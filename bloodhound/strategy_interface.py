from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Protocol
import numpy as np


@dataclass(frozen=True)
class Decision:
    target_role: Optional[str]     # None => cash
    target_weight: float           # 0..1 notional/equity
    reason: str


class Strategy(Protocol):
    def decide(
        self,
        i: int,
        row: np.ndarray,
        colmap: Dict[str, int],
        current_role: Optional[str],
        current_weight: float,
    ) -> Decision:
        ...
