from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional
import json


@dataclass
class BloodhoundError(RuntimeError):
    message: str
    details: Optional[Dict[str, Any]] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

    def __str__(self) -> str:
        details_str = json.dumps(self.details, indent=2, sort_keys=True) if self.details else "None"
        return f"[{self.timestamp}] {self.message}\nDetails:\n{details_str}"

    def to_dict(self) -> Dict[str, Any]:
        return {"error": self.message, "details": self.details, "timestamp": self.timestamp}


class DataError(BloodhoundError):
    pass


class ValidationError(BloodhoundError):
    pass


class IntegrityError(BloodhoundError):
    pass


class ExecutionError(BloodhoundError):
    pass
