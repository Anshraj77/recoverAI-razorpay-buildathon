"""
Shared types for VeloSentinel's upgraded backend risk layer.
"""
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any


class Decision(str, Enum):
    APPROVE = "APPROVE"
    MONITOR = "MONITOR"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    BLOCK = "BLOCK"


def clamp01(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return min(1.0, max(0.0, number))


def safe_float(value, default=0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


@dataclass
class RiskSignal:
    source: str
    score: float
    reason: str
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.score = clamp01(self.score)
        self.weight = max(0.0, safe_float(self.weight))
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "score": self.score,
            "weight": self.weight,
            "reason": self.reason,
            "metadata": self.metadata,
        }


@dataclass
class ThresholdProfile:
    approve_below: float = 0.25
    monitor_below: float = 0.50
    manual_review_below: float = 0.75
    source: str = "default"

    def __post_init__(self):
        self.approve_below = clamp01(self.approve_below)
        self.monitor_below = clamp01(self.monitor_below)
        self.manual_review_below = clamp01(self.manual_review_below)
        if not self.approve_below < self.monitor_below < self.manual_review_below:
            raise ValueError("Thresholds must be ordered: approve < monitor < manual_review.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "approve_below": self.approve_below,
            "monitor_below": self.monitor_below,
            "manual_review_below": self.manual_review_below,
            "block_at_or_above": self.manual_review_below,
            "source": self.source,
        }


@dataclass
class DecisionResult:
    decision: Decision
    reason: str
    score: float
    thresholds: ThresholdProfile

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reason": self.reason,
            "score": self.score,
            "thresholds": self.thresholds.to_dict(),
        }


@dataclass
class RiskAssessment:
    transaction_id: str
    risk_score: float
    decision_result: DecisionResult
    signals: list[RiskSignal]
    thresholds: ThresholdProfile

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "risk_score": self.risk_score,
            "decision": self.decision_result.decision.value,
            "reason": self.decision_result.reason,
            "thresholds": self.thresholds.to_dict(),
            "signals": [signal.to_dict() for signal in self.signals],
        }
