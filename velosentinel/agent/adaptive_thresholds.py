"""
Adaptive thresholding for the four-level risk decision engine.
"""

from typing import Optional

import numpy as np
import pandas as pd

from agent.risk_types import ThresholdProfile, clamp01


DEFAULT_THRESHOLD_PROFILE = ThresholdProfile(
    approve_below=0.25,
    monitor_below=0.50,
    manual_review_below=0.75,
    source="default",
)


class AdaptiveThresholds:
    """
    Builds threshold profiles from recent risk-score distributions.

    The default profile is used until enough history is available.
    With history, thresholds adapt to the observed risk distribution.
    """

    def __init__(
        self,
        base_profile: Optional[ThresholdProfile] = None,
        min_rows: int = 50,
    ):
        self.base_profile = base_profile or DEFAULT_THRESHOLD_PROFILE
        self.min_rows = int(min_rows)

    def default(self) -> ThresholdProfile:
        """Return the default threshold profile."""
        return self.base_profile

    def from_history(
        self,
        history,
        score_col: str = "risk_score",
        label_col: str = "is_fraud",
    ) -> ThresholdProfile:
        """
        Build adaptive thresholds from historical transaction risk scores.
        """

        scores = self._extract_scores(history, score_col)

        if len(scores) < self.min_rows:
            return self.base_profile

        approve = float(np.quantile(scores, 0.55))
        monitor = float(np.quantile(scores, 0.80))
        manual = float(np.quantile(scores, 0.93))

        approve = self._bounded(approve, 0.15, 0.35)

        monitor = self._bounded(
            monitor,
            max(approve + 0.08, 0.35),
            0.65,
        )

        manual = self._bounded(
            manual,
            max(monitor + 0.08, 0.60),
            0.90,
        )

        fraud_rate = self._fraud_rate(history, label_col)

        if fraud_rate is not None:
            adjustment = self._bounded(
                (fraud_rate - 0.10) * 0.40,
                -0.05,
                0.08,
            )

            approve -= adjustment / 2
            monitor -= adjustment
            manual -= adjustment

        approve, monitor, manual = self._ordered(
            approve,
            monitor,
            manual,
        )

        return ThresholdProfile(
            approve_below=approve,
            monitor_below=monitor,
            manual_review_below=manual,
            source=f"adaptive:n={len(scores)}",
        )

    def _extract_scores(
        self,
        history,
        score_col: str,
    ) -> pd.Series:
        """Extract and normalize risk scores from history."""

        if history is None:
            return pd.Series(dtype=float)

        if isinstance(history, pd.DataFrame):
            if score_col not in history.columns:
                return pd.Series(dtype=float)

            values = history[score_col]
        else:
            values = history

        numeric_values = pd.to_numeric(
            pd.Series(values),
            errors="coerce",
        )

        return numeric_values.dropna().map(clamp01)

    def _fraud_rate(
        self,
        history,
        label_col: str,
    ) -> Optional[float]:
        """Calculate fraud rate from historical labeled data."""

        if not isinstance(history, pd.DataFrame):
            return None

        if label_col not in history.columns:
            return None

        labels = pd.to_numeric(
            history[label_col],
            errors="coerce",
        ).dropna()

        if labels.empty:
            return None

        return float(labels.mean())

    def _ordered(
        self,
        approve: float,
        monitor: float,
        manual: float,
    ):
        """Ensure thresholds remain correctly ordered."""

        approve = self._bounded(
            approve,
            0.05,
            0.70,
        )

        monitor = self._bounded(
            monitor,
            approve + 0.05,
            0.85,
        )

        manual = self._bounded(
            manual,
            monitor + 0.05,
            0.98,
        )

        return approve, monitor, manual

    @staticmethod
    def _bounded(
        value: float,
        low: float,
        high: float,
    ) -> float:
        """Clamp value between low and high."""

        return min(
            high,
            max(low, float(value)),
        )