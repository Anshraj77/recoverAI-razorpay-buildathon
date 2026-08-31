"""
Behavior agent for amount, card/device novelty, and card-specific drift.
"""
import pandas as pd

from agent.risk_types import RiskSignal, clamp01, safe_float


class BehaviorAgent:
    def __init__(self, min_card_history=3):
        self.min_card_history = int(min_card_history)
        self._fit_signature = None
        self._card_amount_stats = {}

    def fit(self, history: pd.DataFrame | None):
        signature = self._signature(history)
        if signature == self._fit_signature:
            return self

        self._card_amount_stats = {}
        if isinstance(history, pd.DataFrame) and {"card_id", "amount"}.issubset(history.columns):
            frame = history[["card_id", "amount"]].copy()
            frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
            stats = frame.dropna(subset=["card_id", "amount"]).groupby("card_id")["amount"].agg(
                ["count", "mean", "std"]
            )
            self._card_amount_stats = {
                card_id: {
                    "count": int(row["count"]),
                    "mean": float(row["mean"]),
                    "std": 0.0 if pd.isna(row["std"]) else float(row["std"]),
                }
                for card_id, row in stats.iterrows()
            }

        self._fit_signature = signature
        return self

    def assess(self, row, history: pd.DataFrame | None = None) -> RiskSignal:
        row = dict(row)
        if history is not None:
            self.fit(history)
        amount_zscore = abs(safe_float(row.get("amount_zscore")))
        new_device = int(safe_float(row.get("new_device_for_card")) > 0)

        amount_score = clamp01(amount_zscore / 5.0)
        novelty_score = 0.35 if new_device else 0.0
        card_drift_score = self._card_amount_drift(row, history)

        score = max(amount_score, novelty_score, card_drift_score)
        if new_device and amount_score >= 0.50:
            score = clamp01(score + 0.15)

        reason_parts = []
        if amount_score >= 0.35:
            reason_parts.append(f"amount z-score {amount_zscore:.2f}")
        if new_device:
            reason_parts.append("new device for card")
        if card_drift_score >= 0.35:
            reason_parts.append("amount drift from card history")
        reason = ", ".join(reason_parts) if reason_parts else "Behavior within expected range"

        return RiskSignal(
            source="behavior_agent",
            score=score,
            weight=0.95,
            reason=reason,
            metadata={
                "amount_zscore_abs": amount_zscore,
                "new_device_for_card": new_device,
                "card_amount_drift_score": card_drift_score,
            },
        )

    def _card_amount_drift(self, row, history):
        if history is not None:
            self.fit(history)
        if not self._card_amount_stats:
            return 0.0
        card_id = row.get("card_id")
        if pd.isna(card_id):
            return 0.0
        stats = self._card_amount_stats.get(card_id)
        if not stats or stats["count"] < self.min_card_history:
            return 0.0
        std = stats["std"]
        if std <= 0:
            return 0.0

        zscore = abs((safe_float(row.get("amount")) - stats["mean"]) / std)
        return clamp01(zscore / 5.0)

    def _signature(self, history):
        if not isinstance(history, pd.DataFrame):
            return None
        return (id(history), len(history), tuple(history.columns))
