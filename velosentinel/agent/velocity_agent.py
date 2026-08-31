"""
Velocity-focused agent for burst and impossible-travel risk.
"""
import numpy as np
import pandas as pd

from agent.risk_types import RiskSignal, clamp01, safe_float


class VelocityAgent:
    def __init__(self, warn_velocity=3.0, block_velocity=8.0):
        self.warn_velocity = float(warn_velocity)
        self.block_velocity = float(block_velocity)
        self._fit_signature = None
        self._active_warn_velocity = self.warn_velocity
        self._active_block_velocity = self.block_velocity

    def fit(self, history: pd.DataFrame | None):
        signature = self._signature(history)
        if signature == self._fit_signature:
            return self
        self._active_warn_velocity, self._active_block_velocity = self._adaptive_velocity_bands(history)
        self._fit_signature = signature
        return self

    def assess(self, row, history: pd.DataFrame | None = None) -> RiskSignal:
        row = dict(row)
        if history is not None:
            self.fit(history)
        warn_velocity = self._active_warn_velocity
        block_velocity = self._active_block_velocity
        card_velocity = safe_float(row.get("card_velocity_5min"))
        device_velocity = safe_float(row.get("device_velocity_5min"))
        geo_jump = int(safe_float(row.get("geo_jump_flag")) > 0)

        card_score = self._velocity_score(card_velocity, warn_velocity, block_velocity)
        device_score = self._velocity_score(device_velocity, warn_velocity, block_velocity)
        score = max(card_score, device_score)
        if geo_jump:
            score = clamp01(score + 0.25)

        reason_parts = []
        if card_velocity >= warn_velocity:
            reason_parts.append(f"card velocity {card_velocity:g}/5min")
        if device_velocity >= warn_velocity:
            reason_parts.append(f"device velocity {device_velocity:g}/5min")
        if geo_jump:
            reason_parts.append("impossible geo jump")
        reason = ", ".join(reason_parts) if reason_parts else "Velocity within expected range"

        return RiskSignal(
            source="velocity_agent",
            score=score,
            weight=1.10,
            reason=reason,
            metadata={
                "card_velocity_5min": card_velocity,
                "device_velocity_5min": device_velocity,
                "geo_jump_flag": geo_jump,
                "warn_velocity": warn_velocity,
                "block_velocity": block_velocity,
            },
        )

    def _signature(self, history):
        if not isinstance(history, pd.DataFrame):
            return None
        return (id(history), len(history), tuple(history.columns))

    def _adaptive_velocity_bands(self, history):
        if not isinstance(history, pd.DataFrame) or history.empty:
            return self.warn_velocity, self.block_velocity

        velocity_cols = [
            col for col in ("card_velocity_5min", "device_velocity_5min") if col in history
        ]
        if not velocity_cols:
            return self.warn_velocity, self.block_velocity

        values = pd.concat(
            [pd.to_numeric(history[col], errors="coerce") for col in velocity_cols]
        ).dropna()
        if values.empty:
            return self.warn_velocity, self.block_velocity

        warn = max(self.warn_velocity, float(np.quantile(values, 0.90)))
        block = max(self.block_velocity, float(np.quantile(values, 0.99)), warn + 1.0)
        return warn, block

    def _velocity_score(self, value, warn, block):
        if value <= 1:
            return 0.0
        if value < warn:
            return min(0.30, value / warn * 0.30)
        return clamp01(0.35 + ((value - warn) / max(block - warn, 1.0)) * 0.55)
