"""
Isolation Forest anomaly detection for engineered transaction features.
"""
import pandas as pd
from sklearn.ensemble import IsolationForest

from agent.risk_types import RiskSignal, clamp01, safe_float
from agent.scorer import FEATURES


class IsolationForestAnomalyDetector:
    def __init__(self, features=None, contamination=0.05, random_state=42, min_samples=10):
        self.features = list(features or FEATURES)
        self.contamination = contamination
        self.random_state = random_state
        self.min_samples = int(min_samples)
        self.model = None
        self._train_min = 0.0
        self._train_max = 1.0

    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    def fit(self, df: pd.DataFrame):
        if df is None or len(df) < self.min_samples:
            self.model = None
            return self

        X = self._frame(df)
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
        )
        self.model.fit(X)

        raw_risk = -self.model.decision_function(X)
        self._train_min = float(raw_risk.min())
        self._train_max = float(raw_risk.max())
        if self._train_min == self._train_max:
            self._train_max = self._train_min + 1.0
        return self

    def assess(self, row) -> RiskSignal:
        if not self.is_fitted:
            return RiskSignal(
                source="isolation_forest",
                score=0.0,
                weight=0.0,
                reason="Isolation Forest not fitted; anomaly signal skipped",
            )

        X = self._frame(pd.DataFrame([dict(row)]))
        raw_risk = -float(self.model.decision_function(X)[0])
        score = (raw_risk - self._train_min) / (self._train_max - self._train_min)
        score = clamp01(score)
        feature_pressure = self._feature_pressure(dict(row))
        score = max(score, feature_pressure)
        is_outlier = int(self.model.predict(X)[0]) == -1
        if is_outlier:
            score = max(score, 0.60)

        if is_outlier:
            reason = "Isolation Forest outlier"
        elif feature_pressure >= 0.50:
            reason = "Isolation Forest feature-pressure anomaly"
        else:
            reason = "Isolation Forest inlier"
        return RiskSignal(
            source="isolation_forest",
            score=score,
            weight=0.85,
            reason=reason,
            metadata={"raw_risk": raw_risk, "is_outlier": is_outlier},
        )

    def assess_frame(self, df: pd.DataFrame) -> list[RiskSignal]:
        if not self.is_fitted:
            return [
                RiskSignal(
                    source="isolation_forest",
                    score=0.0,
                    weight=0.0,
                    reason="Isolation Forest not fitted; anomaly signal skipped",
                )
                for _ in range(len(df))
            ]

        X = self._frame(df)
        raw_risks = -self.model.decision_function(X)
        predictions = self.model.predict(X)
        signals = []
        for raw_risk, prediction, row in zip(raw_risks, predictions, df.to_dict("records")):
            score = (float(raw_risk) - self._train_min) / (self._train_max - self._train_min)
            feature_pressure = self._feature_pressure(row)
            score = max(clamp01(score), feature_pressure)
            is_outlier = int(prediction) == -1
            if is_outlier:
                score = max(score, 0.60)

            if is_outlier:
                reason = "Isolation Forest outlier"
            elif feature_pressure >= 0.50:
                reason = "Isolation Forest feature-pressure anomaly"
            else:
                reason = "Isolation Forest inlier"
            signals.append(RiskSignal(
                source="isolation_forest",
                score=score,
                weight=0.85,
                reason=reason,
                metadata={"raw_risk": float(raw_risk), "is_outlier": is_outlier},
            ))
        return signals

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df.reindex(columns=self.features, fill_value=0)
        return frame.apply(pd.to_numeric, errors="coerce").fillna(0)

    def _feature_pressure(self, row) -> float:
        pressures = [
            safe_float(row.get("card_velocity_5min")) / 20.0,
            safe_float(row.get("device_velocity_5min")) / 20.0,
            abs(safe_float(row.get("amount_zscore"))) / 10.0,
            0.60 if safe_float(row.get("geo_jump_flag")) > 0 else 0.0,
            0.30 if safe_float(row.get("new_device_for_card")) > 0 else 0.0,
        ]
        return clamp01(max(pressures))
