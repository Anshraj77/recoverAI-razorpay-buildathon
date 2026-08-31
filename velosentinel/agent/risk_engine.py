"""
Unified risk scoring engine combining RF, anomaly, velocity, behavior, and graph signals.
"""
import pandas as pd

from agent.adaptive_thresholds import DEFAULT_THRESHOLD_PROFILE
from agent.anomaly import IsolationForestAnomalyDetector
from agent.behavior_agent import BehaviorAgent
from agent.decision_engine import DecisionEngine
from agent.graph_agent import GraphAgent
from agent.risk_types import RiskAssessment, RiskSignal, clamp01
from agent.scorer import FEATURES, get_model, is_missing_device
from agent.velocity_agent import VelocityAgent


class RiskScoringEngine:
    def __init__(
        self,
        rf_model=None,
        decision_engine: DecisionEngine | None = None,
        anomaly_detector: IsolationForestAnomalyDetector | None = None,
        velocity_agent: VelocityAgent | None = None,
        behavior_agent: BehaviorAgent | None = None,
        graph_agent: GraphAgent | None = None,
        include_random_forest=True,
    ):
        self.rf_model = rf_model
        self.decision_engine = decision_engine or DecisionEngine()
        self.anomaly_detector = anomaly_detector or IsolationForestAnomalyDetector()
        self.velocity_agent = velocity_agent or VelocityAgent()
        self.behavior_agent = behavior_agent or BehaviorAgent()
        self.graph_agent = graph_agent or GraphAgent()
        self.include_random_forest = include_random_forest
        self._fit_signature = None

    def fit(self, history: pd.DataFrame):
        if history is None or history.empty:
            return self
        signature = (id(history), len(history), tuple(history.columns))
        if signature == self._fit_signature:
            return self
        self.velocity_agent.fit(history)
        self.behavior_agent.fit(history)
        self.anomaly_detector.fit(history)
        self.graph_agent.fit(history)
        self._fit_signature = signature
        return self

    def collect_signals(self, row, history: pd.DataFrame | None = None) -> list[RiskSignal]:
        row = dict(row)
        signals = [
            self.random_forest_signal(row),
            self.velocity_agent.assess(row, history=history),
            self.behavior_agent.assess(row, history=history),
            self.anomaly_detector.assess(row),
            self.graph_agent.assess(row, history=history),
        ]
        return signals

    def score_transaction(
        self,
        row,
        history: pd.DataFrame | None = None,
        threshold_profile=None,
    ) -> RiskAssessment:
        return self.score_batch(
            pd.DataFrame([dict(row)]),
            history=history,
            threshold_profile=threshold_profile,
        )[0]

    def score_batch(
        self,
        df: pd.DataFrame,
        history: pd.DataFrame | None = None,
        threshold_profile=None,
    ) -> list[RiskAssessment]:
        if df is None:
            raise ValueError("score_batch requires a dataframe")
        if history is not None:
            self.fit(history)

        thresholds = threshold_profile or DEFAULT_THRESHOLD_PROFILE
        rows = df.to_dict("records")
        rf_signals = self.random_forest_signals_for_frame(df)
        anomaly_signals = self.anomaly_detector.assess_frame(df)

        assessments = []
        for idx, row in enumerate(rows):
            signals = [
                rf_signals[idx],
                self.velocity_agent.assess(row, history=history),
                self.behavior_agent.assess(row, history=history),
                anomaly_signals[idx],
                self.graph_agent.assess(row, history=history),
            ]
            assessments.append(self._assessment_from_signals(row, signals, thresholds))
        return assessments

    def _assessment_from_signals(self, row, signals, thresholds):
        risk_score = self.aggregate_signals(signals)
        manual_required = is_missing_device(row)
        top_reasons = [
            signal.reason for signal in sorted(signals, key=lambda item: item.score, reverse=True)
            if signal.score > 0
        ]
        decision_result = self.decision_engine.decide(
            risk_score,
            thresholds=thresholds,
            manual_review_required=manual_required,
            reasons=top_reasons,
        )

        return RiskAssessment(
            transaction_id=str(row.get("transaction_id", "unknown")),
            risk_score=risk_score,
            decision_result=decision_result,
            signals=signals,
            thresholds=thresholds,
        )

    def aggregate_signals(self, signals: list[RiskSignal]) -> float:
        weighted = [signal for signal in signals if signal.weight > 0]
        if not weighted:
            return 0.0
        total_weight = sum(signal.weight for signal in weighted)
        if total_weight <= 0:
            return 0.0
        return clamp01(sum(signal.score * signal.weight for signal in weighted) / total_weight)

    def random_forest_signal(self, row) -> RiskSignal:
        return self.random_forest_signals_for_frame(pd.DataFrame([dict(row)]))[0]

    def random_forest_signals_for_frame(self, df: pd.DataFrame) -> list[RiskSignal]:
        if not self.include_random_forest:
            return [
                RiskSignal(
                    source="random_forest",
                    score=0.0,
                    weight=0.0,
                    reason="Random Forest signal disabled",
                )
                for _ in range(len(df))
            ]

        model = self.rf_model
        if model is None:
            try:
                model = get_model()
            except FileNotFoundError:
                return [
                    RiskSignal(
                        source="random_forest",
                        score=0.0,
                        weight=0.0,
                        reason="Random Forest model unavailable",
                    )
                    for _ in range(len(df))
                ]

        rows = df.to_dict("records")
        scoreable_indices = [
            idx for idx, row in enumerate(rows) if not is_missing_device(row)
        ]
        signals = [
            RiskSignal(
                source="random_forest",
                score=0.0,
                weight=0.0,
                reason="Random Forest skipped because device_id is missing",
            )
            if is_missing_device(row) else None
            for row in rows
        ]
        if not scoreable_indices:
            return signals

        X = pd.DataFrame([
            {feature: rows[idx].get(feature, 0) for feature in FEATURES}
            for idx in scoreable_indices
        ]).fillna(0)
        class_labels = list(model.classes_)
        if 1 not in class_labels:
            probabilities = [0.0 for _ in scoreable_indices]
        else:
            probabilities = model.predict_proba(X)[:, class_labels.index(1)]

        for idx, probability in zip(scoreable_indices, probabilities):
            probability = float(probability)
            signals[idx] = RiskSignal(
                source="random_forest",
                score=probability,
                weight=1.30,
                reason=f"Random Forest fraud probability {probability:.3f}",
                metadata={"probability": probability},
            )
        return signals
