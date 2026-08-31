"""
Multi-agent orchestrator for the upgraded backend intelligence layer.
"""
import json

import pandas as pd

from agent.adaptive_thresholds import AdaptiveThresholds
from agent.risk_engine import RiskScoringEngine


class MultiAgentOrchestrator:
    def __init__(
        self,
        risk_engine: RiskScoringEngine | None = None,
        threshold_provider: AdaptiveThresholds | None = None,
    ):
        self.risk_engine = risk_engine or RiskScoringEngine()
        self.threshold_provider = threshold_provider or AdaptiveThresholds()
        self.threshold_profile = self.threshold_provider.default()
        self.history = None

    def fit(self, history: pd.DataFrame):
        self.history = history.copy() if history is not None else None
        if self.history is not None:
            self.risk_engine.fit(self.history)
        return self

    def score_transaction(self, row, history: pd.DataFrame | None = None):
        if history is not None:
            self.fit(history)
            profile = self._profile_from_scored_history(history)
        else:
            profile = self.threshold_profile
        return self.risk_engine.score_transaction(
            row,
            history=self.history,
            threshold_profile=profile,
        )

    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None:
            raise ValueError("score_batch requires a dataframe")
        if df.empty:
            result = df.copy()
            result["unified_risk_score"] = []
            result["unified_decision"] = []
            result["unified_reason"] = []
            result["threshold_source"] = []
            result["agent_signals"] = []
            return result

        self.fit(df)
        first_pass = self.risk_engine.score_batch(
            df,
            history=self.history,
            threshold_profile=self.threshold_provider.default(),
        )
        scored_history = df.copy()
        scored_history["risk_score"] = [assessment.risk_score for assessment in first_pass]
        self.threshold_profile = self.threshold_provider.from_history(scored_history)

        final_assessments = self.risk_engine.score_batch(
            df,
            history=self.history,
            threshold_profile=self.threshold_profile,
        )

        result = df.reset_index(drop=True).copy()
        result["unified_risk_score"] = [
            assessment.risk_score for assessment in final_assessments
        ]
        result["unified_decision"] = [
            assessment.decision_result.decision.value for assessment in final_assessments
        ]
        result["unified_reason"] = [
            assessment.decision_result.reason for assessment in final_assessments
        ]
        result["threshold_source"] = [
            assessment.thresholds.source for assessment in final_assessments
        ]
        result["agent_signals"] = [
            json.dumps([signal.to_dict() for signal in assessment.signals])
            for assessment in final_assessments
        ]
        return result

    def _profile_from_scored_history(self, history):
        if "risk_score" in history:
            return self.threshold_provider.from_history(history)
        return self.threshold_profile
