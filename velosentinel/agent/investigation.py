"""
AI Fraud Investigation Agent with structured reports and offline fallback.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from agent.explainability import TransactionExplainer
from agent.llm_client import LLMResponse, OllamaClient
from agent.risk_types import RiskAssessment


@dataclass
class InvestigationReport:
    transaction_id: str
    generated_at: str
    risk_score: float
    decision: str
    recommended_action: str
    confidence: float
    why_risky: str
    key_signals: list[dict[str, Any]]
    anomaly_findings: dict[str, Any]
    graph_connections: dict[str, Any]
    feature_explainability: dict[str, Any]
    narrative: str
    ai_provider: str
    fallback_used: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "generated_at": self.generated_at,
            "risk_score": self.risk_score,
            "decision": self.decision,
            "recommended_action": self.recommended_action,
            "confidence": self.confidence,
            "why_risky": self.why_risky,
            "key_signals": self.key_signals,
            "anomaly_findings": self.anomaly_findings,
            "graph_connections": self.graph_connections,
            "feature_explainability": self.feature_explainability,
            "narrative": self.narrative,
            "ai_provider": self.ai_provider,
            "fallback_used": self.fallback_used,
            "metadata": self.metadata,
        }


class AIFraudInvestigationAgent:
    def __init__(
        self,
        llm_client: OllamaClient | None = None,
        explainer: TransactionExplainer | None = None,
        use_llm=True,
    ):
        self.llm_client = llm_client or OllamaClient()
        self.explainer = explainer or TransactionExplainer()
        self.use_llm = use_llm

    def investigate(
        self,
        row,
        assessment: RiskAssessment,
        history: pd.DataFrame | None = None,
    ) -> InvestigationReport:
        row = dict(row)
        signal_dicts = [signal.to_dict() for signal in assessment.signals]
        key_signals = sorted(signal_dicts, key=lambda item: item["score"], reverse=True)[:5]
        anomaly_findings = self._extract_signal(signal_dicts, "isolation_forest")
        graph_connections = self._extract_signal(signal_dicts, "graph_agent")
        explainability = self.explainer.explain(row, background=history)
        recommended_action = self._recommended_action(assessment)
        confidence = self._confidence(assessment, key_signals)
        why_risky = self._why_risky(assessment, key_signals, explainability)

        fallback_narrative = self._offline_narrative(
            assessment,
            why_risky,
            key_signals,
            anomaly_findings,
            graph_connections,
            recommended_action,
            confidence,
        )
        llm_response = self._llm_narrative(
            row,
            assessment,
            why_risky,
            key_signals,
            anomaly_findings,
            graph_connections,
            explainability,
            recommended_action,
            confidence,
            fallback_narrative,
        )

        return InvestigationReport(
            transaction_id=assessment.transaction_id,
            generated_at=datetime.now().isoformat(),
            risk_score=assessment.risk_score,
            decision=assessment.decision_result.decision.value,
            recommended_action=recommended_action,
            confidence=confidence,
            why_risky=why_risky,
            key_signals=key_signals,
            anomaly_findings=anomaly_findings,
            graph_connections=graph_connections,
            feature_explainability=explainability,
            narrative=llm_response.text or fallback_narrative,
            ai_provider=llm_response.provider,
            fallback_used=llm_response.used_fallback,
            metadata={
                "llm_model": llm_response.model,
                "llm_error": llm_response.error,
                "thresholds": assessment.thresholds.to_dict(),
            },
        )

    def _llm_narrative(
        self,
        row,
        assessment,
        why_risky,
        key_signals,
        anomaly_findings,
        graph_connections,
        explainability,
        recommended_action,
        confidence,
        fallback_narrative,
    ) -> LLMResponse:
        if not self.use_llm:
            return LLMResponse(
                text=fallback_narrative,
                provider="offline",
                used_fallback=True,
            )
        prompt = (
            "Write a concise fraud investigation summary for this transaction. "
            "Do not invent facts. Include why it is risky, key signals, anomaly "
            "findings, graph connections, recommended action, and confidence.\n\n"
            f"transaction={row}\n"
            f"risk_score={assessment.risk_score:.4f}\n"
            f"decision={assessment.decision_result.decision.value}\n"
            f"why_risky={why_risky}\n"
            f"key_signals={key_signals}\n"
            f"anomaly_findings={anomaly_findings}\n"
            f"graph_connections={graph_connections}\n"
            f"feature_explainability={explainability}\n"
            f"recommended_action={recommended_action}\n"
            f"confidence={confidence:.2f}\n"
        )
        response = self.llm_client.generate(
            prompt,
            system="You are VeloSentinel's local fraud investigation analyst.",
        )
        if response.used_fallback or not response.text:
            response.text = fallback_narrative
            response.used_fallback = True
            response.provider = "offline"
        return response

    def _why_risky(self, assessment, key_signals, explainability):
        if assessment.risk_score <= 0:
            return "No elevated automated risk signals were found."
        signal_reasons = [
            signal["reason"] for signal in key_signals
            if signal.get("score", 0) > 0 and signal.get("reason")
        ]
        top_features = [
            item["feature"] for item in explainability.get("contributions", [])[:3]
        ]
        parts = signal_reasons[:3]
        if top_features:
            parts.append("top feature drivers: " + ", ".join(top_features))
        return "; ".join(parts) if parts else assessment.decision_result.reason

    def _offline_narrative(
        self,
        assessment,
        why_risky,
        key_signals,
        anomaly_findings,
        graph_connections,
        recommended_action,
        confidence,
    ):
        signal_summary = ", ".join(
            f"{signal['source']}={signal['score']:.2f}" for signal in key_signals[:4]
        )
        anomaly_summary = anomaly_findings.get("reason", "No anomaly signal available")
        graph_summary = graph_connections.get("reason", "No graph signal available")
        return (
            f"Transaction {assessment.transaction_id} is classified as "
            f"{assessment.decision_result.decision.value} with risk score "
            f"{assessment.risk_score:.2f}. Why risky: {why_risky}. Key signals: "
            f"{signal_summary}. Anomaly findings: {anomaly_summary}. Graph connections: "
            f"{graph_summary}. Recommended action: {recommended_action}. "
            f"Confidence: {confidence:.2f}."
        )

    def _extract_signal(self, signals, source):
        for signal in signals:
            if signal.get("source") == source:
                return {
                    "score": signal.get("score", 0.0),
                    "reason": signal.get("reason", ""),
                    "metadata": signal.get("metadata", {}),
                }
        return {"score": 0.0, "reason": "Signal unavailable", "metadata": {}}

    def _recommended_action(self, assessment):
        decision = assessment.decision_result.decision.value
        if decision == "BLOCK":
            return "Block transaction and open fraud-ring review."
        if decision == "MANUAL_REVIEW":
            return "Hold for human review before settlement."
        if decision == "MONITOR":
            return "Approve with elevated monitoring and post-auth checks."
        return "Approve transaction."

    def _confidence(self, assessment, key_signals):
        strong_signal_count = sum(1 for signal in key_signals if signal.get("score", 0) >= 0.60)
        base = 0.45 + abs(assessment.risk_score - 0.50)
        return min(0.99, max(0.35, base + strong_signal_count * 0.08))
