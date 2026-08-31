"""
Live fraud intelligence pipeline.

Connects real-time transactions with the VeloSentinel
AI risk analysis pipeline.
"""

from typing import Any, Dict, Optional

from agent.streaming import LiveTransactionGenerator


class LiveFraudPipeline:
    """
    Coordinates live transaction generation and fraud analysis.
    """

    def __init__(
        self,
        scorer=None,
        orchestrator=None,
    ):
        self.generator = LiveTransactionGenerator()
        self.scorer = scorer
        self.orchestrator = orchestrator
        self.processed_count = 0

    def process_next(self) -> Dict[str, Any]:
        """
        Generate and process one live transaction.
        """

        transaction = self.generator.generate()

        self.processed_count += 1

        result = {
            "transaction": transaction,
            "transaction_id": transaction["transaction_id"],
            "processed_number": self.processed_count,
        }

        # Run ML risk scoring if available
        if self.scorer is not None:
            try:
                score_result = self._run_scorer(transaction)
                result["risk_analysis"] = score_result
            except Exception as exc:
                result["risk_analysis"] = {
                    "status": "error",
                    "message": str(exc),
                }
        else:
            result["risk_analysis"] = self._fallback_risk_score(
                transaction
            )

        # Run multi-agent orchestration if available
        if self.orchestrator is not None:
            try:
                agent_result = self._run_orchestrator(
                    transaction,
                    result["risk_analysis"],
                )
                result["agent_analysis"] = agent_result
            except Exception as exc:
                result["agent_analysis"] = {
                    "status": "unavailable",
                    "message": str(exc),
                }

        return result

    def _run_scorer(
        self,
        transaction: Dict[str, Any],
    ) -> Any:
        """
        Run the configured risk scorer.
        """

        if hasattr(self.scorer, "score"):
            return self.scorer.score(transaction)

        if callable(self.scorer):
            return self.scorer(transaction)

        raise TypeError(
            "Scorer must be callable or provide a score() method"
        )

    def _run_orchestrator(
        self,
        transaction: Dict[str, Any],
        risk_analysis: Any,
    ) -> Any:
        """
        Run the configured AI orchestrator.
        """

        if hasattr(self.orchestrator, "analyze"):
            return self.orchestrator.analyze(
                transaction,
                risk_analysis,
            )

        if hasattr(self.orchestrator, "run"):
            return self.orchestrator.run(
                transaction,
                risk_analysis,
            )

        if callable(self.orchestrator):
            return self.orchestrator(
                transaction,
                risk_analysis,
            )

        raise TypeError(
            "Orchestrator must be callable or provide "
            "an analyze() or run() method"
        )

    @staticmethod
    def _fallback_risk_score(
        transaction: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Basic fallback risk scoring used when the ML model
        is not connected.
        """

        amount = float(transaction.get("amount", 0))

        if amount > 50000:
            risk_score = 0.95
        elif amount > 20000:
            risk_score = 0.75
        elif amount > 10000:
            risk_score = 0.50
        else:
            risk_score = 0.15

        if risk_score < 0.25:
            decision = "CLEAR"
        elif risk_score < 0.50:
            decision = "MONITOR"
        elif risk_score < 0.75:
            decision = "MANUAL_REVIEW"
        else:
            decision = "ESCALATE"

        return {
            "risk_score": risk_score,
            "decision": decision,
            "source": "live_fallback_engine",
        }