"""
AI Risk Analyst chatbot with local Ollama support and intent-based offline fallback.
"""
import pandas as pd

from agent.llm_client import LLMResponse, OllamaClient


class AIRiskAnalystChatbot:
    def __init__(self, llm_client: OllamaClient | None = None, use_llm=True):
        self.llm_client = llm_client or OllamaClient()
        self.use_llm = use_llm

    def answer(
        self,
        question: str,
        report=None,
        scored_transactions: pd.DataFrame | None = None,
    ) -> LLMResponse:
        offline_answer = self._offline_answer(question, report, scored_transactions)
        if not self.use_llm:
            return LLMResponse(
                text=offline_answer,
                provider="offline",
                used_fallback=True,
            )

        prompt = (
            "Answer as VeloSentinel's risk analyst. Use only the supplied report "
            "and transaction summary. If facts are missing, say so.\n\n"
            f"question={question}\n"
            f"report={report.to_dict() if hasattr(report, 'to_dict') else report}\n"
            f"summary={self._summary(scored_transactions)}\n"
        )
        response = self.llm_client.generate(prompt)
        if response.used_fallback or not response.text:
            response.text = offline_answer
            response.provider = "offline"
            response.used_fallback = True
        return response

    def _offline_answer(self, question, report, scored_transactions):
        intent = self._intent(question)
        if intent == "why":
            if report is None:
                return "I need an investigation report to explain the transaction risk."
            return report.why_risky
        if intent == "signals":
            if report is None:
                return "I need an investigation report to list key signals."
            return "; ".join(
                f"{signal['source']} scored {signal['score']:.2f}: {signal['reason']}"
                for signal in report.key_signals[:5]
            )
        if intent == "action":
            if report is None:
                return "I need an investigation report to recommend an action."
            return report.recommended_action
        if intent == "confidence":
            if report is None:
                return "I need an investigation report to estimate confidence."
            return f"Confidence is {report.confidence:.2f}."
        if intent == "summary":
            return self._summary(scored_transactions)
        return (
            "I can answer questions about why a transaction is risky, key signals, "
            "recommended action, confidence, or batch decision summary."
        )

    def _intent(self, question):
        text = (question or "").lower()
        if any(term in text for term in ("why", "risky", "reason", "explain")):
            return "why"
        if any(term in text for term in ("signal", "feature", "driver", "factor")):
            return "signals"
        if any(term in text for term in ("action", "recommend", "do next", "block", "approve")):
            return "action"
        if "confidence" in text or "sure" in text:
            return "confidence"
        if any(term in text for term in ("summary", "how many", "count", "batch")):
            return "summary"
        return "help"

    def _summary(self, scored_transactions):
        if not isinstance(scored_transactions, pd.DataFrame) or scored_transactions.empty:
            return "No scored transaction batch was provided."
        decision_col = "unified_decision" if "unified_decision" in scored_transactions else "decision"
        if decision_col not in scored_transactions:
            return f"{len(scored_transactions)} transactions provided, but no decision column was found."
        counts = scored_transactions[decision_col].value_counts().to_dict()
        return f"{len(scored_transactions)} transactions scored: {counts}."
