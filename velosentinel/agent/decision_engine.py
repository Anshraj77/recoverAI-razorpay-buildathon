"""
Four-level decision engine for upgraded risk assessments.
"""
from agent.adaptive_thresholds import DEFAULT_THRESHOLD_PROFILE
from agent.risk_types import Decision, DecisionResult, ThresholdProfile, clamp01


class DecisionEngine:
    def decide(
        self,
        risk_score,
        thresholds: ThresholdProfile | None = None,
        manual_review_required=False,
        reasons=None,
    ) -> DecisionResult:
        thresholds = thresholds or DEFAULT_THRESHOLD_PROFILE
        score = clamp01(risk_score)
        reasons = [reason for reason in (reasons or []) if reason]

        if manual_review_required:
            return DecisionResult(
                decision=Decision.MANUAL_REVIEW,
                score=score,
                thresholds=thresholds,
                reason=self._reason("Insufficient signal for automated decision", reasons),
            )

        if score < thresholds.approve_below:
            decision = Decision.APPROVE
            summary = "Risk below approve threshold"
        elif score < thresholds.monitor_below:
            decision = Decision.MONITOR
            summary = "Risk requires monitoring"
        elif score < thresholds.manual_review_below:
            decision = Decision.MANUAL_REVIEW
            summary = "Risk requires human review"
        else:
            decision = Decision.BLOCK
            summary = "Risk exceeds block threshold"

        return DecisionResult(
            decision=decision,
            score=score,
            thresholds=thresholds,
            reason=self._reason(summary, reasons),
        )

    def _reason(self, summary, reasons):
        if not reasons:
            return summary
        return f"{summary}: {'; '.join(reasons[:3])}"
