from agent.live_pipeline import LiveFraudPipeline


def test_live_pipeline_generates_transaction():

    pipeline = LiveFraudPipeline()

    result = pipeline.process_next()

    assert result is not None
    assert "transaction" in result
    assert "transaction_id" in result
    assert "risk_analysis" in result


def test_live_pipeline_has_decision():

    pipeline = LiveFraudPipeline()

    result = pipeline.process_next()

    risk_analysis = result["risk_analysis"]

    assert "risk_score" in risk_analysis
    assert "decision" in risk_analysis

    assert risk_analysis["decision"] in [
        "CLEAR",
        "MONITOR",
        "MANUAL_REVIEW",
        "ESCALATE",
    ]