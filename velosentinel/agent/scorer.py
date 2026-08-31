"""
The agent layer: scores a transaction, applies the threshold, explains the
decision, and handles the one deliberate failure case (missing device_id)
gracefully instead of guessing or crashing.
"""
import joblib
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.audit_log import log_decision

MODEL_PATH = PROJECT_ROOT / "model" / "model.pkl"
FEATURES_PATH = PROJECT_ROOT / "data" / "features.csv"
FEATURES = [
    "card_velocity_5min", "device_velocity_5min", "geo_jump_flag",
    "amount_zscore", "new_device_for_card",
]
THRESHOLD = 0.5

_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Missing {MODEL_PATH.relative_to(PROJECT_ROOT)}. "
                "Run `python model/train.py` first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def fraud_probability(model, features: pd.DataFrame) -> float:
    """Return the probability for class 1 even if sklearn stores class columns differently."""
    class_labels = list(model.classes_)
    probabilities = model.predict_proba(features)[0]
    if 1 not in class_labels:
        return 0.0
    return float(probabilities[class_labels.index(1)])


def is_missing_device(row: dict) -> bool:
    device_missing = row.get("device_missing", 0)
    if pd.isna(device_missing):
        return False
    if int(device_missing) == 1:
        return True
    return "device_id" in row and pd.isna(row["device_id"])


def score_transaction(row: dict) -> dict:
    """
    row must contain the engineered feature columns plus transaction_id
    and device_missing.
    Returns a decision dict: {decision, score, reason}
    """
    if is_missing_device(row):
        # Deliberate failure-handling path -- insufficient signal for the
        # model, so this is routed to a human instead of silently scored.
        result = {
            "decision": "MANUAL_REVIEW",
            "score": None,
            "reason": "device_id missing -- insufficient signal for automated "
                      "scoring, routed to human review rather than guessed.",
        }
        log_decision(row.get("transaction_id", "unknown"), result)
        return result

    model = get_model()
    X = pd.DataFrame([{k: row.get(k, 0) for k in FEATURES}]).fillna(0)
    proba = fraud_probability(model, X)

    if proba >= THRESHOLD:
        top_features = sorted(
            zip(FEATURES, model.feature_importances_), key=lambda x: -x[1]
        )[:3]
        reason = "Escalated -- top risk signals: " + ", ".join(f[0] for f in top_features)
        result = {"decision": "ESCALATE", "score": round(proba, 4), "reason": reason}
    else:
        result = {"decision": "CLEAR", "score": round(proba, 4), "reason": "Below risk threshold"}

    log_decision(row.get("transaction_id", "unknown"), result)
    return result


def score_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Scores every row in a features dataframe, returns results merged in."""
    results = [score_transaction(row) for row in df.to_dict("records")]
    results_df = pd.DataFrame(results)
    return pd.concat([df.reset_index(drop=True), results_df], axis=1)


if __name__ == "__main__":
    df = pd.read_csv(FEATURES_PATH, parse_dates=["timestamp"])
    scored = score_batch(df.tail(200))  # score the most recent 200 as a demo batch
    print(scored["decision"].value_counts())
    print(f"\nSample MANUAL_REVIEW case:")
    manual = scored[scored["decision"] == "MANUAL_REVIEW"]
    if len(manual):
        print(manual[["transaction_id", "decision", "reason"]].head(1).to_string(index=False))
