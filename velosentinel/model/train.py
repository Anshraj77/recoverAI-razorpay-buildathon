"""
Trains the fraud classifier on a TIME-AWARE split (not random) to avoid
leaking future velocity patterns into training.
Run: python model/train.py
Output: model/model.pkl, prints precision/recall/cost report
"""
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, confusion_matrix, classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_ROOT / "data" / "features.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "model.pkl"

# NOTE: device_missing is intentionally NOT a model feature. Rows missing
# device_id are routed straight to manual review by the agent layer (see
# agent/scorer.py) before they ever reach the model, so the model only ever
# sees complete feature vectors. Keep this list identical to agent/scorer.py.
FEATURES = [
    "card_velocity_5min", "device_velocity_5min", "geo_jump_flag",
    "amount_zscore", "new_device_for_card",
]

# State cost assumptions explicitly -- defend these numbers in the panel review
COST_PER_FALSE_POSITIVE = 50      # e.g. support-ticket handling cost, in INR
VALUE_PER_TRUE_POSITIVE = 5000    # e.g. average fraud amount prevented, in INR
DECISION_THRESHOLD = 0.5          # tune this against the precision-recall tradeoff


def main():
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing {FEATURES_PATH.relative_to(PROJECT_ROOT)}. "
            "Run `python data/generate_synthetic_data.py` and "
            "`python features/feature_engineering.py` first."
        )

    df = pd.read_csv(FEATURES_PATH, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # rows with missing device_id are handled by the rule-based fallback in the
    # agent layer, not the model -- exclude them from training so the model
    # only ever sees complete feature vectors
    model_df = df[df["device_missing"] == 0].copy()
    if len(model_df) < 2:
        raise ValueError("Need at least two scoreable rows to train and test the model.")
    if model_df["is_fraud"].nunique() < 2:
        raise ValueError("Training data must contain both legit and fraud rows.")

    split_idx = int(len(model_df) * 0.8)
    train_df, test_df = model_df.iloc[:split_idx], model_df.iloc[split_idx:]
    if train_df.empty or test_df.empty:
        raise ValueError("Time-aware split produced an empty train or test set.")
    if train_df["is_fraud"].nunique() < 2:
        raise ValueError("Training split must contain both legit and fraud rows.")

    X_train, y_train = train_df[FEATURES].fillna(0), train_df["is_fraud"]
    X_test, y_test = test_df[FEATURES].fillna(0), test_df["is_fraud"]

    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, max_depth=8
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= DECISION_THRESHOLD).astype(int)

    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()

    fp_cost = fp * COST_PER_FALSE_POSITIVE
    tp_value = tp * VALUE_PER_TRUE_POSITIVE

    print("=== VeloSentinel - Held-out Test Set Report ===")
    print(f"Train size: {len(train_df)} | Test size: {len(test_df)}")
    print(f"Precision: {precision:.3f} | Recall: {recall:.3f}")
    print(f"Confusion matrix: TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"False-positive cost: INR {fp_cost} | True-positive value saved: INR {tp_value}")
    print()
    print(classification_report(
        y_test,
        preds,
        labels=[0, 1],
        target_names=["legit", "fraud"],
        zero_division=0,
    ))
    print("Feature importances:")
    for feat, imp in sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {feat}: {imp:.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model -> {MODEL_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
