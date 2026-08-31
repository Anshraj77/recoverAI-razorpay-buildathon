# VeloSentinel - Architecture & Design Rationale

## 1. Problem

Fraud rings exploit velocity - firing many transactions on a stolen
card/device within a short window before the merchant or issuer can react.
VeloSentinel detects this pattern in real time and escalates only
high-confidence cases, so merchants aren't buried in false alerts.

## 2. Data

Real fraud-labeled transaction data isn't available to student builders, so
VeloSentinel uses a synthetic dataset (`data/generate_synthetic_data.py`):
normal traffic is Poisson-distributed per card/device with stable geo and
merchant-typical amounts; fraud is injected as bursts of 5-15 transactions
on one card/device within minutes, with scattered geo and irregular amounts
- a reasonable proxy for real card-testing and account-takeover patterns.
2% of rows have a missing `device_id`, simulating real-world fingerprinting
gaps.

## 3. Features

| Feature | Fraud signal it captures |
|---|---|
| `card_velocity_5min` | Card testing / stolen-card burst usage |
| `device_velocity_5min` | Compromised device firing multiple cards |
| `geo_jump_flag` | Impossible travel speed between consecutive transactions |
| `amount_zscore` | Amount deviating sharply from a merchant's normal range |
| `new_device_for_card` | First time this card/device pairing is seen |

`device_missing` is **not** a model feature - see Section 5.

## 4. Model

RandomForestClassifier (`class_weight="balanced"`, 200 trees, max_depth=8).
Chosen over a neural net or gradient-boosted alternative because: the
dataset is small, interpretability via feature importances matters more than
marginal accuracy gains, and it trains in seconds - appropriate for a
48-hour build where the model isn't the bottleneck, the pipeline is.

**Split methodology:** time-aware, not random - the model trains on the
earliest 80% of transactions by timestamp and is evaluated on the latest
20%. A random split would let future velocity windows leak into training
and inflate metrics artificially.

## 5. The failure case: missing `device_id`

Rather than imputing a missing device fingerprint or silently scoring on an
incomplete vector, VeloSentinel routes these transactions directly to
`MANUAL_REVIEW` with an explicit reason. This is a deliberate design choice:
an unreliable automated decision on missing data is worse than an honest
"we don't have enough signal here." Excluding these rows from model training
also means the model never has to learn around a constant/degenerate
feature.

## 6. Results (held-out test set)

- Precision: 0.988
- Recall: 0.953
- 1 false positive / 663 test transactions
- Top signals: `geo_jump_flag`, `new_device_for_card`, `card_velocity_5min`

**Cost assumptions (stated explicitly, not hidden):**
- Cost per false positive: INR 50 (est. support-ticket handling cost)
- Value per true positive: INR 5,000 (est. average fraud amount prevented)

These are placeholder assumptions for the demo - in production they'd be
calibrated against Razorpay's actual support-cost and average-fraud-loss
data, and the decision threshold (currently 0.5) would be tuned against the
resulting precision-recall tradeoff rather than left at a default.

## 7. Explainability & audit trail

Every decision (`CLEAR` / `ESCALATE` / `MANUAL_REVIEW`) is logged to
`agent/audit_log.jsonl` with a timestamp and a human-readable reason -
either the top contributing risk features (via global feature importance)
or the manual-review rationale. This satisfies the track's bar: "every
money action explainable, bounded and gated."

## 8. What's next with more time

- Per-instance explainability (SHAP) instead of global feature importance
- Real Razorpay test-mode API integration instead of synthetic data
- Online/streaming scoring instead of batch
- Threshold tuning against real cost data
- A second model class (isolation forest) as an ensemble check on novel
  fraud patterns the supervised model hasn't seen
