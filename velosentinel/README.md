# VeloSentinel - Real-Time Transaction Velocity Fraud Detector

Razorpay AI Buildathon 2026 - Track 2: AI Risk Manager

Detects abnormal transaction velocity patterns (rapid same-card/device
bursts, impossible geo jumps, new-device risk) to catch fraud rings before
settlement, while minimizing false-positive cost for legitimate high-frequency
merchants. Every decision is logged with a human-readable reason. Transactions
with insufficient signal (missing device fingerprint) are routed to manual
review instead of guessed.

## Setup

```bash
pip install -r requirements.txt
```

On Windows/Anaconda, if `python` is not on your PATH, either activate your
environment first or prefix commands with Conda:

```bash
conda run -n base python data/generate_synthetic_data.py
```

## Run the full pipeline

```bash
# 1. Generate synthetic transaction data
python data/generate_synthetic_data.py

# 2. Engineer features
python features/feature_engineering.py

# 3. Train the model (prints precision/recall/cost report)
python model/train.py

# 4. Test the agent scorer on a sample batch
python agent/scorer.py

# 5. Launch the interactive dashboard
streamlit run app/dashboard.py
```

## Results (held-out test set, synthetic data)

- Precision: 0.988
- Recall: 0.953
- 1 false positive out of 663 test transactions
- Top risk signals: geo_jump_flag, new_device_for_card, card_velocity_5min

## Architecture

See `docs/architecture.md` for the full design rationale, feature
justifications, and cost-assumption disclosures.

## The one handled failure case

Transactions missing a `device_id` (2% of data, simulating real-world
fingerprinting gaps) are **not** scored by the model - they're routed to
`MANUAL_REVIEW` with an explicit reason, because scoring on an incomplete
feature vector would produce an unreliable and unexplainable decision.

## Project structure

```
velosentinel/
|-- data/generate_synthetic_data.py   # synthetic transaction generator
|-- features/feature_engineering.py   # velocity, geo-jump, z-score features
|-- model/train.py                    # time-aware train/test split + RF classifier
|-- agent/scorer.py                   # decision + explanation layer
|-- agent/audit_log.py                # append-only audit trail
|-- app/dashboard.py                  # Streamlit demo UI
`-- docs/architecture.md              # design doc for the panel review
```
<img width="1919" height="876" alt="Screenshot 2026-08-31 214114" src="https://github.com/user-attachments/assets/74bf60e8-543e-4395-9af1-edefb9cdabf0" />
<img width="1884" height="872" alt="Screenshot 2026-08-31 214150" src="https://github.com/user-attachments/assets/2f0ae9a2-e2fb-46bc-bef7-d5ca03b90f3b" />

