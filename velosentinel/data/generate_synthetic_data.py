"""
Generates synthetic Razorpay-style transaction data with injected fraud
velocity bursts, for VeloSentinel training/testing.
Run: python data/generate_synthetic_data.py
Output: data/transactions.csv
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import uuid

np.random.seed(42)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "transactions.csv"
N_CARDS = 500
N_DEVICES = 500
N_MERCHANTS = 50


def generate_normal_transactions(n=3000):
    rows = []
    for _ in range(n):
        card_id = f"card_{np.random.randint(1, N_CARDS + 1)}"
        device_id = f"dev_{np.random.randint(1, N_DEVICES + 1)}"
        base_lat = 12.97 + np.random.randn() * 0.5
        base_lon = 77.59 + np.random.randn() * 0.5
        rows.append({
            "transaction_id": str(uuid.uuid4()),
            "timestamp": datetime.now() - timedelta(minutes=int(np.random.randint(0, 10000))),
            "card_id": card_id,
            "device_id": device_id,
            "ip": f"192.168.{np.random.randint(0, 255)}.{np.random.randint(0, 255)}",
            "geo_lat": base_lat,
            "geo_lon": base_lon,
            "amount": round(max(50, np.random.normal(1500, 800)), 2),
            "merchant_id": f"merch_{np.random.randint(1, N_MERCHANTS + 1)}",
            "is_fraud": 0,
        })
    return rows


def generate_fraud_bursts(n_bursts=40):
    rows = []
    for _ in range(n_bursts):
        card_id = f"card_{np.random.randint(1, N_CARDS + 1)}"
        device_id = f"dev_{np.random.randint(1, N_DEVICES + 1)}"
        start = datetime.now() - timedelta(minutes=int(np.random.randint(0, 10000)))
        burst_size = np.random.randint(5, 15)
        for i in range(burst_size):
            rows.append({
                "transaction_id": str(uuid.uuid4()),
                "timestamp": start + timedelta(seconds=int(i * np.random.randint(5, 60))),
                "card_id": card_id,
                "device_id": device_id,
                "ip": f"10.0.{np.random.randint(0, 255)}.{np.random.randint(0, 255)}",
                "geo_lat": 12.97 + np.random.randn() * 10,   # scattered / impossible geo jumps
                "geo_lon": 77.59 + np.random.randn() * 10,
                "amount": float(np.random.choice([9999, 50, 4999, 19999])),
                "merchant_id": f"merch_{np.random.randint(1, N_MERCHANTS + 1)}",
                "is_fraud": 1,
            })
    return rows


def inject_missing_device(df, frac=0.02):
    """Simulates the one real-world failure case: missing device fingerprint."""
    idx = df.sample(frac=frac, random_state=42).index
    df.loc[idx, "device_id"] = None
    return df


def main():
    df = pd.DataFrame(generate_normal_transactions() + generate_fraud_bursts())
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = inject_missing_device(df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df)} transactions "
          f"({df['is_fraud'].sum()} fraud, {df['device_id'].isna().sum()} missing device_id)")


if __name__ == "__main__":
    main()
