"""
Turns raw transaction rows into the model's feature set.
Run standalone: python features/feature_engineering.py
Output: data/features.csv
"""
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "transactions.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "features.csv"


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def add_velocity_feature(df, group_col, out_col, window="5min"):
    """Rolling count of transactions per card/device in a trailing time window."""
    df = df.sort_values("timestamp")
    result = pd.Series(index=df.index, dtype=float)
    for _, group in df.groupby(group_col):
        counts = group.set_index("timestamp")["transaction_id"].rolling(window).count()
        result.loc[group.index] = counts.values
    df[out_col] = result.fillna(0)
    return df


def add_geo_jump_flag(df, speed_threshold_kmh=900):
    """Flags impossible travel speed between consecutive transactions on the same card."""
    df = df.sort_values(["card_id", "timestamp"]).reset_index(drop=True)
    df["prev_lat"] = df.groupby("card_id")["geo_lat"].shift(1)
    df["prev_lon"] = df.groupby("card_id")["geo_lon"].shift(1)
    df["prev_ts"] = df.groupby("card_id")["timestamp"].shift(1)

    dist_km = haversine_km(df["geo_lat"], df["geo_lon"], df["prev_lat"], df["prev_lon"])
    time_hr = (df["timestamp"] - df["prev_ts"]).dt.total_seconds() / 3600
    implied_speed = dist_km / time_hr.replace(0, np.nan)

    df["geo_jump_flag"] = (implied_speed > speed_threshold_kmh).astype(int)
    df["geo_jump_flag"] = df["geo_jump_flag"].fillna(0)
    return df.drop(columns=["prev_lat", "prev_lon", "prev_ts"])


def add_amount_zscore(df):
    stats = df.groupby("merchant_id")["amount"].agg(["mean", "std"]).reset_index()
    df = df.merge(stats, on="merchant_id", how="left")
    merchant_std = df["std"].replace(0, np.nan)
    df["amount_zscore"] = ((df["amount"] - df["mean"]) / merchant_std).fillna(0)
    return df.drop(columns=["mean", "std"])


def add_new_device_flag(df):
    df = df.sort_values("timestamp")
    df["new_device_for_card"] = (~df.duplicated(subset=["card_id", "device_id"], keep="first")).astype(int)
    return df


def add_device_missing_flag(df):
    df["device_missing"] = df["device_id"].isna().astype(int)
    return df


def engineer_features(df):
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = add_device_missing_flag(df)
    df = add_velocity_feature(df, "card_id", "card_velocity_5min")
    df = add_velocity_feature(df, "device_id", "device_velocity_5min")
    df = add_geo_jump_flag(df)
    df = add_amount_zscore(df)
    df = add_new_device_flag(df)
    return df.sort_values("timestamp").reset_index(drop=True)


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_PATH.relative_to(PROJECT_ROOT)}. "
            "Run `python data/generate_synthetic_data.py` first."
        )

    df = pd.read_csv(INPUT_PATH)
    df = engineer_features(df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Engineered features for {len(df)} rows -> {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(df[["card_velocity_5min", "device_velocity_5min", "geo_jump_flag",
              "amount_zscore", "new_device_for_card", "device_missing", "is_fraud"]].describe())


if __name__ == "__main__":
    main()
