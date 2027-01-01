"""Deterministic simulated transaction dataset; optional external CSV contract."""
import numpy as np
import pandas as pd

FEATURES = ["amount", "account_age_days", "transactions_last_hour",
            "distance_from_usual_km", "new_device", "hour"]
TARGET = "is_anomaly"

def simulate(n=12000, seed=43):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", periods=n, freq="15min")
    latent = rng.random(n) < .045
    age = np.maximum(1, rng.gamma(2, 250, n).astype(int))
    amount = rng.lognormal(3.5, 1, n) * np.where(latent, rng.uniform(1, 5, n), 1)
    velocity = rng.poisson(np.where(latent, 5, 1.3), n)
    distance = rng.exponential(np.where(latent, 200, 25), n)
    device = rng.binomial(1, np.where(latent,.50,.07), n)
    # Latent generated incidents have overlapping distributions; no feature is the label.
    noisy = rng.random(n) < .004
    label = np.logical_xor(latent, noisy).astype(int)
    return validate(pd.DataFrame({"timestamp":t,"amount":amount.round(2),
                         "account_age_days":age, "transactions_last_hour":velocity,
                         "distance_from_usual_km":distance.round(2),"new_device":device,
                         "hour":t.hour,"is_anomaly":label}))

def validate(df):
    cols = ["timestamp", *FEATURES, TARGET]
    if not set(cols).issubset(df.columns):
        raise ValueError(f"Required columns: {cols}")
    df = df[cols].copy()
    df["timestamp"] = pd.to_datetime(df.timestamp, utc=True, errors="raise")
    for col in [*FEATURES,TARGET]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df.isna().any().any() or not np.isfinite(df[FEATURES].to_numpy()).all():
        raise ValueError("Missing or nonfinite values")
    if (df[FEATURES] < 0).any().any() or not df.new_device.isin([0,1]).all() or not df.hour.between(0,23).all():
        raise ValueError("Invalid transaction features")
    if not df[TARGET].isin([0,1]).all() or len(df)<300:
        raise ValueError("Need binary labels and at least 300 rows")
    if df.timestamp.duplicated().any():
        raise ValueError("Timestamps must be unique for deterministic split")
    return df.sort_values("timestamp").reset_index(drop=True)
