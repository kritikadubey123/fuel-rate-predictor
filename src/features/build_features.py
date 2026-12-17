"""Build leakage-free, per-segment physics and rolling features."""

import numpy as np
import pandas as pd


GPS_FEATURE_COLS = [
    "speed_kmh",
    "speed_ms",
    "speed_sq",
    "speed_cubed",
    "accel_ms2",
    "jerk_ms3",
    "speed_x_accel",
    "is_idle",
    "is_hard_accel",
    "is_hard_brake",
    "speed_roll5_mean",
    "speed_roll5_std",
    "speed_roll15_mean",
    "speed_roll15_std",
    "speed_lag1",
    "speed_lag2",
    "accel_lag1",
    "displacement_l",
    "weight_kg",
]

OBD_FEATURE_COLS = GPS_FEATURE_COLS + ["rpm"]


def get_feature_columns(mode: str = "gps") -> list[str]:
    """Return the exact input feature list for 'gps' or 'obd' mode."""
    if mode == "gps":
        return list(GPS_FEATURE_COLS)
    if mode == "obd":
        return list(OBD_FEATURE_COLS)
    raise ValueError(f"Unknown mode '{mode}'. Use 'gps' or 'obd'.")


def _add_segment_features(seg_df: pd.DataFrame) -> pd.DataFrame:
    """Compute kinematic, rolling, and lag features within one contiguous segment."""
    df = seg_df.sort_values("timestamp").copy()

    # Speed in m/s and aerodynamic powers
    speed_ms = df["speed_kmh"] / 3.6
    df["speed_ms"] = speed_ms
    df["speed_sq"] = speed_ms ** 2
    df["speed_cubed"] = speed_ms ** 3

    # Smooth speed slightly (3s) before taking derivative so GPS jitter doesn't blow up accel
    speed_smooth = speed_ms.rolling(3, min_periods=1).mean()
    df["accel_ms2"] = speed_smooth.diff().fillna(0.0)
    df["jerk_ms3"] = df["accel_ms2"].diff().fillna(0.0)
    df["speed_x_accel"] = speed_ms * df["accel_ms2"]

    # Driving state flags
    df["is_idle"] = (df["speed_kmh"] < 1.0).astype(int)
    df["is_hard_accel"] = (df["accel_ms2"] > 1.5).astype(int)
    df["is_hard_brake"] = (df["accel_ms2"] < -1.5).astype(int)

    # Rolling driving-style context (strictly within this segment)
    df["speed_roll5_mean"] = df["speed_kmh"].rolling(5, min_periods=1).mean()
    df["speed_roll5_std"] = df["speed_kmh"].rolling(5, min_periods=1).std().fillna(0.0)
    df["speed_roll15_mean"] = df["speed_kmh"].rolling(15, min_periods=1).mean()
    df["speed_roll15_std"] = df["speed_kmh"].rolling(15, min_periods=1).std().fillna(0.0)

    # Short lags (strictly within this segment)
    df["speed_lag1"] = df["speed_kmh"].shift(1).bfill()
    df["speed_lag2"] = df["speed_kmh"].shift(2).bfill()
    df["accel_lag1"] = df["accel_ms2"].shift(1).fillna(0.0)

    return df


def build_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Apply per-segment feature engineering across the entire cleaned dataset."""
    if clean_df.empty:
        return clean_df.copy()

    parts = [
        _add_segment_features(seg_df)
        for _, seg_df in clean_df.groupby("segment_id", sort=False)
    ]
    return pd.concat(parts, ignore_index=True)