"""Shared inference pipeline used by both tests and the Streamlit web app."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.data.ved_adapter import load_schema
from src.data.preprocessor import preprocess_trips
from src.data.auditor import audit_cleaning
from src.features.build_features import build_features


# EPA standard for gasoline: 8,887 g CO2 / US gallon = ~2,348 g CO2 / litre
CO2_G_PER_LITRE = 2348.0


def load_model_bundle(mode: str = "gps", models_dir: str | Path = "models") -> dict:
    """Load saved LightGBM model bundle ('gps' or 'obd')."""
    path = Path(models_dir) / f"lgbm_{mode}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def _normalize_input_trip(raw_df: pd.DataFrame, displacement_l: float, weight_kg: float) -> pd.DataFrame:
    """Ensure uploaded trip DataFrame has standard required columns."""
    df = raw_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if "vehicle_id" not in df.columns:
        df["vehicle_id"] = 0
    if "trip_id" not in df.columns:
        df["trip_id"] = "uploaded_trip"
    if "displacement_l" not in df.columns:
        df["displacement_l"] = displacement_l
    if "weight_kg" not in df.columns:
        df["weight_kg"] = weight_kg
    if "vehicle_class" not in df.columns:
        df["vehicle_class"] = "Car"
    return df


def predict_trip(
    raw_df: pd.DataFrame,
    mode: str = "gps",
    petrol_price_inr: float = 100.0,
    displacement_l: float = 1.5,
    weight_kg: float = 1300.0,
    models_dir: str | Path = "models",
) -> dict:
    """Clean a trip, engineer features, predict fuel/CO2, and return KPIs + audit."""
    schema = load_schema()
    standardized = _normalize_input_trip(raw_df, displacement_l=displacement_l, weight_kg=weight_kg)
    clean_df = preprocess_trips(standardized, schema)
    if clean_df.empty:
        raise ValueError("Trip has fewer than 30 valid 1-second rows after cleaning.")

    feat_df = build_features(clean_df)
    bundle = load_model_bundle(mode=mode, models_dir=models_dir)
    feature_cols = bundle["feature_cols"]

    missing_cols = [c for c in feature_cols if c not in feat_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for '{mode}' mode: {missing_cols}")

    pred_ml_s = np.clip(bundle["model"].predict(feat_df[feature_cols]), 0.0, None)
    feat_df["pred_fuel_ml_s"] = pred_ml_s
    feat_df["cumulative_fuel_l"] = feat_df["pred_fuel_ml_s"].cumsum() / 1000.0
    feat_df["pred_co2_g_s"] = (feat_df["pred_fuel_ml_s"] / 1000.0) * CO2_G_PER_LITRE

    # Compute trip KPIs (1 row = 1 second at 1 Hz)
    total_fuel_l = float(feat_df["pred_fuel_ml_s"].sum() / 1000.0)
    distance_km = float(feat_df["speed_ms"].sum() / 1000.0)
    l_per_100km = (total_fuel_l / distance_km * 100.0) if distance_km > 0.1 else 0.0
    km_per_l = (distance_km / total_fuel_l) if total_fuel_l > 0 else 0.0
    co2_kg = total_fuel_l * (CO2_G_PER_LITRE / 1000.0)
    co2_g_per_km = (co2_kg * 1000.0 / distance_km) if distance_km > 0.1 else 0.0

    kpis = {
        "duration_min": round(len(feat_df) / 60.0, 1),
        "distance_km": round(distance_km, 2),
        "total_fuel_l": round(total_fuel_l, 3),
        "l_per_100km": round(l_per_100km, 2),
        "km_per_l": round(km_per_l, 2),
        "fuel_cost_inr": round(total_fuel_l * petrol_price_inr, 2),
        "co2_kg": round(co2_kg, 2),
        "co2_g_per_km": round(co2_g_per_km, 1),
        "idle_pct": round(float(feat_df["is_idle"].mean() * 100.0), 1),
        "hard_events": int((feat_df["is_hard_accel"] + feat_df["is_hard_brake"]).sum()),
    }

    return {
        "series": feat_df,
        "kpis": kpis,
        "audit": audit_cleaning(standardized, clean_df),
    }