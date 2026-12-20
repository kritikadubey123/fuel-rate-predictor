"""Adapt raw VED static and dynamic files into a standardized, leakage-free schema."""

from pathlib import Path
import re
import pandas as pd
import yaml

LBS_TO_KG = 0.45359237

def load_schema(config_path: str | Path = "config/data_schema.yaml") -> dict:
    """Load YAML data schema configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
    
def _parse_displacement_l(text: object) -> float | None:
    """Extract numeric engine displacement in litres (e.g. '4-FI 2.0L T/C' -> 2.0)."""
    if not isinstance(text, str):
        return None
    match = re.search(r"(\d+(?:\.\d+)?)\s*L", text, flags=re.IGNORECASE)
    return float(match.group(1)) if match else None

def load_static_ice_vehicles(static_path: str | Path, schema: dict) -> pd.DataFrame:
    """Load static vehicle table, filter to allowed ICE types, and standardize units."""
    df = pd.read_excel(static_path)
    allowed = schema["allowed_vehicle_types"]
    df = df[df["Vehicle Type"].isin(allowed)].copy()
    
    df["displacement_l"] = df["Engine Configuration & Displacement"].apply(_parse_displacement_l)
    weight_lbs = pd.to_numeric(df["Generalized_Weight"], errors="coerce")
    df["weight_kg"] = (weight_lbs * LBS_TO_KG).round(1)
    df["vehicle_class"] = df["Vehicle Class"].replace("NO DATA", pd.NA).astype("string")
    
    return df[["VehId", "vehicle_class", "displacement_l", "weight_kg"]].rename(
        columns={"VehId": "vehicle_id"}
    )

def adapt_ved_dynamic(
    dynamic_paths: list[str | Path],
    static_ice: pd.DataFrame,
    schema: dict,
) -> pd.DataFrame:
    """Load VED CSVs, filter to ICE vehicles, compute target, and drop leaky columns."""
    frames = [pd.read_csv(p) for p in dynamic_paths]
    raw = pd.concat(frames, ignore_index=True)
    
    # Keep only ICE vehicles (inner join drops HEV/PHEV/EV)
    raw = raw.rename(columns={"VehId": "vehicle_id"})
    df = raw.merge(static_ice, on="vehicle_id", how="inner")
    # Build unique trip_id and UTC timestamp
    df["trip_id"] = df["vehicle_id"].astype(str) + "_" + df["Trip"].astype(str)
    epoch = pd.Timestamp(schema["time_alignment"]["ved_epoch_utc"])
    df["timestamp"] = (
        epoch
        + pd.to_timedelta(df["DayNum"], unit="D")
        + pd.to_timedelta(df["Timestamp(ms)"], unit="ms")
    )
    # Compute target fuel_rate_ml_s from MAF[g/sec]
    tgt = schema["target"]
    maf = pd.to_numeric(df[tgt["source_column"]], errors="coerce")
    df[tgt["output_column"]] = (
        maf / (tgt["stoichiometric_afr"] * tgt["fuel_density_g_per_l"])
    ) * 1000.0
    # Rename standard input columns
    df = df.rename(
        columns={
            "Latitude[deg]": "latitude",
            "Longitude[deg]": "longitude",
            "Vehicle Speed[km/h]": "speed_kmh",
            "Engine RPM[RPM]": "rpm",
        }
    )
    # Strictly keep only standardized non-leaky columns
    keep_cols = [
        "vehicle_id",
        "trip_id",
        "timestamp",
        "latitude",
        "longitude",
        "speed_kmh",
        "rpm",
        "vehicle_class",
        "displacement_l",
        "weight_kg",
        tgt["output_column"],
    ]
    return df[keep_cols].sort_values(["trip_id", "timestamp"]).reset_index(drop=True)