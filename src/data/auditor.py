"""Generate before/after data-quality audit summaries."""

import pandas as pd


def audit_cleaning(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    """Summarize row counts, vehicles, interpolation rate, and target availability."""
    return {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "rows_removed": int(len(raw_df) - len(clean_df)),
        "vehicles": int(clean_df["vehicle_id"].nunique()) if not clean_df.empty else 0,
        "trips": int(clean_df["trip_id"].nunique()) if not clean_df.empty else 0,
        "segments": int(clean_df["segment_id"].nunique()) if not clean_df.empty else 0,
        "interpolated_speed_pct": round(float(clean_df["speed_is_interpolated"].mean() * 100), 2)
        if "speed_is_interpolated" in clean_df.columns and not clean_df.empty
        else 0.0,
        "usable_target_rows": int((~clean_df["target_is_missing"]).sum())
        if "target_is_missing" in clean_df.columns
        else 0,
    }