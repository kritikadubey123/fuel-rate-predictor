"""Clean sensor bounds, align trips to 1 Hz, and split across large gaps."""
import numpy as np
import pandas as pd

def mask_out_of_bounds(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Replace physically impossible sensor or target values with NaN."""
    out = df.copy()
    bounds = schema["sensor_bounds"]
    for col, limits in bounds.items():
        if col in out.columns:
            invalid = (out[col] < limits["min"]) | (out[col] > limits["max"])
            out.loc[invalid, col] = np.nan
            
    tgt = schema["target"]
    tgt_col = tgt["output_column"]
    if tgt_col in out.columns:
        invalid_tgt = (out[tgt_col] < tgt["min_valid_ml_s"]) | (out[tgt_col] > tgt["max_valid_ml_s"])
        out.loc[invalid_tgt, tgt_col] = np.nan
        
    return out

def _assign_segments(is_missing: pd.Series, max_gap_s: int) -> pd.Series:
    """Increment segment ID whenever consecutive missing rows exceed max_gap_s."""
    # Group consecutive True/False runs
    run_id = (is_missing != is_missing.shift()).cumsum()
    run_lengths = is_missing.groupby(run_id).transform("sum")
    is_big_gap = is_missing & (run_lengths > max_gap_s)
    return is_big_gap.cumsum()

def _preprocess_single_trip(trip_df: pd.DataFrame, max_gap_s: int, min_rows: int) -> pd.DataFrame:
    """Resample one trip to 1 Hz, split on big gaps, and interpolate small input gaps."""
    static_cols = ["vehicle_id", "trip_id", "vehicle_class", "displacement_l", "weight_kg"]
    static_vals = {col: trip_df[col].iloc[0] for col in static_cols if col in trip_df.columns}
    
    # Floor timestamps to whole seconds and average readings within the same second
    df = trip_df.copy()
    df["timestamp"] = df["timestamp"].dt.floor("1s")
    
    numeric_cols = [c for c in ["latitude", "longitude", "speed_kmh", "rpm", "fuel_rate_ml_s"] if c in df.columns]
    df_1hz = df.groupby("timestamp", as_index=True)[numeric_cols].mean()
    # Reindex onto a continuous 1-second grid from trip start to trip end
    full_idx = pd.date_range(df_1hz.index.min(), df_1hz.index.max(), freq="1s")
    df_1hz = df_1hz.reindex(full_idx)
    df_1hz.index.name = "timestamp"
    
    # Split into segments wherever speed_kmh is missing for > max_gap_s seconds
    seg_num = _assign_segments(df_1hz["speed_kmh"].isna(), max_gap_s)
    df_1hz = df_1hz[df_1hz["speed_kmh"].notna() | (seg_num == seg_num.shift(-1))].copy()
    df_1hz["seg_num"] = seg_num.loc[df_1hz.index]
    # Track which rows were missing before interpolation
    df_1hz["speed_is_interpolated"] = df_1hz["speed_kmh"].isna()
    if "fuel_rate_ml_s" in df_1hz.columns:
        df_1hz["target_is_missing"] = df_1hz["fuel_rate_ml_s"].isna()
    # Interpolate small gaps strictly inside each segment (never touch target!)
    interp_cols = [c for c in ["latitude", "longitude", "speed_kmh", "rpm"] if c in df_1hz.columns]
    for col in interp_cols:
        df_1hz[col] = df_1hz.groupby("seg_num")[col].transform(
            lambda s: s.interpolate(method="linear", limit=max_gap_s, limit_area="inside")
        )
    # Drop any remaining rows with missing speed or segments shorter than min_rows
    df_1hz = df_1hz.dropna(subset=["speed_kmh"]).copy()
    seg_sizes = df_1hz.groupby("seg_num")["speed_kmh"].transform("count")
    df_1hz = df_1hz[seg_sizes >= min_rows].copy()
    if df_1hz.empty:
        return df_1hz.reset_index()
    df_1hz = df_1hz.reset_index()
    for col, val in static_vals.items():
        df_1hz[col] = val
    df_1hz["segment_id"] = df_1hz["trip_id"].astype(str) + "_seg" + df_1hz["seg_num"].astype(str)
    return df_1hz.drop(columns=["seg_num"])

def preprocess_trips(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Apply sensor bound masking and 1 Hz alignment across all trips."""
    cleaned = mask_out_of_bounds(df, schema)
    align_cfg = schema["time_alignment"]
    max_gap_s = align_cfg["max_interp_gap_seconds"]
    min_rows = align_cfg["min_segment_rows"]
    parts = [
        _preprocess_single_trip(trip_df, max_gap_s=max_gap_s, min_rows=min_rows)
        for _, trip_df in cleaned.groupby("trip_id", sort=False)
    ]
    non_empty = [p for p in parts if not p.empty]
    if not non_empty:
        return pd.DataFrame()
    return pd.concat(non_empty, ignore_index=True)