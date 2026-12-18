"""Vehicle-level train/test splitting, evaluation metrics, and 3 baseline models."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def filter_usable_target(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows with a valid, non-missing ground-truth fuel target."""
    out = df[df["fuel_rate_ml_s"].notna()].copy()
    if "target_is_missing" in out.columns:
        out = out[~out["target_is_missing"]].copy()
    return out.reset_index(drop=True)


def split_by_vehicle(
    df: pd.DataFrame, test_size: float = 0.15, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset so no vehicle_id appears in both train and test."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df["vehicle_id"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

def evaluate_predictions(df_test: pd.DataFrame, y_pred: np.ndarray, name: str) -> dict:
    """Compute per-second MAE/RMSE and median trip-level total fuel % error."""
    y_true = df_test["fuel_rate_ml_s"].to_numpy()
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))

    trip_df = pd.DataFrame({
        "trip_id": df_test["trip_id"].values,
        "actual": y_true,
        "pred": y_pred,
    })
    trip_totals = trip_df.groupby("trip_id")[["actual", "pred"]].sum()
    trip_totals = trip_totals[trip_totals["actual"] > 0]
    trip_ape = (trip_totals["pred"] - trip_totals["actual"]).abs() / trip_totals["actual"] * 100.0

    return {
        "model": name,
        "mae_ml_s": round(mae, 4),
        "rmse_ml_s": round(rmse, 4),
        "median_trip_err_pct": round(float(trip_ape.median()), 2),
    }
    
def run_speed_bin_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """B0: Predict mean fuel rate per 10 km/h speed band."""
    bins = np.arange(0, 220, 10)
    train_bins = pd.cut(train_df["speed_kmh"], bins=bins, include_lowest=True)
    bin_means = train_df.groupby(train_bins, observed=False)["fuel_rate_ml_s"].mean()
    global_mean = float(train_df["fuel_rate_ml_s"].mean())

    test_bins = pd.cut(test_df["speed_kmh"], bins=bins, include_lowest=True)
    return test_bins.map(bin_means).astype(float).fillna(global_mean).to_numpy()
    
def compute_vsp(df: pd.DataFrame) -> pd.Series:
    """Compute Vehicle Specific Power (kW/ton) from speed (m/s) and accel (m/s^2)."""
    v = df["speed_ms"]
    a = df["accel_ms2"]
    return v * (1.1 * a + 0.132) + 0.000302 * (v ** 3)


def run_vsp_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """B1: Physics baseline — bin VSP into quantiles and predict bin mean fuel."""
    train_vsp = compute_vsp(train_df)
    test_vsp = compute_vsp(test_df)

    _, bin_edges = pd.qcut(train_vsp, q=20, retbins=True, duplicates="drop")
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    train_bins = pd.cut(train_vsp, bins=bin_edges)
    bin_means = train_df.groupby(train_bins, observed=False)["fuel_rate_ml_s"].mean()
    global_mean = float(train_df["fuel_rate_ml_s"].mean())

    test_bins = pd.cut(test_vsp, bins=bin_edges)
    return test_bins.map(bin_means).astype(float).fillna(global_mean).to_numpy()

def run_linear_baseline(
    train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list[str]
) -> np.ndarray:
    """B2: Standardize features, impute any NaNs, and fit Linear Regression."""
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])
    pipe.fit(train_df[feature_cols], train_df["fuel_rate_ml_s"])
    return np.clip(pipe.predict(test_df[feature_cols]), 0.0, None)