"""Generate SHAP explanations, driving-regime errors, and failure analysis."""

from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")  # Save charts directly to files without popping up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error

from src.models.train import prepare_dataset


def add_driving_regime(df: pd.DataFrame) -> pd.Series:
    """Classify each second into Idle, City, or Highway."""
    return pd.Series(
        np.where(df["speed_kmh"] < 1.0, "Idle (<1 km/h)",
        np.where(df["speed_kmh"] <= 60.0, "City (1-60 km/h)", "Highway (>60 km/h)")),
        index=df.index,
    )


def analyze_model(bundle_path: str | Path, test_df: pd.DataFrame, out_dir: Path) -> None:
    """Compute SHAP plot, regime breakdown, and worst-10 trips for one saved model."""
    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    cols = bundle["feature_cols"]
    mode = bundle["mode"].upper()

    preds = np.clip(model.predict(test_df[cols]), 0.0, None)
    eval_df = test_df[["vehicle_id", "trip_id", "speed_kmh", "displacement_l", "weight_kg", "fuel_rate_ml_s"]].copy()
    eval_df["pred"] = preds
    eval_df["abs_err"] = (eval_df["pred"] - eval_df["fuel_rate_ml_s"]).abs()
    eval_df["regime"] = add_driving_regime(eval_df)

    # 1. Error by driving regime
    print(f"\n=== {mode} ERROR BY DRIVING REGIME ===")
    regime_stats = eval_df.groupby("regime").agg(
        rows=("abs_err", "count"),
        mean_actual=("fuel_rate_ml_s", "mean"),
        mae_ml_s=("abs_err", "mean"),
    ).round(4)
    print(regime_stats)

    # 2. Worst 10 trips by % error
    trips = eval_df.groupby(["vehicle_id", "trip_id"]).agg(
        seconds=("abs_err", "count"),
        displacement_l=("displacement_l", "first"),
        weight_kg=("weight_kg", "first"),
        actual_ml=("fuel_rate_ml_s", "sum"),
        pred_ml=("pred", "sum"),
    ).reset_index()
    trips = trips[trips["actual_ml"] > 10].copy()
    trips["pct_err"] = ((trips["pred_ml"] - trips["actual_ml"]).abs() / trips["actual_ml"] * 100).round(2)
    print(f"\n=== {mode} TOP 10 WORST TRIPS ===")
    print(trips.sort_values("pct_err", ascending=False).head(10).to_string(index=False))

    # 3. SHAP summary plot on a 2,000-row sample (fast & clean)
    sample = test_df[cols].sample(n=min(2000, len(test_df)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(sample)

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, sample, show=False, max_display=12)
    plt.title(f"LightGBM ({mode}) — Top Feature Impacts (SHAP)")
    plt.tight_layout()
    plt.savefig(out_dir / f"shap_summary_{bundle['mode']}.png", dpi=150)
    plt.close()


def main() -> None:
    _, test_df = prepare_dataset("data/raw")
    out_dir = Path("models/charts")
    out_dir.mkdir(parents=True, exist_ok=True)

    for mode in ("gps", "obd"):
        analyze_model(f"models/lgbm_{mode}.joblib", test_df, out_dir)

    print(f"\nSaved SHAP charts to {out_dir}/")


if __name__ == "__main__":
    main()