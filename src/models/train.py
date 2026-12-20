"""Train and compare baselines, Random Forest, and LightGBM models."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from src.data.ved_adapter import load_schema, load_static_ice_vehicles, adapt_ved_dynamic
from src.data.preprocessor import preprocess_trips
from src.features.build_features import build_features, get_feature_columns
from src.models.baselines import (
    filter_usable_target,
    split_by_vehicle,
    evaluate_predictions,
    run_speed_bin_baseline,
    run_vsp_baseline,
    run_linear_baseline,
)


def prepare_dataset(raw_dir: str | Path = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full data pipeline and split into unseen train/test vehicles."""
    raw_path = Path(raw_dir)
    schema = load_schema()
    static_ice = load_static_ice_vehicles(raw_path / schema["raw_files"]["static_ice_hev"], schema)
    csv_paths = sorted(raw_path.glob(schema["raw_files"]["dynamic_glob"]))

    raw = adapt_ved_dynamic(csv_paths, static_ice, schema)
    clean = preprocess_trips(raw, schema)
    feat = build_features(clean)
    usable = filter_usable_target(feat)
    return split_by_vehicle(usable, test_size=0.15, random_state=42)


def run_random_forest(
    train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list[str]
) -> np.ndarray:
    """Train a depth-capped Random Forest comparison model."""
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=42,
        )),
    ])
    pipe.fit(train_df[feature_cols], train_df["fuel_rate_ml_s"])
    return np.clip(pipe.predict(test_df[feature_cols]), 0.0, None)

def _make_lgbm(n_estimators: int = 1000) -> LGBMRegressor:
    """Create a regularized LightGBM regressor with shared hyperparameters."""
    return LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def cross_validate_lgbm(
    train_df: pd.DataFrame, feature_cols: list[str], n_splits: int = 5
) -> tuple[float, float, int]:
    """Run GroupKFold CV by vehicle_id with early stopping to find best tree count."""
    gkf = GroupKFold(n_splits=n_splits)
    fold_maes = []
    best_iters = []

    X = train_df[feature_cols]
    y = train_df["fuel_rate_ml_s"]
    groups = train_df["vehicle_id"]

    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        model = _make_lgbm(n_estimators=1500)
        model.fit(
            X.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=[(X.iloc[va_idx], y.iloc[va_idx])],
            eval_metric="mae",
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
        )
        preds = np.clip(model.predict(X.iloc[va_idx]), 0.0, None)
        fold_maes.append(float(mean_absolute_error(y.iloc[va_idx], preds)))
        best_iters.append(int(model.best_iteration_))

    optimal_trees = int(np.median(best_iters))
    return round(float(np.mean(fold_maes)), 4), round(float(np.std(fold_maes)), 4), optimal_trees


def train_final_lgbm(
    train_df: pd.DataFrame, feature_cols: list[str], n_estimators: int
) -> LGBMRegressor:
    """Train final LightGBM model on all training vehicles."""
    model = _make_lgbm(n_estimators=n_estimators)
    model.fit(train_df[feature_cols], train_df["fuel_rate_ml_s"])
    return model

def main() -> None:
    """Run baselines, Random Forest, and LightGBM, print scoreboard, and save artifacts."""
    train_df, test_df = prepare_dataset("data/raw")
    gps_cols = get_feature_columns("gps")
    obd_cols = get_feature_columns("obd")

    print(
        f"Train: {len(train_df):,} rows ({train_df['vehicle_id'].nunique()} vehicles) | "
        f"Test: {len(test_df):,} rows ({test_df['vehicle_id'].nunique()} vehicles)"
    )

    results = [
        evaluate_predictions(test_df, run_speed_bin_baseline(train_df, test_df), "B0_SpeedBin"),
        evaluate_predictions(test_df, run_vsp_baseline(train_df, test_df), "B1_VSP_Physics"),
        evaluate_predictions(test_df, run_linear_baseline(train_df, test_df, gps_cols), "B2_Linear_GPS"),
        evaluate_predictions(test_df, run_linear_baseline(train_df, test_df, obd_cols), "B2_Linear_OBD"),
        evaluate_predictions(test_df, run_random_forest(train_df, test_df, gps_cols), "RF_GPS"),
        evaluate_predictions(test_df, run_random_forest(train_df, test_df, obd_cols), "RF_OBD"),
    ]

    # Cross-validate and train LightGBM for GPS-only and GPS+OBD
    cv_summary = {}
    trained_bundles = {}
    for mode, cols, label in [("gps", gps_cols, "LGBM_GPS"), ("obd", obd_cols, "LGBM_OBD")]:
        cv_mean, cv_std, best_trees = cross_validate_lgbm(train_df, cols)
        print(f"{label} 5-Fold CV MAE: {cv_mean} ± {cv_std} ml/s (optimal trees: {best_trees})")

        model = train_final_lgbm(train_df, cols, n_estimators=best_trees)
        preds = np.clip(model.predict(test_df[cols]), 0.0, None)
        results.append(evaluate_predictions(test_df, preds, label))

        cv_summary[label] = {"cv_mae_mean": cv_mean, "cv_mae_std": cv_std, "optimal_trees": best_trees}
        trained_bundles[mode] = {"model": model, "feature_cols": cols, "mode": mode}

    scoreboard = pd.DataFrame(results)
    print("\n=== TEST SET SCOREBOARD (24 UNSEEN VEHICLES) ===")
    print(scoreboard.to_string(index=False))

    # Save trained models and metrics
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    for mode, bundle in trained_bundles.items():
        joblib.dump(bundle, models_dir / f"lgbm_{mode}.joblib")

    metrics_payload = {
        "train_vehicles": int(train_df["vehicle_id"].nunique()),
        "test_vehicles": int(test_df["vehicle_id"].nunique()),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "cv_summary": cv_summary,
        "test_scoreboard": results,
    }
    with open(models_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print("\nSaved lgbm_gps.joblib, lgbm_obd.joblib, and metrics.json to models/")


if __name__ == "__main__":
    main()