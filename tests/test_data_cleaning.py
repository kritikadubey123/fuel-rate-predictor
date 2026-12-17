import numpy as np
import pandas as pd

from src.data.ved_adapter import load_schema
from src.data.preprocessor import mask_out_of_bounds, preprocess_trips


def test_mask_out_of_bounds_sets_nan():
    schema = load_schema()
    df = pd.DataFrame({"speed_kmh": [-5.0, 50.0, 250.0], "fuel_rate_ml_s": [1.0, -1.0, 30.0]})
    out = mask_out_of_bounds(df, schema)

    assert np.isnan(out.loc[0, "speed_kmh"])
    assert out.loc[1, "speed_kmh"] == 50.0
    assert np.isnan(out.loc[2, "speed_kmh"])
    assert np.isnan(out.loc[1, "fuel_rate_ml_s"])
    assert np.isnan(out.loc[2, "fuel_rate_ml_s"])


def test_preprocess_splits_big_gaps_and_never_interpolates_target():
    schema = load_schema()
    # 35s driving + 10s missing gap + 35s driving
    t1 = pd.date_range("2020-01-01 00:00:00", periods=35, freq="1s")
    t2 = pd.date_range("2020-01-01 00:00:45", periods=35, freq="1s")
    timestamps = t1.append(t2)

    df = pd.DataFrame({
        "vehicle_id": 1,
        "trip_id": "1_1",
        "timestamp": timestamps,
        "speed_kmh": 40.0,
        "rpm": 1500.0,
        "fuel_rate_ml_s": 1.5,
    })
    # Make 1 small 1s gap in segment 0 with missing target
    df.loc[10, "speed_kmh"] = np.nan
    df.loc[10, "fuel_rate_ml_s"] = np.nan

    clean = preprocess_trips(df, schema)

    assert clean["segment_id"].nunique() == 2
    row_10 = clean[clean["timestamp"] == timestamps[10]].iloc[0]
    assert row_10["speed_is_interpolated"] == True
    assert row_10["speed_kmh"] == 40.0
    assert row_10["target_is_missing"] == True
    assert np.isnan(row_10["fuel_rate_ml_s"])