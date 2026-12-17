import pandas as pd

from src.features.build_features import build_features, get_feature_columns


def test_no_cross_segment_leakage():
    t1 = pd.date_range("2020-01-01 00:00:00", periods=5, freq="1s")
    t2 = pd.date_range("2020-01-01 00:05:00", periods=5, freq="1s")

    df = pd.DataFrame({
        "segment_id": ["trip_seg0"] * 5 + ["trip_seg1"] * 5,
        "timestamp": t1.append(t2),
        "speed_kmh": [100.0] * 5 + [0.0] * 5,
        "rpm": [3000.0] * 5 + [750.0] * 5,
        "displacement_l": 2.0,
        "weight_kg": 1500.0,
    })

    feat = build_features(df)
    seg1_first = feat[feat["segment_id"] == "trip_seg1"].iloc[0]

    # Segment 1 ended at 100 km/h, but Segment 2's first row must see ONLY 0 km/h
    assert seg1_first["accel_ms2"] == 0.0
    assert seg1_first["speed_lag1"] == 0.0
    assert seg1_first["speed_roll5_mean"] == 0.0


def test_no_leaky_columns_in_feature_lists():
    forbidden = {"fuel_rate_ml_s", "MAF[g/sec]", "Absolute Load[%]", "Fuel Rate[L/hr]"}
    for mode in ("gps", "obd"):
        cols = set(get_feature_columns(mode))
        assert cols.isdisjoint(forbidden)