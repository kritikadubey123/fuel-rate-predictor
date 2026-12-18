import pandas as pd

from src.models.baselines import split_by_vehicle


def test_split_by_vehicle_has_no_overlap():
    df = pd.DataFrame({
        "vehicle_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
        "speed_kmh": 40.0,
        "fuel_rate_ml_s": 1.5,
    })
    train_df, test_df = split_by_vehicle(df, test_size=0.3, random_state=42)

    train_cars = set(train_df["vehicle_id"])
    test_cars = set(test_df["vehicle_id"])
    assert train_cars.isdisjoint(test_cars)
    assert len(train_df) + len(test_df) == len(df)