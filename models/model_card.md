# Model Card — Fuel-Rate Predictor (`lgbm_gps.joblib` & `lgbm_obd.joblib`)

## 1. Model Overview
- **Task:** Tabular regression predicting second-by-second petrol fuel consumption (`fuel_rate_ml_s`) at 1 Hz.
- **Model Family:** LightGBM (`LGBMRegressor`, histogram-based gradient boosted decision trees).
- **Two Variants:**
  - `lgbm_gps.joblib`: **19 features** (17 kinematic/rolling speed features + `displacement_l`, `weight_kg`).
  - `lgbm_obd.joblib`: **20 features** (all 19 GPS features + `rpm`).

## 2. Training Data & Target Definition
- **Source:** University of Michigan Vehicle Energy Dataset (VED), weeks `VED_171101_week.csv` and `VED_171108_week.csv` + `VED_Static_Data_ICE&HEV.xlsx` (Apache-2.0).
- **Cohort Filtering:** Filtered strictly to `ICE` (Internal Combustion Engine) petrol vehicles. `HEV` and `PHEV` vehicles were excluded.
- **Target (`fuel_rate_ml_s`):** Derived from `MAF[g/sec]` using stoichiometric petrol AFR (`14.7`) and density (`745.0 g/L`), converted to `ml/s`. Rows with missing targets or out-of-bounds values (`< 0` or `> 25 ml/s`) were excluded from training and evaluation.
- **Split Strategy:** Vehicle-grouped split (`GroupShuffleSplit`, `random_state=42`): **130 training vehicles** vs. **24 completely unseen test vehicles**.

## 3. Evaluation Metrics (24 Unseen Test Vehicles)
- **`lgbm_gps.joblib`:** MAE `0.4031 ml/s` | RMSE `0.6190 ml/s` | Median Trip Error `9.64%`
- **`lgbm_obd.joblib`:** MAE `0.3343 ml/s` | RMSE `0.5187 ml/s` | Median Trip Error `11.07%` (5-fold `GroupKFold` CV MAE: `0.3177 ± 0.0254 ml/s`, 159 trees)

## 4. CO₂ Conversion
- Tailpipe CO₂ uses EPA gasoline factor **`2,348 g CO₂ / litre`** (`8,887 g / US gallon`).

## 5. Intended Use & Limitations
- **Intended Use:** Offline trip-level fuel/CO₂ estimation and eco-driving analysis for petrol passenger cars.
- **Out of Scope:** Diesel, hybrid (`HEV`/`PHEV`), EVs, heavy commercial trucks, and real-time ECU control.
- **Known Limitations:**
  - Highway driving (`>60 km/h`) shows higher error (`0.6129 ml/s` MAE in OBD mode) because road slope/elevation and wind are not observed.
  - Calibration differences on individual unseen vehicles (e.g., `VehId 319`) can produce ~2× systematic trip error.