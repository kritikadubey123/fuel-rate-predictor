# ⛽ Fuel-Rate & Tailpipe CO₂ Trip Analyzer

**Live App:** [fuel-rate-predictor-3kwtpzc9vktfcvvevv3kut.streamlit.app](https://fuel-rate-predictor-3kwtpzc9vktfcvvevv3kut.streamlit.app)

An end-to-end machine learning system that predicts second-by-second vehicle fuel consumption (`ml/s`), total trip fuel (`L`), fuel economy (`L/100 km` & `km/L`), fuel cost (`₹`), and tailpipe CO₂ emissions (`kg` & `g/km`) from completed GPS / OBD-II trip logs using **LightGBM** and the **Vehicle Energy Dataset (VED)**.

---

## 1. Problem & Key Data Discovery
Most fleet vehicles carry GPS trackers without dedicated fuel-flow meters. Using two weekly logs (`VED_171101_week.csv`, `VED_171108_week.csv`) and vehicle metadata (`VED_Static_Data_ICE&HEV.xlsx`) from the University of Michigan's **VED** dataset:

- **Critical EDA Finding:** Direct `Fuel Rate[L/hr]` is `96.63%` missing in the 2-week logs and reported only by 8 plug-in hybrid (`PHEV`) vehicles.
- **Petrol Target Definition:** Filtering strictly to **`154` petrol (`ICE`) vehicles** (`523,241` raw rows with `Speed + RPM + MAF`), MAF-derived fuel-rate target (AFR 14.7, 745 g/L) (`fuel_rate_ml_s`) was derived from Mass Air Flow (`MAF[g/sec]`) using stoichiometric petrol combustion ($\text{AFR} = 14.7$, density $= 745\text{ g/L}$).
- **Leakage Controls (excluded MAF, Fuel Rate[L/hr], Absolute Load, and Fuel Trims):** `MAF[g/sec]`, `Fuel Rate[L/hr]`, `Absolute Load[%]`, and all Fuel Trims are strictly dropped from all model inputs. (`OAT[DegC]` had `0` non-null rows for `ICE` cars and was excluded.)

---

## 2. Leakage-Free Pipeline Architecture
1. **Standardize (`src/data/ved_adapter.py`):** Filters to `ICE` vehicles, parses numeric engine displacement (`L`), converts weight to `kg`, builds UTC timestamps, derives `fuel_rate_ml_s`, and removes leaky columns.
2. **1 Hz Alignment & Gap Splitting (`src/data/preprocessor.py`):** Replaces out-of-range sensor glitches with `NaN` (never clipped), resamples trips to 1-second ticks, splits trips across dropouts `> 5s` into independent `segment_id`s, interpolates small input gaps (`<= 5s`) without ever interpolating the target, and tracks `speed_is_interpolated` & `target_is_missing`.
3. **Per-Segment Physics Features (`src/features/build_features.py`):** Computes $v$, $v^2$, $v^3$, smoothed acceleration, jerk, $v \cdot a$ (power proxy), idle/hard-event flags, 5s/15s rolling speed stats, and 1–2s lags strictly inside each `segment_id`.
4. **Automated Tests (`tests/`):** `pytest` suite verifying sensor masking, gap splitting, non-interpolated targets, zero cross-segment feature leakage, and zero `vehicle_id` train/test overlap.

---

## 3. Model Comparison (24 Unseen Test Vehicles)
Evaluated with a strict **vehicle-grouped split** (`130` train vehicles / `24` completely unseen test vehicles) and `GroupKFold(5)` cross-validation on training vehicles (`LGBM_OBD` 5-fold CV MAE: **`0.3177 ± 0.0254 ml/s`**):

| Model | Features | MAE (`ml/s`) | RMSE (`ml/s`) | Median Trip Error (`%`) |
| :--- | :--- | :---: | :---: | :---: |
| `B0_SpeedBin` | 10 km/h speed bin mean | `0.6443` | `0.9004` | `19.20%` |
| `B1_VSP_Physics` | Vehicle Specific Power (VSP) bins | `0.4676` | `0.6952` | `16.72%` |
| `B2_Linear_GPS` | 19 GPS + car spec features | `0.4466` | `0.6522` | `10.46%` |
| `B2_Linear_OBD` | 20 features (+ Engine RPM) | `0.4024` | `0.5709` | `11.73%` |
| `RF_GPS` | Random Forest (19 GPS features) | `0.4055` | `0.6267` | `10.09%` |
| `RF_OBD` | Random Forest (20 GPS+RPM features) | `0.3386` | `0.5369` | `12.97%` |
| **`LGBM_GPS`** 🏆 | **LightGBM (GPS-Only)** | **`0.4031`** | **`0.6190`** | **`9.64%`** |
| **`LGBM_OBD`** 🚀 | **LightGBM (GPS + Engine RPM)** | **`0.3343`** | **`0.5187`** | `11.07%` |

- **`LGBM_GPS`** cuts trip-level error in half vs. the speed-bin baseline (`19.20%` → **`9.64%`**) using only GPS speed and basic vehicle specs.
- Adding **`Engine RPM`** (`LGBM_OBD`) reduces per-second MAE by another **17%** (`0.4031` → **`0.3343 ml/s`**).

- **Per-Second MAE Context (Test Mean = `1.0607 ml/s`):** `LGBM_GPS` MAE is `38.0%` of the test mean (`0.4031 ml/s`) and `LGBM_OBD` is `31.5%` (`0.3343 ml/s`); per-second errors largely cancel over full trips, yielding `9.64%` median trip error for `LGBM_GPS`.

---

## 4. Explainability & Failure Analysis
![LightGBM GPS SHAP Summary](models/charts/shap_summary_gps.png)

- **Physical Sanity (SHAP):** `speed_x_accel` (mechanical power proxy), `speed`, `accel_ms2`, `displacement_l`, and `weight_kg` drive predictions in physically consistent directions.
- **Regime Breakdown (`LGBM_OBD`):** Idle (`<1 km/h`): **`0.0719 ml/s`** MAE | City (`1–60 km/h`): **`0.3262 ml/s`** MAE | Highway (`>60 km/h`): **`0.6129 ml/s`** MAE (unmeasured road grade and wind resistance).
- **Outlier Vehicle Discovery:** `8` of the top-10 worst OBD trip errors came from a single unseen vehicle (`VehId 319`, `1.5L`, `1134 kg`), where predictions were consistently ~2× actuals — explaining why `LGBM_OBD` had lower per-second MAE than `LGBM_GPS` (`0.3343` vs `0.4031`) yet slightly higher median trip error (`11.07%` vs `9.64%`).

---

## 5. Honest Scope & Limitations
- Trained on **US petrol (`ICE`) passenger cars** (Ann Arbor, MI); not calibrated for diesel, hybrid (`HEV`/`PHEV`), EV, or Indian fuel/traffic conditions.
- Designed for **offline completed-trip analysis**, not real-time ECU control.
- Road slope/elevation, AC compressor load, and ambient temperature are not included in this version.

---

## 6. Run Locally
```bash
git clone https://github.com/kritikadubey123/fuel-rate-predictor.git
cd fuel-rate-predictor
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
pytest -v
streamlit run app/streamlit_app.py
```