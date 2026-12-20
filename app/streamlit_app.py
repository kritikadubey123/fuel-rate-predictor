"""Streamlit web app for Fuel-Rate & CO2 Trip Analysis."""

import json
import sys
from pathlib import Path

# Ensure project root is on Python path when launched via `streamlit run`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import folium
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.predict import predict_trip

st.set_page_config(page_title="Fuel-Rate & CO2 Predictor", page_icon="⛽", layout="wide")

st.markdown(
    "<style>[data-testid='stToolbar'] {display: none !important;}</style>",
    unsafe_allow_html=True,
)


def color_for_fuel(val: float, max_val: float) -> str:
    """Map fuel rate to green -> orange -> red hex color for route map."""
    ratio = min(max(val / max(max_val, 0.1), 0.0), 1.0)
    if ratio < 0.35:
        return "#2ecc71"
    if ratio < 0.70:
        return "#f39c12"
    return "#e74c3c"


def build_route_map(series: pd.DataFrame) -> folium.Map | None:
    """Build a Folium map colored by predicted fuel rate."""
    geo = series.dropna(subset=["latitude", "longitude"])
    if geo.empty:
        return None

    center = [float(geo["latitude"].mean()), float(geo["longitude"].mean())]
    m = folium.Map(location=center, zoom_start=13, tiles="OpenStreetMap")

    # Downsample slightly for fast rendering on long trips
    step = max(1, len(geo) // 250)
    max_fuel = float(geo["pred_fuel_ml_s"].quantile(0.95))
    for _, row in geo.iloc[::step].iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=4,
            color=color_for_fuel(float(row["pred_fuel_ml_s"]), max_fuel),
            fill=True,
            fill_opacity=0.85,
            popup=f"Speed: {row['speed_kmh']:.1f} km/h | Fuel: {row['pred_fuel_ml_s']:.2f} ml/s",
        ).add_to(m)
    return m


st.title("⛽ Fuel-Rate & Tailpipe CO₂ Trip Analyzer")
st.caption(
    "LightGBM-powered estimation of second-by-second fuel use, trip cost (₹), and CO₂ emissions "
    "from GPS / OBD-II logs (trained on University of Michigan VED petrol ICE vehicles)."
)

with st.expander("⚠️ Scope, Accuracy & Limitations (Read Before Interpreting Results)", expanded=False):
    st.markdown(
        "- **Vehicle scope:** Trained on **petrol (ICE) passenger cars** from US VED data. "
        "Not calibrated for diesel, hybrid (HEV/PHEV), EV, or heavy trucks.\n"
        "- **Mode:** Offline completed-trip analysis (~10% median trip-level uncertainty on unseen cars).\n"
        "- **Missing factors:** Road slope/elevation, AC load, and Indian traffic/fuel-grade differences are not modeled in this core version."
    )

# Sidebar controls
st.sidebar.header("1. Trip Input")
source_choice = st.sidebar.radio("Choose trip source:", ["Sample VED Test Trip", "Upload CSV"])

sample_files = sorted((ROOT_DIR / "app" / "sample_trips").glob("*.csv"))
raw_df = None
if source_choice == "Sample VED Test Trip":
    if not sample_files:
        st.error("No sample trips found in app/sample_trips/.")
        st.stop()
    chosen = st.sidebar.selectbox("Select sample trip:", sample_files, format_func=lambda p: p.name)
    raw_df = pd.read_csv(chosen)
else:
    uploaded = st.sidebar.file_uploader("Upload trip CSV", type=["csv"])
    st.sidebar.caption("Required columns: `timestamp`, `speed_kmh` (optional: `rpm`, `latitude`, `longitude`).")
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)

st.sidebar.header("2. Model & Fuel Settings")
mode = st.sidebar.radio(
    "Model Mode:",
    ["gps", "obd"],
    format_func=lambda m: "GPS-Only (Speed + Car Specs)" if m == "gps" else "GPS + OBD-II (Adds Engine RPM)",
)
petrol_price = st.sidebar.number_input("Petrol Price (₹ / L)", min_value=50.0, max_value=200.0, value=100.0, step=1.0)
disp_l = st.sidebar.number_input("Fallback Engine Size (L)", min_value=0.6, max_value=6.5, value=1.5, step=0.1)
weight_kg = st.sidebar.number_input("Fallback Vehicle Weight (kg)", min_value=700.0, max_value=3500.0, value=1300.0, step=50.0)

if raw_df is None:
    st.info("👈 Upload a trip CSV in the sidebar or switch to **Sample VED Test Trip** to begin.")
    st.stop()

try:
    result = predict_trip(
        raw_df,
        mode=mode,
        petrol_price_inr=petrol_price,
        displacement_l=disp_l,
        weight_kg=weight_kg,
        models_dir=ROOT_DIR / "models",
    )
except Exception as exc:
    st.error(f"Could not analyze trip: {exc}")
    st.stop()

kpis = result["kpis"]
audit = result["audit"]
series = result["series"]

# KPI Tiles
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Fuel", f"{kpis['total_fuel_l']:.3f} L", f"{kpis['l_per_100km']:.1f} L/100km")
c2.metric("Fuel Cost", f"₹{kpis['fuel_cost_inr']:.2f}", f"{kpis['km_per_l']:.1f} km/L")
c3.metric("Tailpipe CO₂", f"{kpis['co2_kg']:.2f} kg", f"{kpis['co2_g_per_km']:.0f} g/km")
c4.metric("Distance & Time", f"{kpis['distance_km']:.2f} km", f"{kpis['duration_min']:.1f} min | {kpis['idle_pct']}% idle")

# Data Quality Audit
st.info(
    f"**Data Quality Audit:** {audit['clean_rows']} valid 1s rows | "
    f"{audit['segments']} contiguous segment(s) | "
    f"{audit['interpolated_speed_pct']}% interpolated speeds | "
    f"{kpis['hard_events']} hard accel/brake events"
)

tab_charts, tab_map, tab_model = st.tabs(["📈 Fuel & Speed Charts", "🗺️ Route Map", "🧠 Model Benchmarks & SHAP"])

with tab_charts:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(series.index, series["speed_kmh"], color="#2980b9", label="Speed (km/h)")
    ax1.set_ylabel("Speed (km/h)")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    ax2.plot(series.index, series["pred_fuel_ml_s"], color="#e74c3c", label="Predicted Fuel (ml/s)")
    if "fuel_rate_ml_s" in series.columns and series["fuel_rate_ml_s"].notna().any():
        ax2.plot(series.index, series["fuel_rate_ml_s"], color="#27ae60", alpha=0.65, label="Actual Fuel (ml/s)")
    ax2.set_ylabel("Fuel Rate (ml/s)")
    ax2.set_xlabel("Trip Time (seconds)")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Cumulative Fuel Consumed (Litres)")
    st.line_chart(series["cumulative_fuel_l"])

    st.download_button(
        "⬇️ Download Second-by-Second Predictions (CSV)",
        data=series.to_csv(index=False).encode("utf-8"),
        file_name="predicted_trip_fuel.csv",
        mime="text/csv",
    )

with tab_map:
    route_map = build_route_map(series)
    if route_map is None:
        st.warning("No GPS coordinates (`latitude`, `longitude`) found in this trip.")
    else:
        st.caption("Green = low fuel rate | Orange = medium | Red = high fuel rate spike")
        st_folium(route_map, width=900, height=480, returned_objects=[])

with tab_model:
    metrics_file = ROOT_DIR / "models" / "metrics.json"
    if metrics_file.exists():
        metrics_data = json.loads(metrics_file.read_text(encoding="utf-8"))
        st.subheader(
            f"Test Set Scoreboard ({metrics_data['test_vehicles']} Unseen Vehicles | "
            f"{metrics_data['train_vehicles']} Train Vehicles)"
        )
        st.dataframe(pd.DataFrame(metrics_data["test_scoreboard"]), use_container_width=True)

    shap_img = ROOT_DIR / "models" / "charts" / f"shap_summary_{mode}.png"
    if shap_img.exists():
        st.subheader(f"SHAP Feature Importance ({mode.upper()})")
        st.image(str(shap_img), use_container_width=True)