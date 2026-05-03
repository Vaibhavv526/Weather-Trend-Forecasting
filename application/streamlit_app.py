import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# ── Always resolve paths relative to THIS file, not the working directory ─────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.normpath(os.path.join(SCRIPT_DIR, '..', 'data',   'processed_weather_with_locations.csv'))
MODELS_DIR  = os.path.normpath(os.path.join(SCRIPT_DIR, '..', 'models'))

# Add the application folder to sys.path so the import below always works
sys.path.insert(0, SCRIPT_DIR)
from location_aware_model import LocationAwareWeatherModel

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌤️ Weather Trend Forecasting",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.prediction-box {
    background-color: #1e3a5f;
    padding: 1.5rem;
    border-radius: 0.5rem;
    border-left: 4px solid #4da6ff;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    model_type = st.radio(
        "Select Model Type",
        ["Location-Specific", "Global"],
        help="Location-Specific uses a dedicated per-city model (more accurate).\nGlobal uses one model for all locations."
    )
    st.divider()
    st.markdown("**About the Model**")
    st.info("""
- **XGBoost**: Gradient-boosted trees
- **215 location models** trained
- **Temporal features**: year, month, day, season
- **Anomaly filtering** applied
    """)
    st.divider()
    st.caption(f"📂 Data: `{DATA_PATH}`")
    st.caption(f"📦 Models: `{MODELS_DIR}`")

# ── Title ──────────────────────────────────────────────────────────────────────
st.title("🌤️ Weather Trend Forecasting")
st.markdown(
    "Predict temperature for any location and date using machine learning "
    "trained on historical weather data from **215 cities** worldwide."
)

# ── Load / train model (cached so it only runs once) ──────────────────────────
@st.cache_resource(show_spinner="Training weather models — this takes ~60 s on first load...")
def load_model():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Processed data not found at:\n{DATA_PATH}\n\n"
            "Run  python application/data_preprocessing.py  first."
        )
    m = LocationAwareWeatherModel(DATA_PATH)
    m.train_global_model()
    m.train_location_specific_models()
    return m

try:
    weather_model = load_model()
except FileNotFoundError as e:
    st.error(f"❌ {e}")
    st.stop()
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# ── Derive location / country lists ───────────────────────────────────────────
available_locations = weather_model.get_available_locations()

if not available_locations:
    st.error("❌ No locations found in the data.")
    st.stop()

# ── Input row ─────────────────────────────────────────────────────────────────
st.subheader("Make a Prediction")
col1, col2, col3 = st.columns(3)

with col1:
    selected_location = st.selectbox(
        "📍 City / Location",
        available_locations,
        help="Choose a city from the training dataset"
    )

with col2:
    countries = weather_model.get_countries_for_location(selected_location)
    selected_country = st.selectbox(
        "🌍 Country",
        countries if countries else ["Unknown"],
        help="Auto-populated from the selected location"
    )

with col3:
    today    = datetime.now().date()
    max_date = today + timedelta(days=365)
    selected_date = st.date_input(
        "📅 Prediction Date",
        value=today,
        min_value=today,
        max_value=max_date,
        help="Pick any date up to one year ahead"
    )

# ── Predict button ─────────────────────────────────────────────────────────────
st.write("")
if st.button("🔮 Predict Temperature", use_container_width=True, type="primary"):
    use_loc = (model_type == "Location-Specific")
    result  = weather_model.predict_temperature(
        location_name=selected_location,
        country=selected_country,
        date=str(selected_date),
        use_location_model=use_loc
    )

    if result['success']:
        st.success("✅ Prediction complete!")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🌡️ Temperature",  f"{result['predicted_temperature']} °C")
        c2.metric("📍 Location",     f"{result['location']}")
        c3.metric("📅 Date",         result['date'])
        c4.metric("🎯 Confidence",   result['confidence'])

        with st.expander("Details"):
            st.json(result)
    else:
        st.error(f"❌ Prediction failed: {result['error']}")

# ── Batch predictions ──────────────────────────────────────────────────────────
st.divider()
st.subheader("📊 Batch Predictions")

with st.expander("Upload a CSV to predict for multiple locations at once"):
    st.markdown("CSV must have columns: `location_name`, `country`, `date` (YYYY-MM-DD)")
    uploaded = st.file_uploader("Choose CSV", type=["csv"])

    if uploaded:
        try:
            batch_df = pd.read_csv(uploaded)
            required = ['location_name', 'country', 'date']
            missing  = [c for c in required if c not in batch_df.columns]
            if missing:
                st.error(f"❌ Missing columns: {missing}")
            else:
                st.info(f"Loaded {len(batch_df)} rows")
                if st.button("🔮 Predict All"):
                    with st.spinner("Running batch predictions..."):
                        results = weather_model.batch_predict(batch_df)
                    st.dataframe(results, use_container_width=True)
                    st.download_button(
                        "📥 Download Results",
                        data=results.to_csv(index=False),
                        file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"❌ {e}")

# ── Model info ─────────────────────────────────────────────────────────────────
st.divider()
st.subheader("📈 Model Info")

info = weather_model.get_model_info()
c1, c2, c3 = st.columns(3)
c1.metric("Global Model",     "✅ Trained" if info['global_model_trained'] else "❌ Not trained")
c2.metric("Location Models",  info['location_models_trained'])
c3.metric("Total Locations",  len(info['locations']))

with st.expander("View metrics"):
    if 'global' in info['metrics']:
        st.write("**Global Model**")
        st.json(info['metrics']['global'])
    loc_metrics = {k: v for k, v in info['metrics'].items() if k != 'global'}
    if loc_metrics:
        st.write("**Per-Location Models**")
        st.dataframe(pd.DataFrame(loc_metrics).T, use_container_width=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with Python · Streamlit · XGBoost · Pandas")
