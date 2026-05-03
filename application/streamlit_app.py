import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from location_aware_model import LocationAwareWeatherModel

# Page configuration
st.set_page_config(
    page_title="🌤️ Weather Trend Forecasting",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #e8f4f8;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .error-box {
        background-color: #ffe8e8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff6b6b;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
    st.session_state.weather_model = None
    st.session_state.available_locations = []

# Load model function
@st.cache_resource
def load_weather_model(data_path='processed_weather_with_locations.csv'):
    """Load and train the weather model"""
    try:
        model = LocationAwareWeatherModel(data_path)
        model.train_global_model()
        model.train_location_specific_models()
        return model
    except Exception as e:
        return None

def get_available_locations(model):
    """Get list of available locations from training data"""
    if model and hasattr(model, 'data'):
        locations = model.data['location_name'].unique().tolist()
        return sorted(locations)
    return []

def get_countries_for_location(model, location):
    """Get countries associated with a specific location"""
    if model and hasattr(model, 'data'):
        countries = model.data[model.data['location_name'] == location]['country'].unique().tolist()
        return sorted(countries)
    return []

# Main UI
st.markdown("<h1 class='main-header'>🌤️ Weather Trend Forecasting</h1>", unsafe_allow_html=True)

st.markdown("""
This application uses advanced machine learning models to predict weather temperatures 
for specific locations and dates. The model has been trained on historical weather data 
from multiple locations worldwide.
""")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    model_type = st.radio(
        "Select Model Type",
        ["Location-Specific", "Global"],
        help="Location-Specific: Uses dedicated model for the location (more accurate)\nGlobal: Uses overall model"
    )
    
    st.divider()
    st.markdown("**About the Model**")
    st.info("""
    - **XGBoost Models**: Specialized for accurate short-term predictions
    - **Multi-Location Support**: Separate models for each location
    - **Temporal Features**: Year, month, day, season encoding
    - **Anomaly Filtering**: Removed outliers for better accuracy
    """)

# Load model
with st.spinner("Loading weather models..."):
    try:
        weather_model = load_weather_model()
        if weather_model is None:
            st.error("❌ Failed to load the weather model. Please check the data file path.")
            st.stop()
        st.session_state.weather_model = weather_model
        st.session_state.model_loaded = True
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()

# Get available locations
available_locations = get_available_locations(weather_model)

if not available_locations:
    st.error("❌ No locations found in the training data.")
    st.stop()

# Main content
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📍 Location")
    selected_location = st.selectbox(
        "Select City/Location",
        available_locations,
        index=0,
        help="Choose a location from the training dataset"
    )

with col2:
    st.subheader("🌍 Country")
    countries = get_countries_for_location(weather_model, selected_location)
    selected_country = st.selectbox(
        "Select Country",
        countries if countries else ["Unknown"],
        index=0,
        help="Country associated with the selected location"
    )

with col3:
    st.subheader("📅 Date")
    min_date = datetime.now()
    max_date = datetime.now() + timedelta(days=365)
    selected_date = st.date_input(
        "Select Prediction Date",
        value=min_date,
        min_value=min_date,
        max_value=max_date,
        help="Choose a date within the next year"
    )

# Prediction button
st.divider()

if st.button("🔮 Predict Temperature", use_container_width=True, type="primary"):
    with st.spinner("Predicting temperature..."):
        try:
            # Make prediction
            use_location_model = (model_type == "Location-Specific")
            result = weather_model.predict_temperature(
                location_name=selected_location,
                country=selected_country,
                date=selected_date,
                use_location_model=use_location_model
            )
            
            if result['success']:
                # Display prediction in a nice format
                st.markdown("<div class='prediction-box'>", unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "🌡️ Predicted Temperature",
                        f"{result['predicted_temperature']}°C"
                    )
                
                with col2:
                    st.metric(
                        "📍 Location",
                        f"{result['location']}, {result['country']}"
                    )
                
                with col3:
                    st.metric(
                        "📅 Date",
                        result['date']
                    )
                
                st.divider()
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.write(f"**Model Type:** {result['model_type']}")
                
                with col2:
                    st.write(f"**Confidence:** {result['confidence']}")
                
                with col3:
                    st.write(f"**Unit:** {result['unit']}")
                
                st.markdown("</div>", unsafe_allow_html=True)
                
                st.success("✅ Prediction completed successfully!")
                
            else:
                st.markdown(f"<div class='error-box'>", unsafe_allow_html=True)
                st.error(f"❌ Prediction failed: {result['error']}")
                st.markdown("</div>", unsafe_allow_html=True)
        
        except Exception as e:
            st.markdown(f"<div class='error-box'>", unsafe_allow_html=True)
            st.error(f"❌ An error occurred: {str(e)}")
            st.markdown("</div>", unsafe_allow_html=True)

# Batch prediction section
st.divider()
st.subheader("📊 Batch Predictions")

with st.expander("Make predictions for multiple locations and dates"):
    st.write("Upload a CSV file with columns: `location_name`, `country`, `date` (YYYY-MM-DD format)")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            
            # Validate columns
            required_cols = ['location_name', 'country', 'date']
            if not all(col in batch_df.columns for col in required_cols):
                st.error(f"❌ CSV must contain columns: {required_cols}")
            else:
                st.info(f"📄 Loaded {len(batch_df)} prediction requests")
                
                if st.button("🔮 Predict All", use_container_width=True):
                    with st.spinner("Making batch predictions..."):
                        batch_results = weather_model.batch_predict(batch_df)
                        
                        # Display results
                        st.dataframe(batch_results, use_container_width=True)
                        
                        # Download option
                        csv = batch_results.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results as CSV",
                            data=csv,
                            file_name=f"weather_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")

# Model information section
st.divider()
st.subheader("📈 Model Information")

model_info = weather_model.get_model_info()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Global Model", "✅ Trained" if model_info['global_model_trained'] else "❌ Not Trained")

with col2:
    st.metric("Location Models", model_info['location_models_trained'])

with col3:
    st.metric("Total Locations", len(model_info['locations']))

# Model details
with st.expander("View Detailed Model Metrics"):
    st.write("**Global Model Metrics:**")
    if 'global' in model_info['metrics']:
        st.json(model_info['metrics']['global'])
    
    st.write("\n**Location-Specific Model Metrics:**")
    location_metrics = {k: v for k, v in model_info['metrics'].items() if k != 'global'}
    if location_metrics:
        metrics_df = pd.DataFrame(location_metrics).T
        st.dataframe(metrics_df, use_container_width=True)
    else:
        st.info("No location-specific metrics available")

# Footer
st.divider()
st.markdown("""
---
**Built with:** Python | Streamlit | XGBoost | Pandas

**Project:** Weather Trend Forecasting with Machine Learning
""")