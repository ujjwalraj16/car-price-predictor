import streamlit as st
import pandas as pd
from models.predictor import CarPricePredictor
from utils.visualization import create_feature_importance_chart

# Config dropdowns
from config import AVAILABLE_BRANDS, FUEL_TYPES, TRANSMISSION_TYPES, EXT_COLORS, INT_COLORS

# Page setup
st.set_page_config(page_title="🚗 AI Car Price Predictor", layout="wide")

# Initialize predictor
predictor = CarPricePredictor()
predictor.load_model()

# Sidebar inputs
st.sidebar.header("Car Specifications")
brand = st.sidebar.selectbox("Brand", AVAILABLE_BRANDS)
fuel = st.sidebar.selectbox("Fuel Type", FUEL_TYPES)
transmission = st.sidebar.selectbox("Transmission", TRANSMISSION_TYPES)

# More realistic defaults
year = st.sidebar.number_input("Year", 1990, 2025, 2020) 
mileage = st.sidebar.number_input("Mileage (miles)", 0, 100000, 50000, 1000)  
engine_size = st.sidebar.number_input("Engine Size (L)", 0.5, 8.0, 2.0, 0.1)  

ext_color = st.sidebar.selectbox("Exterior Color", EXT_COLORS)
int_color = st.sidebar.selectbox("Interior Color", INT_COLORS)


if st.sidebar.button("Predict Price"):
    input_data = {
    'brand': brand,
    'fuel_type': fuel,
    'transmission': transmission,
    'ext_col': ext_color,
    'int_col': int_color,
    'model_year': year,     
    'milage': mileage,       
    'engine': engine_size
    }

    price, confidence, feature_importance = predictor.predict(input_data)
    
    st.subheader("💰 Predicted Price")
    st.metric("Estimated Price", f"${price:,.0f}", delta=f"±${confidence:,.0f}")
    
    st.subheader("📊 Feature Importance")
    fig = create_feature_importance_chart(feature_importance)
    st.plotly_chart(fig, use_container_width=True)
