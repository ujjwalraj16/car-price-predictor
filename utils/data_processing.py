import streamlit as st
import pandas as pd
import numpy as np
import re
from typing import Dict, List, Any
from config import AVAILABLE_BRANDS, FUEL_TYPES, TRANSMISSION_TYPES, EXT_COLORS, INT_COLORS

class DataProcessor:
    def __init__(self):
        # Update to match actual dataset schema
        self.numerical_features = ['model_year', 'milage', 'engine_size']
        self.categorical_features = ['brand', 'fuel_type', 'transmission', 'ext_col', 'int_col']
    
    def extract_engine_size(self, engine_str: str) -> float:
        """Extract numeric engine size (Liters) from engine string."""
        if pd.isna(engine_str):
            return None
        match = re.search(r'(\d+(\.\d+)?)L', str(engine_str))
        if match:
            return float(match.group(1))
        return None

    def validate_input(self, input_data: Dict[str, Any]) -> Dict[str, List[str]]:
        errors = {'warnings': [], 'errors': []}

        # Year
        if input_data.get('model_year', 0) < 1990 or input_data.get('model_year', 0) > 2025:
            errors['errors'].append("Year must be between 1990 and 2025")

        # Mileage
        if input_data.get('milage', -1) < 0:
            errors['errors'].append("Mileage cannot be negative")
        elif input_data.get('milage', 0) > 300000:
            errors['warnings'].append("Very high mileage - price prediction may be less accurate")

        # Engine size
        if input_data.get('engine_size', 0) < 0.5 or input_data.get('engine_size', 0) > 8.0:
            errors['errors'].append("Engine size must be between 0.5L and 8.0L")

        # Brand validation
        brand = input_data.get('brand', '').strip()
        if brand not in AVAILABLE_BRANDS:
            errors['errors'].append(f"Brand '{brand}' is not recognized. Please select a valid brand.")

        return errors

    def create_summary_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create summary statistics for the dataset"""
        return {
            'total_records': len(df),
            'avg_price': df['price'].mean() if 'price' in df else None,
            'median_price': df['price'].median() if 'price' in df else None,
            'price_std': df['price'].std() if 'price' in df else None,
            'avg_year': df['model_year'].mean() if 'model_year' in df else None,
            'avg_mileage': df['milage'].mean() if 'milage' in df else None,
            'brand_distribution': df['brand'].value_counts().to_dict() if 'brand' in df else {}
        }
    
    def detect_outliers(self, df: pd.DataFrame, column: str) -> pd.Series:
        """Detect outliers using IQR method"""
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        return (df[column] < lower_bound) | (df[column] > upper_bound)


# Streamlit app
if __name__ == "__main__":
    st.title("Car Data Input")

    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = {'price': [], 'model_year': [], 'milage': [], 'brand': [], 'engine_size': []}

    # Input form
    with st.form("car_data_form"):
        price = st.number_input("Enter price:", min_value=0, step=1000)
        year = st.number_input("Enter year:", min_value=1990, max_value=2025, step=1)
        mileage = st.number_input("Enter mileage:", min_value=0, max_value=300000, step=1000)
        brand = st.text_input("Enter brand:")
        engine_size = st.number_input("Engine Size (L):", min_value=0.5, max_value=8.0, step=0.1)

        # Submit button
        submitted = st.form_submit_button("Add Car")
        if submitted:
            st.session_state.data['price'].append(price)
            st.session_state.data['model_year'].append(year)
            st.session_state.data['milage'].append(mileage)
            st.session_state.data['brand'].append(brand)
            st.session_state.data['engine_size'].append(engine_size)
            st.success("Car added successfully!")

    # Display current data
    if st.session_state.data['price']:
        df = pd.DataFrame(st.session_state.data)
        st.write("Current Data:")
        st.dataframe(df)

        # Summary stats
        processor = DataProcessor()
        stats = processor.create_summary_stats(df)
        st.write("Summary Statistics:")
        st.json(stats)
