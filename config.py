import pandas as pd

# Load your dataset
DATA_PATH = "data/car.csv"   # adjust path if your CSV is in another folder
df = pd.read_csv(DATA_PATH)

# Available options for form inputs (loaded dynamically)
AVAILABLE_BRANDS = sorted(df['brand'].dropna().unique().tolist())
FUEL_TYPES = sorted(df['fuel_type'].dropna().unique().tolist())
TRANSMISSION_TYPES = sorted(df['transmission'].dropna().unique().tolist())

# No "body" column in your dataset → replacing with exterior color options
EXT_COLORS = sorted(df['ext_col'].dropna().unique().tolist())
INT_COLORS = sorted(df['int_col'].dropna().unique().tolist())

# Model configuration
MODEL_CONFIG = {
    'n_estimators': 200,
    'learning_rate': 0.1,
    'max_depth': 6,
    'random_state': 42
}

# Data generation / split settings
DATA_GENERATION = {
    'test_size': 0.2,
    'random_state': 42
}

# UI Configuration
UI_CONFIG = {
    'primary_color': '#1f77b4',
    'secondary_color': '#ff7f0e',
    'background_color': '#f8f9fa'
}
