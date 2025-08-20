🚗 Car Price Predictor

A machine learning web application built with Streamlit that predicts used car prices based on various features like brand, year, mileage, engine size, fuel type, transmission, and body type.

✨ Features

📊 Exploratory Data Analysis (EDA): Insights into car dataset (distributions, correlations, outliers).

🤖 ML Model (Gradient Boosting): Trained on car dataset to predict prices.

🛠️ Feature Engineering: Age of car, mileage per year, categorical encoding.

🎨 Interactive UI: Enter car details via Streamlit interface.

🔍 Model Insights: Shows feature importance and confidence range (±15%).




🚀 Installation & Usage

1️⃣ Clone the Repository
git clone https://github.com/ujjwalraj16/car-price-predictor.git

cd car-price-predictor-streamlit

2️⃣ Create Virtual Environment

python -m venv venv

source venv/bin/activate   # On Mac/Linux

venv\Scripts\activate      # On Windows

3️⃣ Install Dependencies

pip install -r requirements.txt

4️⃣ Run the Streamlit App

streamlit run app.py





🧠 Model Details

Algorithm: Gradient Boosting Regressor

Metrics: R² score on train/test split

Feature Importance visualization for interpretability
