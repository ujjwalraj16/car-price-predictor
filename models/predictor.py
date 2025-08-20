# models/predictor.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib
import os

class CarPricePredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.is_trained = False
        self.data_path = 'data/car.csv'  # Kaggle dataset path
    
    def load_data(self) -> pd.DataFrame:
        df = pd.read_csv(self.data_path)
        df = df.drop(['car_ID', 'CarName'], axis=1, errors='ignore')  # Drop unnecessary columns
        return df

    def preprocess_data(self, df: pd.DataFrame, is_training: bool = True):
        df_processed = df.copy()

        # ✅ Normalize column names (align app + dataset)
        rename_map = {
            'year': 'model_year',   # unify year
            'mileage': 'milage'     # unify spelling
        }
        df_processed.rename(columns=rename_map, inplace=True)

        # ✅ Feature engineering
        if 'model_year' in df_processed.columns:
            df_processed['age'] = 2025 - df_processed['model_year']
        else:
            df_processed['age'] = np.nan

        if 'milage' in df_processed.columns:
            df_processed['mileage_per_year'] = df_processed['milage'] / np.maximum(df_processed['age'], 1)
        else:
            df_processed['mileage_per_year'] = 0

        # ✅ Encode categoricals
        categorical_columns = ['brand', 'fuel_type', 'transmission', 'body_type']
        for col in categorical_columns:
            if col in df_processed.columns:
                if is_training:
                    le = LabelEncoder()
                    df_processed[f'{col}_encoded'] = le.fit_transform(df_processed[col])
                    self.label_encoders[col] = le
                else:
                    le = self.label_encoders.get(col)
                    if le:
                        df_processed[f'{col}_encoded'] = df_processed[col].apply(
                            lambda x: le.transform([x])[0] if x in le.classes_ else -1
                        )
                    else:
                        df_processed[f'{col}_encoded'] = -1

        # ✅ Feature list (always consistent)
        feature_columns = [
            'model_year', 'milage', 'engine_size', 'age', 'mileage_per_year',
            'brand_encoded', 'fuel_type_encoded', 'transmission_encoded', 'body_type_encoded'
        ]

        # Handle missing cols gracefully
        for col in feature_columns:
            if col not in df_processed.columns:
                df_processed[col] = 0

        X = df_processed[feature_columns].values
        if is_training:
            self.feature_names = feature_columns
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)

        return X

    def train_model(self):
        df = self.load_data()
        X = self.preprocess_data(df, is_training=True)
        y = df['price'].values
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42)
        self.model.fit(X_train, y_train)
        
        train_r2 = r2_score(y_train, self.model.predict(X_train))
        test_r2 = r2_score(y_test, self.model.predict(X_test))
        print(f"Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
        
        self.is_trained = True
        self.save_model()

    def predict(self, input_data: dict):
        if not self.is_trained:
            self.train_model()
        
        df = pd.DataFrame([input_data])
        X = self.preprocess_data(df, is_training=False)
        prediction = self.model.predict(X)[0]
        confidence = prediction * 0.15  # ±15%
        
        feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
        return prediction, confidence, feature_importance

    def save_model(self):
        os.makedirs('data', exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }, 'data/model_weights.pkl')
        print("Model saved!")

    def load_model(self):
        if os.path.exists('data/model_weights.pkl'):
            data = joblib.load('data/model_weights.pkl')
            self.model = data['model']
            self.scaler = data['scaler']
            self.label_encoders = data['label_encoders']
            self.feature_names = data['feature_names']
            self.is_trained = True
            print("Model loaded successfully!")
            return True
        return False
