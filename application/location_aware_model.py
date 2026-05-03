import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pickle
import warnings

warnings.filterwarnings('ignore')

class LocationAwareWeatherModel:
    """
    Location-aware weather forecasting model
    Supports predictions for multiple locations and dates
    """
    
    def __init__(self, data_path):
        self.data = pd.read_csv(data_path)
        self.models = {}  # Dictionary to store per-location models
        self.global_model = None
        self.location_encoders = {}
        self.country_encoders = {}
        self.feature_columns = None
        self.metrics = {}
        
    def prepare_features_and_target(self, feature_cols, target_col='temperature'):
        """Prepare features and target variables"""
        X = self.data[feature_cols].copy()
        y = self.data[target_col].copy()
        
        # Handle any missing values in features
        X = X.fillna(X.mean())
        
        self.feature_columns = feature_cols
        return X, y
    
    def train_global_model(self, test_size=0.2, random_state=42):
        """Train a single global model using all locations"""
        print("\n=== Training Global XGBoost Model ===\n")
        
        X, y = self.prepare_features_and_target(self.feature_columns)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train XGBoost model
        self.global_model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            verbosity=0
        )
        
        self.global_model.fit(X_train, y_train)
        
        # Evaluate
        train_pred = self.global_model.predict(X_train)
        test_pred = self.global_model.predict(X_test)
        
        train_mae = mean_absolute_error(y_train, train_pred)
        test_mae = mean_absolute_error(y_test, test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        
        self.metrics['global'] = {
            'train_mae': train_mae,
            'test_mae': test_mae,
            'test_rmse': test_rmse
        }
        
        print(f"Train MAE: {train_mae:.4f}")
        print(f"Test MAE: {test_mae:.4f}")
        print(f"Test RMSE: {test_rmse:.4f}")
        
        return self.global_model
    
    def train_location_specific_models(self, test_size=0.2, random_state=42):
        """Train separate models for each location"""
        print("\n=== Training Location-Specific Models ===\n")
        
        locations = self.data['location_name'].unique()
        
        for location in locations:
            print(f"\nTraining model for {location}...")
            
            # Filter data for this location
            loc_data = self.data[self.data['location_name'] == location].copy()
            
            if len(loc_data) < 20:  # Skip locations with too little data
                print(f"  Skipping {location} (only {len(loc_data)} samples)")
                continue
            
            X, y = self.prepare_features_and_target(self.feature_columns)
            loc_mask = self.data['location_name'] == location
            X_loc = X[loc_mask]
            y_loc = y[loc_mask]
            
            if len(X_loc) < 10:
                continue
            
            X_train, X_test, y_train, y_test = train_test_split(
                X_loc, y_loc, test_size=test_size, random_state=random_state
            )
            
            # Train model for this location
            model = xgb.XGBRegressor(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                verbosity=0
            )
            
            model.fit(X_train, y_train)
            
            # Evaluate
            test_pred = model.predict(X_test)
            test_mae = mean_absolute_error(y_test, test_pred)
            test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
            
            self.models[location] = model
            self.metrics[location] = {
                'test_mae': test_mae,
                'test_rmse': test_rmse,
                'samples': len(loc_data)
            }
            
            print(f"  Test MAE: {test_mae:.4f}, RMSE: {test_rmse:.4f}")
        
        print(f"\nLocation-specific models trained: {len(self.models)}")
        return self.models
    
    def predict_temperature(self, location_name, country, date, use_location_model=True):
        """
        Predict temperature for a specific location and date
        
        Parameters:
        - location_name: str, name of the location/city
        - country: str, name of the country
        - date: str or datetime, prediction date (YYYY-MM-DD format)
        - use_location_model: bool, use location-specific model if available
        
        Returns:
        - dict with prediction, confidence, and metadata
        """
        try:
            # Convert date to datetime if string
            if isinstance(date, str):
                date = pd.to_datetime(date)
            
            # Create feature vector
            features = self._create_feature_vector(location_name, country, date)
            
            # Choose model
            if use_location_model and location_name in self.models:
                model = self.models[location_name]
                model_type = 'location_specific'
            elif self.global_model is not None:
                model = self.global_model
                model_type = 'global'
            else:
                return {
                    'success': False,
                    'error': 'No trained model available'
                }
            
            # Make prediction
            prediction = model.predict(features)[0]
            
            return {
                'success': True,
                'location': location_name,
                'country': country,
                'date': str(date.date()),
                'predicted_temperature': round(prediction, 2),
                'unit': 'Celsius',
                'model_type': model_type,
                'confidence': 'High' if model_type == 'location_specific' else 'Medium'
            }
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _create_feature_vector(self, location_name, country, date):
        """Create feature vector for prediction"""
        # Get encoded values
        if location_name not in self.location_encoders:
            # Use a default encoding if location not seen before
            location_code = hash(location_name) % 100
        else:
            location_code = self.location_encoders[location_name]
        
        if country not in self.country_encoders:
            country_code = hash(country) % 50
        else:
            country_code = self.country_encoders[country]
        
        # Extract temporal features
        year = date.year
        month = date.month
        day = date.day
        day_of_week = date.dayofweek
        day_of_year = date.timetuple().tm_yday
        quarter = (month - 1) // 3 + 1
        
        # Seasonal features (cyclical encoding)
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)
        day_sin = np.sin(2 * np.pi * day_of_week / 7)
        day_cos = np.cos(2 * np.pi * day_of_week / 7)
        
        # Create feature array
        feature_vector = np.array([[
            location_code, country_code,
            year, month, day, day_of_week, day_of_year, quarter,
            month_sin, month_cos, day_sin, day_cos
        ]])
        
        return feature_vector
    
    def batch_predict(self, predictions_df):
        """
        Make predictions for multiple locations and dates
        
        Parameters:
        - predictions_df: DataFrame with columns ['location_name', 'country', 'date']
        
        Returns:
        - DataFrame with predictions
        """
        results = []
        
        for idx, row in predictions_df.iterrows():
            result = self.predict_temperature(
                location_name=row['location_name'],
                country=row['country'],
                date=row['date']
            )
            results.append(result)
        
        return pd.DataFrame(results)
    
    def save_models(self, model_dir='models/'):
        """Save all trained models"""
        import os
        os.makedirs(model_dir, exist_ok=True)
        
        # Save global model
        if self.global_model:
            with open(f'{model_dir}global_model.pkl', 'wb') as f:
                pickle.dump(self.global_model, f)
            print("Global model saved")
        
        # Save location models
        for location, model in self.models.items():
            safe_name = location.replace(' ', '_').replace('/', '_')
            with open(f'{model_dir}location_{safe_name}.pkl', 'wb') as f:
                pickle.dump(model, f)
        
        print(f"Location models saved ({len(self.models)} locations)")
    
    def load_models(self, model_dir='models/'):
        """Load previously trained models"""
        import os
        
        # Load global model
        global_path = f'{model_dir}global_model.pkl'
        if os.path.exists(global_path):
            with open(global_path, 'rb') as f:
                self.global_model = pickle.load(f)
            print("Global model loaded")
        
        # Load location models
        for file in os.listdir(model_dir):
            if file.startswith('location_'):
                with open(f'{model_dir}{file}', 'rb') as f:
                    model = pickle.load(f)
                    location_name = file.replace('location_', '').replace('.pkl', '').replace('_', ' ')
                    self.models[location_name] = model
        
        print(f"Location models loaded ({len(self.models)} locations)")
    
    def get_model_info(self):
        """Get information about trained models"""
        info = {
            'global_model_trained': self.global_model is not None,
            'location_models_trained': len(self.models),
            'locations': list(self.models.keys()),
            'metrics': self.metrics
        }
        return info


if __name__ == "__main__":
    # Example usage
    weather_model = LocationAwareWeatherModel('data/processed_weather_with_locations.csv')
    
    # Train models
    weather_model.train_global_model()
    weather_model.train_location_specific_models()
    
    # Make predictions
    pred = weather_model.predict_temperature(
        location_name='Bhubaneswar',
        country='India',
        date='2026-05-15'
    )
    print("\n=== Sample Prediction ===")
    print(pred)
    
    # Save models
    weather_model.save_models()