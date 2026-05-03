import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

class LocationAwareWeatherModel:
    """
    Location-aware weather forecasting model.
    Supports predictions for multiple locations and dates.
    """

    # ── Feature columns auto-detected from processed CSV ──────────────────────
    DEFAULT_FEATURE_COLS = [
        'location_encoded', 'country_encoded',
        'year', 'month', 'day', 'day_of_week', 'day_of_year', 'quarter',
        'month_sin', 'month_cos', 'day_sin', 'day_cos'
    ]

    def __init__(self, data_path):
        print(f"Loading data from: {data_path}")
        self.data = pd.read_csv(data_path)

        # ── Resolve feature columns ────────────────────────────────────────────
        # Use whichever DEFAULT columns actually exist in the CSV
        self.feature_columns = [
            c for c in self.DEFAULT_FEATURE_COLS if c in self.data.columns
        ]
        if not self.feature_columns:
            raise ValueError(
                "None of the expected feature columns were found in the CSV.\n"
                f"CSV columns: {self.data.columns.tolist()}\n"
                f"Expected: {self.DEFAULT_FEATURE_COLS}"
            )
        print(f"Feature columns detected ({len(self.feature_columns)}): {self.feature_columns}")

        # ── Build location/country encoders from the data ──────────────────────
        self.location_encoder = LabelEncoder()
        self.country_encoder  = LabelEncoder()

        if 'location_name' in self.data.columns:
            self.data['location_name'] = self.data['location_name'].astype(str).fillna('Unknown')
            self.location_encoder.fit(self.data['location_name'])
            if 'location_encoded' not in self.data.columns:
                self.data['location_encoded'] = self.location_encoder.transform(self.data['location_name'])

        if 'country' in self.data.columns:
            self.data['country'] = self.data['country'].astype(str).fillna('Unknown')
            self.country_encoder.fit(self.data['country'])
            if 'country_encoded' not in self.data.columns:
                self.data['country_encoded'] = self.country_encoder.transform(self.data['country'])

        self.models       = {}
        self.global_model = None
        self.metrics      = {}

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _prepare_features_and_target(self, target_col='temperature'):
        """Return (X, y) using self.feature_columns."""
        missing = [c for c in self.feature_columns if c not in self.data.columns]
        if missing:
            raise KeyError(f"These feature columns are missing from the data: {missing}")

        X = self.data[self.feature_columns].copy()
        y = self.data[target_col].copy()

        # Drop rows where target is NaN
        valid = y.notna()
        X, y = X[valid], y[valid]

        # Fill remaining NaNs in features with column means
        X = X.fillna(X.mean(numeric_only=True))
        return X, y

    # ── Training ───────────────────────────────────────────────────────────────

    def train_global_model(self, test_size=0.2, random_state=42):
        """Train a single XGBoost model on all locations combined."""
        print("\n=== Training Global XGBoost Model ===\n")

        X, y = self._prepare_features_and_target()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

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

        train_mae = mean_absolute_error(y_train, self.global_model.predict(X_train))
        test_pred = self.global_model.predict(X_test)
        test_mae  = mean_absolute_error(y_test, test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

        self.metrics['global'] = {
            'train_mae': round(train_mae, 4),
            'test_mae':  round(test_mae,  4),
            'test_rmse': round(test_rmse,  4)
        }

        print(f"Train MAE : {train_mae:.4f}")
        print(f"Test  MAE : {test_mae:.4f}")
        print(f"Test  RMSE: {test_rmse:.4f}")
        return self.global_model

    def train_location_specific_models(self, test_size=0.2, random_state=42,
                                        min_samples=20):
        """Train one XGBoost model per location."""
        print("\n=== Training Location-Specific Models ===\n")

        if 'location_name' not in self.data.columns:
            print("No 'location_name' column – skipping location-specific training.")
            return {}

        X_all, y_all = self._prepare_features_and_target()

        for location in self.data['location_name'].unique():
            mask  = self.data['location_name'] == location
            X_loc = X_all[mask]
            y_loc = y_all[mask]

            if len(X_loc) < min_samples:
                continue

            X_train, X_test, y_train, y_test = train_test_split(
                X_loc, y_loc, test_size=test_size, random_state=random_state
            )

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

            test_pred = model.predict(X_test)
            test_mae  = mean_absolute_error(y_test, test_pred)
            test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

            self.models[location] = model
            self.metrics[location] = {
                'test_mae':  round(test_mae,  4),
                'test_rmse': round(test_rmse,  4),
                'samples':   int(len(X_loc))
            }
            print(f"  {location:30s}  MAE={test_mae:.4f}  RMSE={test_rmse:.4f}")

        print(f"\nLocation-specific models trained: {len(self.models)}")
        return self.models

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict_temperature(self, location_name, country, date,
                             use_location_model=True):
        """
        Predict temperature for a given location and date.

        Parameters
        ----------
        location_name : str   e.g. 'London'
        country       : str   e.g. 'United Kingdom'
        date          : str or datetime  'YYYY-MM-DD'
        use_location_model : bool  prefer location-specific model when available

        Returns
        -------
        dict with prediction result and metadata
        """
        try:
            if isinstance(date, str):
                date = pd.to_datetime(date)

            features = self._create_feature_vector(location_name, country, date)

            if use_location_model and location_name in self.models:
                model      = self.models[location_name]
                model_type = 'location_specific'
            elif self.global_model is not None:
                model      = self.global_model
                model_type = 'global'
            else:
                return {
                    'success': False,
                    'error': 'No trained model available. Run train_global_model() first.'
                }

            prediction = float(model.predict(features)[0])

            return {
                'success':               True,
                'location':              location_name,
                'country':               country,
                'date':                  str(date.date()),
                'predicted_temperature': round(prediction, 2),
                'unit':                  'Celsius',
                'model_type':            model_type,
                'confidence':            'High' if model_type == 'location_specific' else 'Medium'
            }

        except Exception as e:
            return {'success': False, 'error': str(e)}

    def _create_feature_vector(self, location_name, country, date):
        """Build a 1-row feature array matching self.feature_columns."""

        # ── Encode location ──────────────────────────────────────────────────
        try:
            loc_code = int(self.location_encoder.transform([location_name])[0])
        except ValueError:
            loc_code = 0   # unseen location → fallback

        # ── Encode country ───────────────────────────────────────────────────
        try:
            cty_code = int(self.country_encoder.transform([country])[0])
        except ValueError:
            cty_code = 0   # unseen country → fallback

        # ── Temporal features ────────────────────────────────────────────────
        year        = date.year
        month       = date.month
        day         = date.day
        day_of_week = date.dayofweek
        day_of_year = date.timetuple().tm_yday
        quarter     = (month - 1) // 3 + 1

        # ── Cyclical (seasonal) encoding ─────────────────────────────────────
        month_sin = np.sin(2 * np.pi * month       / 12)
        month_cos = np.cos(2 * np.pi * month       / 12)
        day_sin   = np.sin(2 * np.pi * day_of_week /  7)
        day_cos   = np.cos(2 * np.pi * day_of_week /  7)

        full_values = {
            'location_encoded': loc_code,
            'country_encoded':  cty_code,
            'year':             year,
            'month':            month,
            'day':              day,
            'day_of_week':      day_of_week,
            'day_of_year':      day_of_year,
            'quarter':          quarter,
            'month_sin':        month_sin,
            'month_cos':        month_cos,
            'day_sin':          day_sin,
            'day_cos':          day_cos,
        }

        # Return only the columns the model was trained on, in correct order
        row = [[full_values[c] for c in self.feature_columns]]
        return np.array(row, dtype=float)

    # ── Batch prediction ───────────────────────────────────────────────────────

    def batch_predict(self, predictions_df):
        """
        Predict for a DataFrame with columns: location_name, country, date.
        Returns a DataFrame of results.
        """
        results = []
        for _, row in predictions_df.iterrows():
            result = self.predict_temperature(
                location_name=row['location_name'],
                country=row['country'],
                date=row['date']
            )
            results.append(result)
        return pd.DataFrame(results)

    # ── Persistence ────────────────────────────────────────────────────────────

    def save_models(self, model_dir='models/'):
        os.makedirs(model_dir, exist_ok=True)

        if self.global_model:
            path = os.path.join(model_dir, 'global_model.pkl')
            with open(path, 'wb') as f:
                pickle.dump(self.global_model, f)
            print(f"Global model saved → {path}")

        for location, model in self.models.items():
            safe = location.replace(' ', '_').replace('/', '_').replace("'", '')
            path = os.path.join(model_dir, f'location_{safe}.pkl')
            with open(path, 'wb') as f:
                pickle.dump(model, f)

        # Also save encoders so predictions work after reload
        enc_path = os.path.join(model_dir, 'encoders.pkl')
        with open(enc_path, 'wb') as f:
            pickle.dump({
                'location_encoder': self.location_encoder,
                'country_encoder':  self.country_encoder,
                'feature_columns':  self.feature_columns,
            }, f)

        print(f"Location models saved: {len(self.models)}")
        print(f"Encoders saved → {enc_path}")

    def load_models(self, model_dir='models/'):
        # Load encoders first
        enc_path = os.path.join(model_dir, 'encoders.pkl')
        if os.path.exists(enc_path):
            with open(enc_path, 'rb') as f:
                enc = pickle.load(f)
            self.location_encoder = enc['location_encoder']
            self.country_encoder  = enc['country_encoder']
            self.feature_columns  = enc['feature_columns']
            print("Encoders loaded")

        # Load global model
        global_path = os.path.join(model_dir, 'global_model.pkl')
        if os.path.exists(global_path):
            with open(global_path, 'rb') as f:
                self.global_model = pickle.load(f)
            print("Global model loaded")

        # Load location models
        for fname in os.listdir(model_dir):
            if fname.startswith('location_') and fname.endswith('.pkl'):
                with open(os.path.join(model_dir, fname), 'rb') as f:
                    model = pickle.load(f)
                loc = fname.replace('location_', '').replace('.pkl', '').replace('_', ' ')
                self.models[loc] = model

        print(f"Location models loaded: {len(self.models)}")

    # ── Info ───────────────────────────────────────────────────────────────────

    def get_model_info(self):
        return {
            'global_model_trained':    self.global_model is not None,
            'location_models_trained': len(self.models),
            'locations':               list(self.models.keys()),
            'feature_columns':         self.feature_columns,
            'metrics':                 self.metrics
        }

    def get_available_locations(self):
        """Return sorted list of locations in training data."""
        if 'location_name' in self.data.columns:
            return sorted(self.data['location_name'].unique().tolist())
        return []

    def get_countries_for_location(self, location_name):
        """Return countries associated with a given location."""
        if 'location_name' in self.data.columns and 'country' in self.data.columns:
            mask = self.data['location_name'] == location_name
            return sorted(self.data.loc[mask, 'country'].unique().tolist())
        return []


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Build path relative to THIS script's location, not the working directory
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH  = os.path.join(SCRIPT_DIR, '..', 'data', 'processed_weather_with_locations.csv')

    print("=" * 60)
    print("  Location-Aware Weather Model — Training")
    print("=" * 60)

    model = LocationAwareWeatherModel(DATA_PATH)

    # Train global model (feature_columns already set inside __init__)
    model.train_global_model()

    # Train per-location models
    model.train_location_specific_models()

    # Sample prediction using first available location
    locations  = model.get_available_locations()
    sample_loc = locations[0] if locations else 'London'
    countries  = model.get_countries_for_location(sample_loc)
    sample_cty = countries[0] if countries else 'Unknown'

    result = model.predict_temperature(
        location_name=sample_loc,
        country=sample_cty,
        date='2026-06-01'
    )

    print("\n=== Sample Prediction ===")
    for k, v in result.items():
        print(f"  {k}: {v}")

    # Save everything
    MODELS_DIR = os.path.join(SCRIPT_DIR, '..', 'models')
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save_models(MODELS_DIR + os.sep)

    print(f"\n✅ Done! Models saved to {MODELS_DIR}")
