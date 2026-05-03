import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class WeatherDataPreprocessor:
    """
    Enhanced data preprocessing that preserves location information
    and prepares data for location-aware forecasting
    """
    
    def __init__(self, data_path):
        self.data = pd.read_csv("cleaned_weather.csv")
        self.location_encoder = None
        self.country_encoder = None
        self.processed_data = None
        
    def load_and_clean_data(self):
        """Load and perform initial data cleaning"""
        # Check for missing values
        print("Missing values:\n", self.data.isnull().sum())
        
        # Drop rows with missing temperature values
        self.data = self.data.dropna(subset=['temperature'])
        
        # Ensure location columns exist
        if 'location_name' not in self.data.columns:
            self.data['location_name'] = 'Unknown'
        if 'country' not in self.data.columns:
            self.data['country'] = 'Unknown'
            
        print(f"\nData shape after cleaning: {self.data.shape}")
        print(f"Unique locations: {self.data['location_name'].nunique()}")
        print(f"Unique countries: {self.data['country'].nunique()}")
        
        return self.data
    
    def encode_locations(self):
        """Encode categorical location variables"""
        # Encode location_name
        self.location_encoder = LabelEncoder()
        self.data['location_encoded'] = self.location_encoder.fit_transform(
            self.data['location_name'].astype(str)
        )
        
        # Encode country
        self.country_encoder = LabelEncoder()
        self.data['country_encoded'] = self.country_encoder.fit_transform(
            self.data['country'].astype(str)
        )
        
        print("Location encoding completed")
        print(f"Location classes: {self.location_encoder.classes_}")
        print(f"Country classes: {self.country_encoder.classes_}")
        
        return self.data
    
    def create_temporal_features(self, date_column='date'):
        """Create temporal features from date column"""
        if date_column in self.data.columns:
            self.data[date_column] = pd.to_datetime(self.data[date_column])
            
            self.data['year'] = self.data[date_column].dt.year
            self.data['month'] = self.data[date_column].dt.month
            self.data['day'] = self.data[date_column].dt.day
            self.data['day_of_week'] = self.data[date_column].dt.dayofweek
            self.data['day_of_year'] = self.data[date_column].dt.dayofyear
            self.data['quarter'] = self.data[date_column].dt.quarter
            
            print("Temporal features created")
        
        return self.data
    
    def create_seasonal_features(self):
        """Create seasonal features (cyclical encoding)"""
        # Seasonal encoding using sine/cosine transformation for cyclical features
        self.data['month_sin'] = np.sin(2 * np.pi * self.data['month'] / 12)
        self.data['month_cos'] = np.cos(2 * np.pi * self.data['month'] / 12)
        self.data['day_sin'] = np.sin(2 * np.pi * self.data['day_of_week'] / 7)
        self.data['day_cos'] = np.cos(2 * np.pi * self.data['day_of_week'] / 7)
        
        print("Seasonal features created")
        return self.data
    
    def detect_anomalies(self, column='temperature', threshold=3):
        """Detect anomalies using Z-score method per location"""
        self.data['anomaly'] = False
        
        for location in self.data['location_name'].unique():
            loc_mask = self.data['location_name'] == location
            loc_data = self.data.loc[loc_mask, column]
            
            mean = loc_data.mean()
            std = loc_data.std()
            
            z_scores = np.abs((loc_data - mean) / std)
            anomaly_mask = z_scores > threshold
            
            self.data.loc[loc_mask, 'anomaly'] = anomaly_mask
        
        anomaly_count = self.data['anomaly'].sum()
        print(f"Anomalies detected: {anomaly_count} ({anomaly_count/len(self.data)*100:.2f}%)")
        
        return self.data
    
    def apply_smoothing(self, column='temperature', window=3):
        """Apply rolling average smoothing per location"""
        self.data['temperature_smooth'] = self.data.groupby('location_name')[column].transform(
            lambda x: x.rolling(window=window, center=True, min_periods=1).mean()
        )
        
        print("Smoothing applied")
        return self.data
    
    def get_feature_columns(self):
        """Get list of feature columns for modeling"""
        feature_cols = [
            'location_encoded', 'country_encoded',
            'year', 'month', 'day', 'day_of_week', 'day_of_year', 'quarter',
            'month_sin', 'month_cos', 'day_sin', 'day_cos'
        ]
        return feature_cols
    
    def get_location_mapping(self):
        """Get mapping of location codes to names"""
        location_mapping = dict(zip(
            self.location_encoder.transform(self.location_encoder.classes_),
            self.location_encoder.classes_
        ))
        country_mapping = dict(zip(
            self.country_encoder.transform(self.country_encoder.classes_),
            self.country_encoder.classes_
        ))
        return location_mapping, country_mapping
    
    def prepare_data(self, date_column='date', target_column='temperature', 
                     anomaly_removal=True, apply_smooth=True):
        """Complete preprocessing pipeline"""
        print("\n=== Starting Data Preprocessing ===\n")
        
        self.load_and_clean_data()
        self.encode_locations()
        self.create_temporal_features(date_column)
        self.create_seasonal_features()
        self.detect_anomalies(column=target_column)
        
        if apply_smooth:
            self.apply_smoothing(column=target_column)
        
        if anomaly_removal:
            print(f"\nRemoving anomalies...")
            self.data = self.data[~self.data['anomaly']].copy()
            print(f"Data shape after anomaly removal: {self.data.shape}")
        
        self.processed_data = self.data
        print("\n=== Preprocessing Complete ===\n")
        
        return self.processed_data
    
    def save_processed_data(self, output_path):
        """Save processed data to CSV"""
        self.processed_data.to_csv(output_path, index=False)
        print(f"Processed data saved to {output_path}")
    
    def get_location_stats(self):
        """Get statistics for each location"""
        stats = self.processed_data.groupby(['country', 'location_name']).agg({
            'temperature': ['mean', 'min', 'max', 'std', 'count']
        }).round(2)
        return stats


if __name__ == "__main__":
    # Example usage
    preprocessor = WeatherDataPreprocessor('data/cleaned_weather.csv')
    processed_data = preprocessor.prepare_data()
    
    # Save processed data
    preprocessor.save_processed_data('data/processed_weather_with_locations.csv')
    
    # Print location statistics
    print("\n=== Location Statistics ===\n")
    print(preprocessor.get_location_stats())
