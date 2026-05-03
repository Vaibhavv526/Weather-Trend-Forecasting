# !/usr/bin/env python
"""
Complete Workflow Script for Location-Aware Weather Forecasting
Demonstrates: Data Preprocessing → Model Training → Predictions
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import sys

# Import custom modules
from data_preprocessing import WeatherDataPreprocessor
from location_aware_model import LocationAwareWeatherModel


def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def step_1_preprocess_data():
    """Step 1: Preprocess data and preserve location information"""
    print_section("STEP 1: DATA PREPROCESSING")
    
    # Check if data file exists
    if not os.path.exists('cleaned_weather.csv'):
        print("❌ Error: 'cleaned_weather.csv' not found!")
        print("Please ensure your data file is in the 'data' directory.")
        return False
    
    try:
        # Initialize preprocessor
        preprocessor = WeatherDataPreprocessor('cleaned_weather.csv')
        
        # Run complete preprocessing pipeline
        processed_data = preprocessor.prepare_data(
            date_column='date',
            target_column='temperature',
            anomaly_removal=True,
            apply_smooth=True
        )
        
        # Display statistics
        print("\n📊 Data Summary:")
        print(f"  • Total samples: {len(processed_data)}")
        print(f"  • Unique locations: {processed_data['location_name'].nunique()}")
        print(f"  • Unique countries: {processed_data['country'].nunique()}")
        print(f"  • Date range: {processed_data['date'].min()} to {processed_data['date'].max()}")
        
        # Save processed data
        output_path = 'data/processed_weathe_with_locations.csv'
        preprocessor.save_processed_data(output_path)
        
        print(f"\n✅ Processed data saved to: {output_path}")
        
        # Display location statistics
        print("\n📍 Location Statistics (sample):")
        stats = preprocessor.get_location_stats()
        print(stats.head(10))
        
        return True
    
    except Exception as e:
        print(f"❌ Error during preprocessing: {str(e)}")
        return False


def step_2_train_models():
    """Step 2: Train global and location-specific models"""
    print_section("STEP 2: MODEL TRAINING")
    
    # Check if processed data exists
    if not os.path.exists('data/processed_weather_with_locations.csv'):
        print("❌ Error: Processed data not found!")
        print("Please run step 1 (preprocessing) first.")
        return False
    
    try:
        # Initialize model
        print("Loading data...")
        model = LocationAwareWeatherModel('data/processed_weather_with_locations.csv')
        
        # Prepare features
        feature_cols = [
            'location_encoded', 'country_encoded',
            'year', 'month', 'day', 'day_of_week', 'day_of_year', 'quarter',
            'month_sin', 'month_cos', 'day_sin', 'day_cos'
        ]
        model.feature_columns = feature_cols
        
        # Train global model
        print("\n🌍 Training Global Model...")
        model.train_global_model()
        
        # Train location-specific models
        print("\n🏙️ Training Location-Specific Models...")
        model.train_location_specific_models()
        
        # Save models
        print("\n💾 Saving trained models...")
        os.makedirs('models', exist_ok=True)
        model.save_models('models/')
        
        # Display model info
        model_info = model.get_model_info()
        print("\n📈 Model Information:")
        print(f"  • Global model trained: {'✅ Yes' if model_info['global_model_trained'] else '❌ No'}")
        print(f"  • Location-specific models: {model_info['location_models_trained']}")
        print(f"  • Unique locations covered: {len(model_info['locations'])}")
        
        print("\n✅ Models trained and saved successfully!")
        return True
    
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        return False


def step_3_single_prediction():
    """Step 3: Make a single prediction"""
    print_section("STEP 3: SINGLE LOCATION PREDICTION")
    
    # Check if models exist
    if not os.path.exists('models/global_model.pkl'):
        print("❌ Error: Trained models not found!")
        print("Please run step 2 (training) first.")
        return False
    
    try:
        # Load model
        print("Loading trained models...")
        model = LocationAwareWeatherModel('data/processed_weather_with_locations.csv')
        model.load_models('models/')
        
        # Get available locations
        available_locations = model.data['location_name'].unique().tolist()
        
        print(f"\n📍 Available locations ({len(available_locations)}):")
        for i, loc in enumerate(available_locations[:10], 1):
            print(f"   {i}. {loc}")
        if len(available_locations) > 10:
            print(f"   ... and {len(available_locations) - 10} more")
        
        # Example predictions
        print("\n🔮 Making Sample Predictions:\n")
        
        sample_predictions = [
            {
                'location': available_locations[0] if available_locations else 'Bhubaneswar',
                'country': 'India',
                'date': pd.Timestamp(datetime.now() + timedelta(days=7))
            },
            {
                'location': available_locations[0] if available_locations else 'Bhubaneswar',
                'country': 'India',
                'date': pd.Timestamp(datetime.now() + timedelta(days=30))
            },
            {
                'location': available_locations[0] if available_locations else 'Bhubaneswar',
                'country': 'India',
                'date': pd.Timestamp(datetime.now() + timedelta(days=60))
            }
        ]
        
        for pred in sample_predictions:
            result = model.predict_temperature(
                location_name=pred['location'],
                country=pred['country'],
                date=pred['date']
            )
            
            if result['success']:
                print(f"✅ {pred['location']}, {pred['country']} ({pred['date']})")
                print(f"   Temperature: {result['predicted_temperature']}°C")
                print(f"   Model: {result['model_type']} | Confidence: {result['confidence']}\n")
            else:
                print(f"❌ Prediction failed for {pred['location']}: {result['error']}\n")
        
        return True
    
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        return False


def step_4_batch_predictions():
    """Step 4: Make batch predictions from CSV"""
    print_section("STEP 4: BATCH PREDICTIONS")
    
    try:
        # Load model
        print("Loading trained models...")
        model = LocationAwareWeatherModel('data/processed_weather_with_locations.csv')
        model.load_models('models/')
        
        # Create sample batch data
        print("\n📋 Creating sample batch prediction request...\n")
        
        locations = model.data['location_name'].unique().tolist()[:3]
        countries = ['India', 'USA', 'UK']
        
        batch_data = {
            'location_name': locations,
            'country': countries[:len(locations)],
            'date': [
                (datetime.now() + timedelta(days=10)).date(),
                (datetime.now() + timedelta(days=20)).date(),
                (datetime.now() + timedelta(days=30)).date()
            ]
        }
        
        batch_df = pd.DataFrame(batch_data)
        
        # Save batch request
        batch_df.to_csv('batch_prediction_request.csv', index=False)
        print("Batch request saved to: batch_prediction_request.csv\n")
        print(batch_df)
        
        # Make batch predictions
        print("\n🔮 Making batch predictions...\n")
        results = model.batch_predict(batch_df)
        
        # Save results
        results.to_csv('batch_prediction_results.csv', index=False)
        print("\nResults saved to: batch_prediction_results.csv\n")
        print(results.to_string(index=False))
        
        return True
    
    except Exception as e:
        print(f"❌ Error during batch prediction: {str(e)}")
        return False


def step_5_launch_streamlit_app():
    """Step 5: Instructions to launch Streamlit app"""
    print_section("STEP 5: LAUNCH STREAMLIT APP")
    
    print("🚀 To launch the interactive Streamlit app, run:\n")
    print("   streamlit run streamlit_app.py\n")
    print("Then open your browser and navigate to: http://localhost:8501\n")
    print("You can now:")
    print("  • Select location and country from dropdowns")
    print("  • Choose any future date with the date picker")
    print("  • Get instant temperature predictions")
    print("  • Make batch predictions from CSV files")
    print("  • View model performance metrics")


def main():
    """Run the complete workflow"""
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*10 + "🌤️  WEATHER TREND FORECASTING - COMPLETE WORKFLOW" + " "*9 + "║")
    print("╚" + "="*68 + "╝")
    
    # Run each step
    steps = [
        ("Step 1: Data Preprocessing", step_1_preprocess_data),
        ("Step 2: Model Training", step_2_train_models),
        ("Step 3: Single Prediction", step_3_single_prediction),
        ("Step 4: Batch Predictions", step_4_batch_predictions),
        ("Step 5: Streamlit App", step_5_launch_streamlit_app),
    ]
    
    completed_steps = 0
    
    for step_name, step_func in steps:
        try:
            if step_name == "Step 5: Streamlit App":
                # Just display instructions for step 5
                step_func()
                completed_steps += 1
            else:
                # Run other steps
                if step_func():
                    completed_steps += 1
                else:
                    print(f"\n⚠️  Stopping at {step_name}")
                    break
        except KeyboardInterrupt:
            print("\n\n⚠️  Workflow interrupted by user.")
            break
        except Exception as e:
            print(f"\n❌ Unexpected error in {step_name}: {str(e)}")
            break
    
    # Summary
    print_section("WORKFLOW SUMMARY")
    print(f"Completed: {completed_steps}/{len(steps)} steps\n")
    
    if completed_steps == len(steps):
        print("✅ All steps completed successfully!")
        print("\n📚 Next Steps:")
        print("  1. Review the UPGRADE_GUIDE.md for detailed documentation")
        print("  2. Run 'streamlit run streamlit_app.py' to launch the app")
        print("  3. Make predictions for different locations and dates")
        print("  4. Deploy to cloud (Streamlit Cloud, AWS, Heroku, etc.)")
    else:
        print("⚠️  Workflow incomplete. Please check the errors above and retry.")
    
    print("\n")


if __name__ == "__main__":
    main()
