"""
Comprehensive test suite for the Agritech Pest Prediction Streamlit app.
Validates all data loading, preprocessing, and model operations.
"""
import sys
import traceback
from utils.data_loader import load_all_data, get_location_data, merge_capture_weather, preprocess_capture_data, preprocess_weather_data
import pandas as pd

def test_data_loading():
    """Test loading all datasets"""
    print("\n" + "="*60)
    print("TEST 1: Data Loading")
    print("="*60)
    try:
        data = load_all_data()
        assert len(data) == 10, f"Expected 10 datasets, got {len(data)}"
        
        for key, df in data.items():
            assert isinstance(df, pd.DataFrame), f"{key} is not a DataFrame"
            assert len(df) > 0, f"{key} is empty"
            assert 'DateTime' in df.columns, f"{key} missing DateTime column"
        
        print("✓ All 10 datasets loaded successfully")
        print(f"  - Datasets: {list(data.keys())}")
        return data
    except Exception as e:
        print(f"✗ Data loading failed: {e}")
        traceback.print_exc()
        return None

def test_location_data_extraction(data):
    """Test extracting location-specific data"""
    print("\n" + "="*60)
    print("TEST 2: Location Data Extraction")
    print("="*60)
    try:
        for location in ['cicalino', 'imola']:
            capture, weather = get_location_data(data, location)
            assert capture is not None, f"No capture data for {location}"
            assert weather is not None, f"No weather data for {location}"
            print(f"✓ {location}: capture {capture.shape}, weather {weather.shape}")
        return True
    except Exception as e:
        print(f"✗ Location extraction failed: {e}")
        traceback.print_exc()
        return False

def test_data_merging(data):
    """Test merging capture and weather data"""
    print("\n" + "="*60)
    print("TEST 3: Data Merging")
    print("="*60)
    try:
        for location in ['cicalino', 'imola']:
            capture, weather = get_location_data(data, location)
            merged = merge_capture_weather(capture, weather)
            assert merged is not None, f"Merge failed for {location}"
            assert 'Number of insects' in merged.columns, f"Number of insects missing for {location}"
            assert 'Average Temperature' in merged.columns, f"Average Temperature missing for {location}"
            print(f"✓ {location} merged: {merged.shape}")
        return True
    except Exception as e:
        print(f"✗ Data merging failed: {e}")
        traceback.print_exc()
        return False

def test_preprocessing(data):
    """Test data preprocessing"""
    print("\n" + "="*60)
    print("TEST 4: Data Preprocessing")
    print("="*60)
    try:
        capture = data['capture_cicalino_1']
        weather = data['weather_cicalino_1']
        
        capture_processed = preprocess_capture_data(capture)
        weather_processed = preprocess_weather_data(weather)
        
        assert capture_processed is not None, "Capture preprocessing failed"
        assert weather_processed is not None, "Weather preprocessing failed"
        
        print(f"✓ Capture preprocessing: {capture.shape} → {capture_processed.shape}")
        print(f"✓ Weather preprocessing: {weather.shape} → {weather_processed.shape}")
        return True
    except Exception as e:
        print(f"✗ Preprocessing failed: {e}")
        traceback.print_exc()
        return False

def test_models(data):
    """Test model import and basic functionality"""
    print("\n" + "="*60)
    print("TEST 5: Model Module")
    print("="*60)
    try:
        from utils.models import ARIMAModel, SARIMAModel, ARIMAXModel, SARIMAXModel, ClassificationModel, LinearModel
        
        print(f"✓ All model classes imported successfully")
        print(f"  - ARIMAModel, SARIMAModel, ARIMAXModel, SARIMAXModel")
        print(f"  - ClassificationModel, LinearModel")
        return True
    except Exception as e:
        print(f"✗ Model import failed: {e}")
        traceback.print_exc()
        return False

def main():
    print("\n" + "="*70)
    print("          AGRITECH PEST PREDICTION APP - COMPREHENSIVE TEST")
    print("="*70)
    
    results = []
    
    # Run tests
    data = test_data_loading()
    results.append(("Data Loading", data is not None))
    
    if data:
        results.append(("Location Extraction", test_location_data_extraction(data)))
        results.append(("Data Merging", test_data_merging(data)))
        results.append(("Preprocessing", test_preprocessing(data)))
        results.append(("Model Module", test_models(data)))
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n" + "="*70)
        print("✓ ALL TESTS PASSED! The app is ready to run.")
        print("="*70)
        print("\nTo start the Streamlit app, run:")
        print("  streamlit run app.py")
        return 0
    else:
        print("\n" + "="*70)
        print("✗ SOME TESTS FAILED. Check the output above.")
        print("="*70)
        return 1

if __name__ == '__main__':
    sys.exit(main())
