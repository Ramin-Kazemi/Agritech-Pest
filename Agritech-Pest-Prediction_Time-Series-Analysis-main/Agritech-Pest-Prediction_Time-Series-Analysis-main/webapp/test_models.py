import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from utils.data_loader import load_all_data
from utils.models import ARIMAModel, SARIMAModel, ARIMAXModel, SARIMAXModel

# Load data
data = load_all_data()
capture_data = data['capture_cicalino_1'].copy()

# Get target variable
ts_data = capture_data[['DateTime', 'New catches']].dropna()
ts_data = ts_data.set_index('DateTime')

print("Testing ARIMA Model...")
try:
    arima_model = ARIMAModel()
    result = arima_model.fit(ts_data.values.flatten(), order=(1, 1, 1))
    print("ARIMA: OK")
except Exception as e:
    print(f"ARIMA ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\nTesting SARIMA Model...")
try:
    sarima_model = SARIMAModel()
    result = sarima_model.fit(ts_data.values.flatten(), order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))
    print("SARIMA: OK")
except Exception as e:
    print(f"SARIMA ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\nTesting ARIMAX Model...")
try:
    weather_data = data['weather_cicalino_1'].copy()
    weather_data = weather_data.set_index('DateTime')
    exog = weather_data[['Average Temperature']].loc[ts_data.index]
    arimax_model = ARIMAXModel()
    result = arimax_model.fit(ts_data.values.flatten(), exog=exog.values, order=(1, 1, 1))
    print("ARIMAX: OK")
except Exception as e:
    print(f"ARIMAX ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\nTesting SARIMAX Model...")
try:
    sarimax_model = SARIMAXModel()
    result = sarimax_model.fit(ts_data.values.flatten(), exog=exog.values, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))
    print("SARIMAX: OK")
except Exception as e:
    print(f"SARIMAX ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
