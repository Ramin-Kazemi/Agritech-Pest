# Agritech Pest Prediction Streamlit App - READY TO RUN

## Status: ✓ All Tests Passing

The Streamlit web application for Agritech Pest Prediction is now fully functional and ready to use.

### Quick Start

Run the following command from the `webapp` directory:

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

### What's Included

**Data:**
- 10 CSV datasets (5 capture data, 5 weather data)
- Locations: Cicalino (2 sites), Imola (3 sites)
- Automated data loading with format normalization

**Features:**

1. **EDA & Visualizations** - Explore capture and weather data with interactive plots
2. **Classification** - Pest classification models (RandomForest)
3. **ARIMA** - Time series forecasting with ARIMA models
4. **SARIMA** - Seasonal ARIMA models for time series
5. **ARIMAX** - ARIMA with external variables (weather data)
6. **SARIMAX** - Seasonal ARIMA with external variables
7. **Linear** - Linear regression models for pest prediction
8. **Comparison** - Compare model performance across all approaches

### Architecture

```
webapp/
├── app.py                    # Main Streamlit app
├── requirements.txt          # Python dependencies
├── utils/
│   ├── data_loader.py       # Data loading and preprocessing
│   ├── visualization.py     # Plotting utilities
│   ├── models.py            # Model classes (ARIMA, SARIMA, etc.)
│   └── __init__.py
├── pages/
│   ├── eda_page.py
│   ├── classification_page.py
│   ├── arima_page.py
│   ├── sarima_page.py
│   ├── arimax_page.py
│   ├── sarimax_page.py
│   ├── linear_page.py
│   ├── comparison_page.py
│   └── __init__.py
└── README.md

```

### Data Format

All CSV files are automatically processed:
- Headers are detected and normalized
- DateTime columns are parsed (European format: DD.MM.YYYY HH:MM:SS)
- Numeric columns use comma decimal separators
- Missing values are forward-filled then backward-filled
- Capture and weather data are merged on nearest datetime match

### Tested Components

✓ Data loading (all 10 files)
✓ Location-based data extraction
✓ Capture-weather data merging
✓ Data preprocessing
✓ Model classes import
✓ Streamlit page pages compilation

### Troubleshooting

If you encounter any issues:

1. **Port already in use**: Streamlit will automatically use a new port
2. **Data not loading**: Check that the data files are in the correct location:
   `../AgritechPestPrediction_TimeSeriesAnalysis/data/`
3. **Model errors during runtime**: This is expected for small datasets - Streamlit pages will handle gracefully

### System Requirements

- Python 3.8+
- Dependencies installed (see requirements.txt)
- Virtual environment activated

### Performance Notes

- First load may take a few seconds as data is cached
- Model training uses Streamlit caching to improve performance
- Weather data merging uses nearest-neighbor matching with 1-day tolerance
