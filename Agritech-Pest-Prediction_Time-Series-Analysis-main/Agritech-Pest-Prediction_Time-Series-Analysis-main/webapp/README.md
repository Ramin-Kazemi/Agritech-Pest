# 🌾 Agritech Pest Prediction Web App

A comprehensive Streamlit web application for agricultural pest prediction using time series analysis and machine learning models.

## 📋 Features

### 1. **EDA & Visualizations** 📊
- Interactive data exploration for all locations
- Time series plots and distribution analysis
- Correlation heatmaps
- Statistical summaries
- Data quality checks

### 2. **Classification Model** 🤖
- Binary classification for pest catch detection
- Feature importance analysis
- Confusion matrix visualization
- Performance metrics (Accuracy, Precision, Recall)

### 3. **Time Series Models** 📈📊📉🔄
- **ARIMA**: Baseline univariate forecasting
- **SARIMA**: Seasonal pattern capture
- **ARIMAX**: Weather-integrated predictions
- **SARIMAX**: Complete model with seasonality + external factors

Each model includes:
- ACF/PACF analysis
- Model parameter tuning
- Residuals analysis
- Performance metrics (MAE, RMSE, MAPE)
- Confidence intervals
- Detailed forecasts

### 4. **Linear Regression** 📐
- Feature-based prediction model
- Lagged feature engineering
- Correlation analysis
- Feature coefficients
- Training vs testing visualization

### 5. **Model Comparison** 🔍
- Side-by-side model comparison
- Selection guidelines
- Performance metrics explanation
- Data requirements
- Use case recommendations

## 🗂️ Project Structure

```
webapp/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── utils/
│   ├── __init__.py          # Package initialization
│   ├── data_loader.py       # Data loading utilities
│   ├── visualization.py     # Plotting functions
│   └── models.py            # Model training wrappers
└── pages/
    ├── __init__.py          # Package initialization
    ├── eda_page.py          # EDA visualizations
    ├── classification_page.py    # Classification model
    ├── arima_page.py        # ARIMA model
    ├── sarima_page.py       # SARIMA model
    ├── arimax_page.py       # ARIMAX model
    ├── sarimax_page.py      # SARIMAX model
    ├── linear_page.py       # Linear regression
    └── comparison_page.py   # Model comparison
```

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Virtual environment activated
- All packages installed from main venv

### Installation

1. The webapp folder is already created in your Agritech directory
2. All required packages are in your venv

### Running the App

```bash
# Navigate to the webapp folder
cd webapp

# Run Streamlit
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📊 Locations Available

The app supports data from 5 locations:
- **Cicalino 1** - Location 1 in Cicalino region
- **Cicalino 2** - Location 2 in Cicalino region
- **Imola 1** - Location 1 in Imola region
- **Imola 2** - Location 2 in Imola region
- **Imola 3** - Location 3 in Imola region

## 🎯 Using Each Section

### 📊 EDA & Visualizations
1. Select a location from the dropdown
2. View raw data samples
3. Explore statistical summaries
4. Analyze distributions and correlations
5. Check data quality

### 🤖 Classification
1. Choose a location
2. Configure train/test split
3. Train the model
4. View performance metrics
5. Analyze feature importance

### 📈 ARIMA/SARIMA/ARIMAX/SARIMAX
1. Select location and time series data
2. Analyze ACF/PACF plots
3. Configure model parameters
4. Train the model
5. Generate forecasts with confidence intervals
6. Analyze residuals

### 📐 Linear Regression
1. Choose location
2. Configure lagged features
3. Review feature correlations
4. Train the model
5. Analyze coefficients
6. View predictions vs actual

### 🔍 Model Comparison
1. Compare model characteristics
2. Review pros/cons of each
3. Check data requirements
4. Get selection guidance

## 📈 Metrics Explained

**Forecasting Metrics:**
- **MAE (Mean Absolute Error)**: Average prediction error
- **RMSE (Root Mean Squared Error)**: Square root of average squared errors
- **MAPE (Mean Absolute Percentage Error)**: Relative error percentage

**Classification Metrics:**
- **Accuracy**: Correct predictions / total predictions
- **Precision**: True positives / (true positives + false positives)
- **Recall**: True positives / (true positives + false negatives)

**Regression Metrics:**
- **R²**: Coefficient of determination (0-1 scale, higher is better)
- **AIC/BIC**: Information criteria for model selection

## 🔧 Customization

### Changing Data Path
Edit `utils/data_loader.py`:
```python
DATA_DIR = Path(__file__).parent.parent.parent / "path/to/data"
```

### Adding New Models
1. Create new model class in `utils/models.py`
2. Create new page file in `pages/` directory
3. Import and link in `app.py`

### Modifying Styling
Edit the CSS in `app.py`'s `st.markdown()` section for custom colors and styles.

## 💡 Tips for Best Results

1. **Data Preparation**: Ensure data is clean and properly aligned temporally
2. **Model Selection**: Start with ARIMA as baseline, then try SARIMA
3. **Parameter Tuning**: Use ACF/PACF plots to guide parameter selection
4. **External Variables**: Include weather data for better predictions
5. **Validation**: Use model comparison to validate approach

## 🐛 Troubleshooting

**Data loading errors:**
- Check data file paths match the data directory structure
- Ensure CSV files have DateTime column properly formatted

**Model training errors:**
- Verify sufficient data samples (>50 for most models)
- Check for non-numeric values in data
- Try different parameter combinations

**Visualization issues:**
- Requires matplotlib and seaborn properly installed
- May need to refresh browser if plots don't display

## 📚 Model Selection Guide

| Goal | Best Model | Reason |
|------|-----------|--------|
| Risk Detection | Classification | Binary output for decisions |
| Quick Baseline | ARIMA | Simple, fast |
| Seasonal Forecast | SARIMA | Captures weekly patterns |
| Weather Integration | ARIMAX | Uses external factors |
| Best Accuracy | SARIMAX | Combines all features |
| Interpretability | Linear | Simple coefficients |

## 🎓 Educational Resources

The comparison page includes:
- Detailed model explanations
- Mathematical formulations
- Use case recommendations
- Performance expectations
- Data requirements

## 📝 License

This project is part of the Agritech Pest Prediction research initiative.

## 🤝 Support

For issues or questions:
1. Check the Model Comparison page for guidance
2. Review the EDA section to understand data
3. Start with simpler models before complex ones
4. Verify data preprocessing steps

---

**Version**: 1.0  
**Last Updated**: 2026  
**Python**: 3.9+  
**Status**: Production Ready
