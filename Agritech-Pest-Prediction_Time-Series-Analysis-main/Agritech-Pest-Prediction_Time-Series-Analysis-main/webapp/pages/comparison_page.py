"""Model Comparison Page"""
import streamlit as st
import pandas as pd
import numpy as np
from utils.data_loader import load_all_data, get_location_data, preprocess_capture_data, preprocess_weather_data, merge_capture_weather

def render():
    st.title("🔍 Model Comparison")
    
    st.markdown("""
    <div class="info-box">
        Compare different forecasting models and their characteristics to understand their strengths and weaknesses.
    </div>
    """, unsafe_allow_html=True)
    
    # Model comparison table
    st.header("📊 Model Overview")
    
    comparison_data = {
        'Model': [
            'Classification',
            'ARIMA',
            'SARIMA',
            'ARIMAX',
            'SARIMAX',
            'Linear Regression'
        ],
        'Type': [
            'Classification',
            'Time Series',
            'Time Series',
            'Time Series',
            'Time Series',
            'Regression'
        ],
        'Seasonality': [
            '❌',
            '❌',
            '✅',
            '❌',
            '✅',
            '❌'
        ],
        'Exogenous Vars': [
            '✅',
            '❌',
            '❌',
            '✅',
            '✅',
            '✅'
        ],
        'Best For': [
            'Risk detection',
            'Baseline forecast',
            'Seasonal patterns',
            'Weather integration',
            'Complete analysis',
            'Simple prediction'
        ],
        'Complexity': [
            'Low',
            'Medium',
            'Medium-High',
            'Medium-High',
            'High',
            'Low'
        ]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True)
    
    # Detailed comparison
    st.header("🎯 Detailed Model Characteristics")
    
    tabs = st.tabs([
        "Classification",
        "ARIMA",
        "SARIMA",
        "ARIMAX",
        "SARIMAX",
        "Linear"
    ])
    
    with tabs[0]:
        st.subheader("🤖 Classification Model")
        st.write("""
        **Purpose:** Binary classification for detecting new pest catches
        
        **Strengths:**
        - Good for risk assessment
        - Fast inference
        - Simple to interpret
        
        **Weaknesses:**
        - Doesn't predict magnitude
        - Limited to binary output
        
        **Best Used When:** You need to know if new catches occurred
        """)
        
        st.info("""
        **Features Used:**
        - Weather variables
        - Historical patterns
        """)
    
    with tabs[1]:
        st.subheader("📈 ARIMA Model")
        st.write("""
        **Purpose:** Univariate time series forecasting without external variables
        
        **Formula:** AutoRegressive Integrated Moving Average (p, d, q)
        - p: AutoRegressive component
        - d: Differencing (integration)
        - q: Moving Average component
        
        **Strengths:**
        - Simple and fast
        - Good baseline model
        - Well-established theory
        
        **Weaknesses:**
        - Ignores seasonality
        - No external variables
        - Assumes stationary process
        
        **Best Used When:** Data doesn't have seasonal patterns
        """)
        
        st.info("""
        **Typical Parameters:**
        - Order: (5, 1, 2) suggested
        - Good for short-term forecasting
        """)
    
    with tabs[2]:
        st.subheader("📊 SARIMA Model")
        st.write("""
        **Purpose:** Time series forecasting with seasonal patterns
        
        **Formula:** Seasonal ARIMA (p, d, q) x (P, D, Q, s)
        - (p, d, q): Non-seasonal parameters
        - (P, D, Q, s): Seasonal parameters (s = seasonal period)
        
        **Strengths:**
        - Captures seasonal patterns
        - Good for weekly/monthly trends
        - Extends ARIMA capabilities
        
        **Weaknesses:**
        - Still no external variables
        - More complex parameter tuning
        - Needs more data
        
        **Best Used When:** Data has clear seasonal patterns (e.g., weekly)
        """)
        
        st.info("""
        **Typical Parameters:**
        - Seasonal period: 7 (weekly)
        - Order: (1, 1, 1) x (1, 1, 1, 7)
        """)
    
    with tabs[3]:
        st.subheader("📉 ARIMAX Model")
        st.write("""
        **Purpose:** ARIMA with exogenous (external) variables
        
        **Formula:** ARIMA with external features like weather
        
        **Strengths:**
        - Incorporates external factors
        - Weather integration
        - Better predictions with relevant vars
        
        **Weaknesses:**
        - No seasonality capture
        - Requires quality exogenous data
        - More parameters to tune
        
        **Best Used When:** External variables are important but no seasonality
        """)
        
        st.info("""
        **Exogenous Variables:**
        - Temperature
        - Humidity
        - Other weather metrics
        """)
    
    with tabs[4]:
        st.subheader("🔄 SARIMAX Model")
        st.write("""
        **Purpose:** Complete model with seasonality AND exogenous variables
        
        **Formula:** SARIMA with external features
        
        **Strengths:**
        - Most comprehensive model
        - Captures seasonality + external factors
        - Best forecasting accuracy
        
        **Weaknesses:**
        - Highest complexity
        - Requires careful tuning
        - May overfit with limited data
        - Longer training time
        
        **Best Used When:** Data has seasonality AND external factors matter
        """)
        
        st.info("""
        **Recommended For:**
        - Long-term strategic planning
        - Production systems
        - High-accuracy requirements
        """)
    
    with tabs[5]:
        st.subheader("📐 Linear Regression")
        st.write("""
        **Purpose:** Feature-based regression for single-point prediction
        
        **Formula:** Linear combination of lagged values and features
        
        **Strengths:**
        - Simple and interpretable
        - Fast training and prediction
        - Good baseline
        
        **Weaknesses:**
        - Linear assumptions
        - Limited temporal dependencies
        - Poor for complex patterns
        
        **Best Used When:** Simplicity and interpretability are priorities
        """)
        
        st.info("""
        **Features:**
        - Lagged pest counts (t-1, t-2, ...)
        - Weather variables
        - Engineered features
        """)
    
    # Performance comparison framework
    st.header("📊 Performance Metrics Comparison")
    
    st.write("""
    The following metrics are typically used to evaluate models:
    """)
    
    metrics_data = {
        'Metric': ['MAE', 'RMSE', 'MAPE', 'Accuracy', 'Precision', 'Recall', 'R²'],
        'Description': [
            'Mean Absolute Error - average prediction error',
            'Root Mean Squared Error - penalizes large errors',
            'Mean Absolute Percentage Error - relative error',
            'Correct classifications / total (for classification)',
            'True positives / (true positives + false positives)',
            'True positives / (true positives + false negatives)',
            'Coefficient of determination (0 to 1)'
        ],
        'Range': [
            '0 to ∞ (lower better)',
            '0 to ∞ (lower better)',
            '0% to ∞% (lower better)',
            '0% to 100% (higher better)',
            '0% to 100% (higher better)',
            '0% to 100% (higher better)',
            '-∞ to 1 (higher better)'
        ]
    }
    
    st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
    
    # Selection guide
    st.header("🤔 Model Selection Guide")
    
    st.markdown("""
    **Use Classification when:**
    - You need binary risk assessment
    - Simple yes/no decision needed
    - Fast inference time is critical
    
    **Use ARIMA when:**
    - No seasonal patterns in data
    - No external factors needed
    - You want a simple baseline
    
    **Use SARIMA when:**
    - Clear weekly/monthly patterns
    - Seasonal effects are strong
    - No critical external variables
    
    **Use ARIMAX when:**
    - Weather affects pest counts
    - No strong seasonality
    - External data is reliable
    
    **Use SARIMAX when:**
    - Both seasonality AND external factors matter
    - You need maximum accuracy
    - Computational resources available
    - Sufficient historical data (>100 points)
    
    **Use Linear Regression when:**
    - Simplicity is priority
    - Real-time predictions needed
    - Interpretability required
    - Few features available
    """)
    
    # Data requirements
    st.header("💾 Data Requirements")
    
    requirements_data = {
        'Model': [
            'Classification',
            'ARIMA',
            'SARIMA',
            'ARIMAX',
            'SARIMAX',
            'Linear'
        ],
        'Min Records': [
            '~50',
            '~100',
            '~100',
            '~80',
            '~150',
            '~30'
        ],
        'External Data': [
            'Optional',
            'No',
            'No',
            'Required',
            'Required',
            'Helpful'
        ],
        'Training Time': [
            'Seconds',
            'Seconds',
            'Seconds-Minutes',
            'Seconds-Minutes',
            'Minutes',
            'Seconds'
        ]
    }
    
    st.dataframe(pd.DataFrame(requirements_data), use_container_width=True)
