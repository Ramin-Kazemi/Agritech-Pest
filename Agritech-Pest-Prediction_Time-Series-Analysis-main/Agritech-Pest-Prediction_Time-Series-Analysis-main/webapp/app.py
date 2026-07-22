"""
Agritech Pest Prediction Web App
Complete Streamlit Application for Pest Prediction and Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# Configure page
st.set_page_config(
    page_title="Agritech Pest Prediction",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #2d5016;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
        text-align: center;
    }
    .model-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
    }
    .eda-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

def main():
    # Sidebar navigation
    with st.sidebar:
        st.title("🌾 Agritech Pest Prediction")
        st.markdown("---")
        
        page = st.radio(
            "Navigate to:",
            [
                "🏠 Home",
                "📊 EDA & Visualizations",
                "🤖 Classification Model",
                "📈 ARIMA Model",
                "📊 SARIMA Model",
                "📉 ARIMAX Model",
                "🔄 SARIMAX Model",
                "📐 Linear Problem",
                "🔍 Model Comparison"
            ]
        )
        
        st.markdown("---")
        st.info("💡 Select a section from above to explore different analyses and models.")
    
    # Home page
    if page == "🏠 Home":
        st.markdown("""
        <div class="main-header">
            <h1>🌾 Agritech Pest Prediction System</h1>
            <p style="font-size: 1.2rem; color: #666;">Advanced Time Series Analysis & Classification for Pest Management</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h3>📍 5 Locations</h3>
                <p>Cicalino & Imola regions</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h3>📈 6 Models</h3>
                <p>Various forecasting approaches</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h3>🎯 Real-time Predictions</h3>
                <p>Pest count forecasting</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.header("📋 Project Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Objectives")
            st.write("""
            - Predict pest population trends using time series analysis
            - Classify pest catch events for risk assessment
            - Integrate weather data for better predictions
            - Provide actionable insights for agricultural management
            """)
            
            st.subheader("📊 Data Sources")
            st.write("""
            - **Capture Data**: Insect trap records over time
            - **Weather Data**: Temperature, humidity, and meteorological conditions
            - **Locations**: Cicalino (2 sites), Imola (3 sites)
            """)
        
        with col2:
            st.subheader("🔬 Modeling Approaches")
            st.write("""
            | Model | Type | Features |
            |-------|------|----------|
            | **Classification** | Binary | Risk detection |
            | **ARIMA** | Univariate | Baseline forecast |
            | **SARIMA** | Seasonal | Weekly seasonality |
            | **ARIMAX** | Exogenous | + Weather variables |
            | **SARIMAX** | Full | Seasonal + Weather |
            | **Linear** | Regression | Feature-based |
            """)
            
            st.subheader("📈 Key Metrics")
            st.write("""
            - Mean Absolute Error (MAE)
            - Root Mean Squared Error (RMSE)
            - Mean Absolute Percentage Error (MAPE)
            - Accuracy & Precision scores
            """)
        
        st.markdown("---")
        
        st.header("🚀 Getting Started")
        st.markdown("""
        <div class="info-box">
            <h4>👈 Use the sidebar to navigate between sections:</h4>
            <ul>
                <li><strong>📊 EDA & Visualizations</strong>: Explore data patterns and distributions</li>
                <li><strong>🤖 Classification Model</strong>: Binary classification for new catches</li>
                <li><strong>📈 Time Series Models</strong>: ARIMA, SARIMA, ARIMAX, SARIMAX forecasts</li>
                <li><strong>📐 Linear Problem</strong>: Feature-based pest count prediction</li>
                <li><strong>🔍 Model Comparison</strong>: Compare all models side-by-side</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # EDA page
    elif page == "📊 EDA & Visualizations":
        from pages import eda_page
        eda_page.render()
    
    # Classification page
    elif page == "🤖 Classification Model":
        from pages import classification_page
        classification_page.render()
    
    # ARIMA page
    elif page == "📈 ARIMA Model":
        from pages import arima_page
        arima_page.render()
    
    # SARIMA page
    elif page == "📊 SARIMA Model":
        from pages import sarima_page
        sarima_page.render()
    
    # ARIMAX page
    elif page == "📉 ARIMAX Model":
        from pages import arimax_page
        arimax_page.render()
    
    # SARIMAX page
    elif page == "🔄 SARIMAX Model":
        from pages import sarimax_page
        sarimax_page.render()
    
    # Linear page
    elif page == "📐 Linear Problem":
        from pages import linear_page
        linear_page.render()
    
    # Comparison page
    elif page == "🔍 Model Comparison":
        from pages import comparison_page
        comparison_page.render()

if __name__ == "__main__":
    main()
