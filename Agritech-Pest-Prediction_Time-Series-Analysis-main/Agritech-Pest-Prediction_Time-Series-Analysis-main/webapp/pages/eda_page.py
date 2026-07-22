"""EDA and Visualizations Page"""
import streamlit as st
import pandas as pd
import numpy as np
from utils.data_loader import load_all_data, get_location_data, preprocess_capture_data, preprocess_weather_data
from utils.visualization import *

def render():
    st.title("📊 EDA & Visualizations")
    
    st.markdown("""
    <div class="info-box">
        Explore the Agritech Pest Prediction datasets with detailed visualizations and statistical analysis.
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_all_data()
    
    if not data:
        st.error("Unable to load data")
        return
    
    # Select location
    st.header("🗺️ Select Location")
    location = st.selectbox("Choose a location", ["Cicalino 1", "Cicalino 2", "Imola 1", "Imola 2", "Imola 3"])
    
    capture_df, weather_df = get_location_data(data, location)
    
    if capture_df is None:
        st.error("Could not load data for selected location")
        return
    
    # Preprocess
    capture_df = preprocess_capture_data(capture_df)
    weather_df = preprocess_weather_data(weather_df)
    
    # Overview tab
    st.header("📋 Data Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Capture Data")
        st.write(f"**Records:** {len(capture_df)}")
        st.write(f"**Date Range:** {capture_df['DateTime'].min().date()} to {capture_df['DateTime'].max().date()}")
        st.write(f"**Columns:** {len(capture_df.columns)}")
        st.dataframe(capture_df.head(10), use_container_width=True)
    
    with col2:
        st.subheader("Weather Data")
        st.write(f"**Records:** {len(weather_df)}")
        st.write(f"**Date Range:** {weather_df['DateTime'].min().date()} to {weather_df['DateTime'].max().date()}")
        st.write(f"**Columns:** {len(weather_df.columns)}")
        st.dataframe(weather_df.head(10), use_container_width=True)
    
    # Statistics
    st.markdown("---")
    st.header("📈 Statistical Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Capture Data Statistics")
        st.dataframe(capture_df.describe(), use_container_width=True)
    
    with col2:
        st.subheader("Weather Data Statistics")
        st.dataframe(weather_df.describe(), use_container_width=True)
    
    # Time series plots
    st.markdown("---")
    st.header("📉 Time Series Analysis")
    
    # Get numeric columns
    capture_numeric = capture_df.select_dtypes(include=[np.number]).columns
    
    if len(capture_numeric) > 0:
        value_col = st.selectbox("Select metric to plot:", capture_numeric)
        
        fig = plot_time_series(
            capture_df, 
            'DateTime', 
            value_col,
            f"{value_col} Over Time - {location}"
        )
        st.pyplot(fig)
    
    # Distributions
    st.markdown("---")
    st.header("🎯 Data Distributions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Capture Data Distribution")
        if len(capture_numeric) > 0:
            fig = plot_distribution(capture_df, capture_numeric[0], f"{capture_numeric[0]} Distribution")
            st.pyplot(fig)
    
    with col2:
        st.subheader("Weather Data Distribution")
        weather_numeric = weather_df.select_dtypes(include=[np.number]).columns
        if len(weather_numeric) > 0:
            fig = plot_distribution(weather_df, weather_numeric[0], f"{weather_numeric[0]} Distribution")
            st.pyplot(fig)
    
    # Correlation analysis
    st.markdown("---")
    st.header("🔗 Correlation Analysis")
    
    st.subheader("Capture Data Correlations")
    fig = plot_correlation_heatmap(capture_df, "Capture Data Correlation Matrix")
    st.pyplot(fig)
    
    st.subheader("Weather Data Correlations")
    fig = plot_correlation_heatmap(weather_df, "Weather Data Correlation Matrix")
    st.pyplot(fig)
    
    # Data Quality
    st.markdown("---")
    st.header("🔍 Data Quality Check")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Capture Data Quality")
        missing_capture = capture_df.isnull().sum()
        if missing_capture.sum() > 0:
            st.write("Missing Values:")
            st.dataframe(missing_capture[missing_capture > 0])
        else:
            st.success("✅ No missing values")
    
    with col2:
        st.subheader("Weather Data Quality")
        missing_weather = weather_df.isnull().sum()
        if missing_weather.sum() > 0:
            st.write("Missing Values:")
            st.dataframe(missing_weather[missing_weather > 0])
        else:
            st.success("✅ No missing values")
    
    # Data Types
    st.markdown("---")
    st.header("📋 Data Types")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Capture Data Types")
        st.dataframe(capture_df.dtypes)
    
    with col2:
        st.subheader("Weather Data Types")
        st.dataframe(weather_df.dtypes)
