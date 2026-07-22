"""SARIMAX Model Page"""
import streamlit as st
import pandas as pd
import numpy as np
from utils.data_loader import load_all_data, get_location_data, preprocess_capture_data, preprocess_weather_data, merge_capture_weather
from utils.visualization import plot_time_series, plot_forecast, plot_residuals, plot_correlation_heatmap
from utils.models import SARIMAXModel, ModelMetrics, prepare_exogenous_variables

def render():
    st.title("🔄 SARIMAX Model")
    
    st.markdown("""
    <div class="info-box">
        SARIMAX (Seasonal ARIMA with eXogenous variables) is the most complete model, combining seasonal patterns with external variables.
        <br><br>
        <strong>SARIMAX(p,d,q)x(P,D,Q,s)</strong> with exogenous variables:
        <ul>
            <li>Captures seasonal patterns (weekly, monthly)</li>
            <li>Incorporates weather and other external factors</li>
            <li>Most powerful for complex forecasting</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_all_data()
    if not data:
        st.error("Unable to load data")
        return
    
    st.header("📍 Select Location")
    location = st.selectbox("Choose location", ["Cicalino 1", "Cicalino 2", "Imola 1", "Imola 2", "Imola 3"], key="sarimax_loc")
    
    capture_df, weather_df = get_location_data(data, location)
    if capture_df is None:
        st.error("Could not load data")
        return
    
    capture_df = preprocess_capture_data(capture_df)
    weather_df = preprocess_weather_data(weather_df)
    
    # Merge data
    merged_df = merge_capture_weather(capture_df, weather_df)
    
    # Get pest column
    numeric_cols = capture_df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.error("No numeric data found")
        return
    
    pest_col = numeric_cols[0]
    pest_data = merged_df[pest_col].dropna()
    
    # Get exogenous variables
    weather_cols = weather_df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not weather_cols:
        st.error("No weather variables found")
        return
    
    st.header("🌡️ Select Exogenous Variables")
    
    selected_exog = st.multiselect(
        "Select weather variables to include:",
        weather_cols,
        default=weather_cols[:len(weather_cols)] if len(weather_cols) > 0 else weather_cols,
        key="sarimax_exog"
    )
    
    if not selected_exog:
        st.warning("Please select at least one exogenous variable")
        return
    
    # Time series plot
    st.header("📊 Original Time Series")
    fig = plot_time_series(merged_df, 'DateTime', pest_col, f"Pest Count - {location}")
    st.pyplot(fig)
    
    # Correlation with exogenous variables
    st.header("🔗 Correlation Analysis")
    
    corr_df = merged_df[[pest_col] + selected_exog].copy()
    fig = plot_correlation_heatmap(corr_df, "Correlation with Exogenous Variables")
    st.pyplot(fig)
    
    # Model parameters
    st.header("⚙️ Model Parameters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Non-Seasonal Parameters")
        p = st.slider("AR (p):", 0, 10, 1, key="sarimax_p")
        d = st.slider("I (d):", 0, 3, 1, key="sarimax_d")
        q = st.slider("MA (q):", 0, 10, 1, key="sarimax_q")
    
    with col2:
        st.subheader("Seasonal Parameters")
        P = st.slider("Seasonal AR (P):", 0, 5, 1, key="sarimax_P")
        D = st.slider("Seasonal I (D):", 0, 3, 1, key="sarimax_D")
        Q = st.slider("Seasonal MA (Q):", 0, 5, 1, key="sarimax_Q")
        seasonal = st.slider("Seasonal Period (s):", 1, 52, 7, key="sarimax_seasonal")
    
    # Train model
    st.header("🚀 Model Training")
    
    if st.button("Train SARIMAX Model", key="train_sarimax"):
        with st.spinner(f"Training SARIMAX({p},{d},{q})x({P},{D},{Q},{seasonal})..."):
            try:
                # Prepare exogenous data
                exog = prepare_exogenous_variables(merged_df, selected_exog)
                
                # Split data
                train_size = int(len(pest_data) * 0.8)
                exog_train = exog[:train_size]
                pest_train = pest_data[:train_size]
                
                model_results = SARIMAXModel.train(
                    pest_train,
                    exog=exog_train,
                    order=(p, d, q),
                    seasonal_order=(P, D, Q, seasonal)
                )
                
                if model_results:
                    st.success("✅ Model trained successfully!")
                    
                    # Model summary
                    st.subheader("Model Summary")
                    summary = str(model_results.summary())
                    st.text(summary)
                    
                    # Forecast
                    st.header("🔮 Forecasting")
                    
                    forecast_steps = st.slider("Forecast steps (days):", 1, 60, 30, key="sarimax_forecast")
                    
                    # Create future exogenous data
                    exog_future = pd.DataFrame(
                        np.tile(exog[selected_exog].mean().values, (forecast_steps, 1)),
                        columns=selected_exog
                    )
                    
                    forecast_results = SARIMAXModel.forecast(model_results, steps=forecast_steps, exog_future=exog_future)
                    
                    if forecast_results is not None:
                        st.dataframe(forecast_results[['lower 0.025', 'forecast', 'upper 0.975']], use_container_width=True)
                        
                        # Residuals analysis
                        st.header("📊 Residuals Analysis")
                        
                        residuals = model_results.resid
                        fig = plot_residuals(residuals.values, "SARIMAX Residuals Analysis")
                        st.pyplot(fig)
                        
                        # Metrics
                        st.header("📈 Performance Metrics")
                        
                        fittedvalues = model_results.fittedvalues
                        
                        mae = ModelMetrics.mae(pest_train[1:], fittedvalues)
                        rmse = ModelMetrics.rmse(pest_train[1:], fittedvalues)
                        mape = ModelMetrics.mape(pest_train[1:], fittedvalues)
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("MAE", f"{mae:.4f}")
                        with col2:
                            st.metric("RMSE", f"{rmse:.4f}")
                        with col3:
                            st.metric("MAPE", f"{mape:.2f}%")
                        
                        st.info(f"""
                        **Model Details:**
                        - Order: ({p}, {d}, {q}) x ({P}, {D}, {Q}, {seasonal})
                        - Exogenous Variables: {', '.join(selected_exog)}
                        - AIC: {model_results.aic:.2f}
                        - BIC: {model_results.bic:.2f}
                        """)
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    st.markdown("---")
    st.info("""
    **Tips for SARIMAX:**
    - Most comprehensive model combining seasonality and exogenous variables
    - May take longer to train due to complexity
    - Excellent for accurate long-term forecasting
    - Requires careful parameter tuning
    - Compare with other models for validation
    """)
