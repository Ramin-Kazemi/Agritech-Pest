"""ARIMA Model Page"""
import streamlit as st
import pandas as pd
import numpy as np
from utils.data_loader import load_all_data, get_location_data, preprocess_capture_data
from utils.visualization import plot_time_series, plot_forecast, plot_residuals, plot_acf_pacf
from utils.models import ARIMAModel, ModelMetrics

def render():
    st.title("📈 ARIMA Model")
    
    st.markdown("""
    <div class="info-box">
        AutoRegressive Integrated Moving Average (ARIMA) is a univariate time series forecasting model that captures trends and patterns in pest count data.
        <br><br>
        <strong>ARIMA(p,d,q)</strong> where:
        <ul>
            <li><strong>p</strong> = AutoRegressive component (past values)</li>
            <li><strong>d</strong> = Differencing component (trend)</li>
            <li><strong>q</strong> = Moving Average component (noise)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_all_data()
    if not data:
        st.error("Unable to load data")
        return
    
    st.header("📍 Select Location")
    location = st.selectbox("Choose location", ["Cicalino 1", "Cicalino 2", "Imola 1", "Imola 2", "Imola 3"], key="arima_loc")
    
    capture_df, _ = get_location_data(data, location)
    if capture_df is None:
        st.error("Could not load data")
        return
    
    capture_df = preprocess_capture_data(capture_df)
    
    # Get numeric column for pest count
    numeric_cols = capture_df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.error("No numeric data found")
        return
    
    pest_col = numeric_cols[0]
    pest_data = capture_df[pest_col].dropna()
    
    # Time series plot
    st.header("📊 Original Time Series")
    fig = plot_time_series(capture_df, 'DateTime', pest_col, f"Pest Count - {location}")
    st.pyplot(fig)
    
    # ACF/PACF
    st.header("📉 Stationarity Analysis")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        lags = st.slider("Lags for ACF/PACF:", 10, 100, 40)
    
    with col2:
        st.info("ACF and PACF plots help determine the AR and MA components")
    
    fig = plot_acf_pacf(pest_data, lags=lags)
    st.pyplot(fig)
    
    # Model parameters
    st.header("⚙️ Model Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        p = st.slider("AR (p):", 0, 10, 5)
    with col2:
        d = st.slider("I (d):", 0, 3, 1)
    with col3:
        q = st.slider("MA (q):", 0, 10, 2)
    
    # Train model
    st.header("🚀 Model Training")
    
    if st.button("Train ARIMA Model", key="train_arima"):
        with st.spinner(f"Training ARIMA({p},{d},{q})..."):
            try:
                model_results = ARIMAModel.train(pest_data, order=(p, d, q))
                
                if model_results:
                    st.success("✅ Model trained successfully!")
                    
                    # Model summary
                    st.subheader("Model Summary")
                    summary = str(model_results.summary())
                    st.text(summary)
                    
                    # Forecast
                    st.header("🔮 Forecasting")
                    
                    forecast_steps = st.slider("Forecast steps (days):", 1, 90, 7)
                    
                    forecast_results = ARIMAModel.forecast(model_results, steps=forecast_steps)
                    
                    if forecast_results is not None:
                        # Create forecast visualization
                        fig = plot_forecast(
                            pest_data.tail(60),
                            forecast_results['forecast'],
                            f"ARIMA Forecast - {location}"
                        )
                        st.pyplot(fig)
                        
                        st.dataframe(forecast_results, use_container_width=True)
                        
                        # Residuals analysis
                        st.header("📊 Residuals Analysis")
                        
                        residuals = model_results.resid
                        fig = plot_residuals(residuals.values, "ARIMA Residuals Analysis")
                        st.pyplot(fig)
                        
                        # Metrics
                        st.header("📈 Performance Metrics")
                        
                        # In-sample predictions
                        fittedvalues = model_results.fittedvalues
                        
                        mae = ModelMetrics.mae(pest_data[1:], fittedvalues)
                        rmse = ModelMetrics.rmse(pest_data[1:], fittedvalues)
                        mape = ModelMetrics.mape(pest_data[1:], fittedvalues)
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("MAE", f"{mae:.4f}")
                        with col2:
                            st.metric("RMSE", f"{rmse:.4f}")
                        with col3:
                            st.metric("MAPE", f"{mape:.2f}%")
                        
                        st.info(f"""
                        **Model Details:**
                        - Order: ({p}, {d}, {q})
                        - AIC: {model_results.aic:.2f}
                        - BIC: {model_results.bic:.2f}
                        """)
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    st.markdown("---")
    st.info("""
    **Tips for ARIMA:**
    - Use ACF/PACF plots to determine (p,q)
    - Use differencing (d) to make series stationary
    - Compare AIC/BIC values
    - Check residuals for white noise
    """)
