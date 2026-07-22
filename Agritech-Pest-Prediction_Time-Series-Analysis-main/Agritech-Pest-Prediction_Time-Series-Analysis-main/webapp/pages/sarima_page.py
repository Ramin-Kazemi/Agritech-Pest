"""SARIMA Model Page"""
import streamlit as st
import pandas as pd
import numpy as np
from utils.data_loader import load_all_data, get_location_data, preprocess_capture_data
from utils.visualization import plot_time_series, plot_forecast, plot_residuals, plot_acf_pacf
from utils.models import SARIMAModel, ModelMetrics

def render():
    st.title("📊 SARIMA Model")
    
    st.markdown("""
    <div class="info-box">
        Seasonal AutoRegressive Integrated Moving Average (SARIMA) extends ARIMA by incorporating seasonal patterns.
        <br><br>
        <strong>SARIMA(p,d,q)x(P,D,Q,s)</strong> where:
        <ul>
            <li><strong>p,d,q</strong> = Non-seasonal ARIMA parameters</li>
            <li><strong>P,D,Q,s</strong> = Seasonal parameters (s = seasonal period, e.g., 7 for weekly)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_all_data()
    if not data:
        st.error("Unable to load data")
        return
    
    st.header("📍 Select Location")
    location = st.selectbox("Choose location", ["Cicalino 1", "Cicalino 2", "Imola 1", "Imola 2", "Imola 3"], key="sarima_loc")
    
    capture_df, _ = get_location_data(data, location)
    if capture_df is None:
        st.error("Could not load data")
        return
    
    capture_df = preprocess_capture_data(capture_df)
    
    # Get numeric column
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
        lags = st.slider("Lags for ACF/PACF:", 10, 100, 40, key="sarima_lags")
    
    with col2:
        st.info("Look for seasonal patterns in ACF/PACF at lag multiples")
    
    fig = plot_acf_pacf(pest_data, lags=lags)
    st.pyplot(fig)
    
    # Model parameters
    st.header("⚙️ Model Parameters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Non-Seasonal Parameters")
        p = st.slider("AR (p):", 0, 10, 1, key="sarima_p")
        d = st.slider("I (d):", 0, 3, 1, key="sarima_d")
        q = st.slider("MA (q):", 0, 10, 1, key="sarima_q")
    
    with col2:
        st.subheader("Seasonal Parameters")
        P = st.slider("Seasonal AR (P):", 0, 5, 1, key="sarima_P")
        D = st.slider("Seasonal I (D):", 0, 3, 1, key="sarima_D")
        Q = st.slider("Seasonal MA (Q):", 0, 5, 1, key="sarima_Q")
        seasonal = st.slider("Seasonal Period (s):", 1, 52, 7, key="sarima_seasonal")
    
    # Train model
    st.header("🚀 Model Training")
    
    if st.button("Train SARIMA Model", key="train_sarima"):
        with st.spinner(f"Training SARIMA({p},{d},{q})x({P},{D},{Q},{seasonal})..."):
            try:
                model_results = SARIMAModel.train(
                    pest_data, 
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
                    
                    forecast_steps = st.slider("Forecast steps (days):", 1, 90, 30, key="sarima_forecast")
                    
                    forecast_results = SARIMAModel.forecast(model_results, steps=forecast_steps)
                    
                    if forecast_results is not None:
                        # Create forecast visualization
                        fig = plot_forecast(
                            pest_data.tail(60),
                            forecast_results['forecast'],
                            f"SARIMA Forecast - {location}"
                        )
                        st.pyplot(fig)
                        
                        st.dataframe(forecast_results[['lower 0.025', 'forecast', 'upper 0.975']], use_container_width=True)
                        
                        # Residuals analysis
                        st.header("📊 Residuals Analysis")
                        
                        residuals = model_results.resid
                        fig = plot_residuals(residuals.values, "SARIMA Residuals Analysis")
                        st.pyplot(fig)
                        
                        # Metrics
                        st.header("📈 Performance Metrics")
                        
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
                        - Order: ({p}, {d}, {q}) x ({P}, {D}, {Q}, {seasonal})
                        - AIC: {model_results.aic:.2f}
                        - BIC: {model_results.bic:.2f}
                        """)
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    st.markdown("---")
    st.info("""
    **Tips for SARIMA:**
    - Seasonal period (s) = 7 for weekly patterns
    - Use seasonal differencing (D) if trend is present
    - Compare with ARIMA for seasonality detection
    - Monitor AIC/BIC for model selection
    """)
