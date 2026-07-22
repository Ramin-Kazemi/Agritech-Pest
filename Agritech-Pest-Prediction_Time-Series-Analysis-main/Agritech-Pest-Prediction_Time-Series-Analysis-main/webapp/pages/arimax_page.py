"""ARIMAX Model Page"""
import streamlit as st
import pandas as pd
import numpy as np
from utils.data_loader import load_all_data, get_location_data, preprocess_capture_data, preprocess_weather_data, merge_capture_weather
from utils.visualization import plot_time_series, plot_forecast, plot_residuals, plot_correlation_heatmap
from utils.models import ARIMAXModel, ModelMetrics, prepare_exogenous_variables

def render():
    st.title("📉 ARIMAX Model")
    
    st.markdown("""
    <div class="info-box">
        ARIMAX (ARIMA with eXogenous variables) extends ARIMA by incorporating external variables like weather conditions.
        <br><br>
        <strong>ARIMAX(p,d,q)</strong> with exogenous variables such as:
        <ul>
            <li>Temperature and humidity</li>
            <li>Weather conditions</li>
            <li>Other external factors</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_all_data()
    if not data:
        st.error("Unable to load data")
        return
    
    st.header("📍 Select Location")
    location = st.selectbox("Choose location", ["Cicalino 1", "Cicalino 2", "Imola 1", "Imola 2", "Imola 3"], key="arimax_loc")
    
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
        default=weather_cols[:3] if len(weather_cols) > 0 else weather_cols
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
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        p = st.slider("AR (p):", 0, 10, 5, key="arimax_p")
    with col2:
        d = st.slider("I (d):", 0, 3, 1, key="arimax_d")
    with col3:
        q = st.slider("MA (q):", 0, 10, 2, key="arimax_q")
    
    # Train model
    st.header("🚀 Model Training")
    
    if st.button("Train ARIMAX Model", key="train_arimax"):
        with st.spinner(f"Training ARIMAX({p},{d},{q})..."):
            try:
                # Prepare exogenous data
                exog = prepare_exogenous_variables(merged_df, selected_exog)
                
                # Split data
                train_size = int(len(pest_data) * 0.8)
                exog_train = exog[:train_size]
                pest_train = pest_data[:train_size]
                
                model_results = ARIMAXModel.train(pest_train, exog=exog_train, order=(p, d, q))
                
                if model_results:
                    st.success("✅ Model trained successfully!")
                    
                    # Model summary
                    st.subheader("Model Summary")
                    summary = str(model_results.summary())
                    st.text(summary)
                    
                    # Forecast
                    st.header("🔮 Forecasting")
                    
                    forecast_steps = st.slider("Forecast steps (days):", 1, 30, 7, key="arimax_forecast")
                    
                    # Create future exogenous data (using mean values)
                    exog_future = pd.DataFrame(
                        np.tile(exog[selected_exog].mean().values, (forecast_steps, 1)),
                        columns=selected_exog
                    )
                    
                    forecast_results = ARIMAXModel.forecast(model_results, steps=forecast_steps, exog_future=exog_future)
                    
                    if forecast_results is not None:
                        st.dataframe(forecast_results[['lower 0.025', 'forecast', 'upper 0.975']], use_container_width=True)
                        
                        # Residuals analysis
                        st.header("📊 Residuals Analysis")
                        
                        residuals = model_results.resid
                        fig = plot_residuals(residuals.values, "ARIMAX Residuals Analysis")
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
                        - Order: ({p}, {d}, {q})
                        - Exogenous Variables: {', '.join(selected_exog)}
                        - AIC: {model_results.aic:.2f}
                        - BIC: {model_results.bic:.2f}
                        """)
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    st.markdown("---")
    st.info("""
    **Tips for ARIMAX:**
    - Select correlated exogenous variables
    - Ensure exogenous data aligns temporally
    - Compare with ARIMA to assess improvement
    - Consider data availability for forecasting
    """)
