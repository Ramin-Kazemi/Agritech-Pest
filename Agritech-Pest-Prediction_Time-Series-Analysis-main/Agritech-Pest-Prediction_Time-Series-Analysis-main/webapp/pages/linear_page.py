"""Linear Problem (Feature-based) Page"""
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from utils.data_loader import load_all_data, get_location_data, preprocess_capture_data, preprocess_weather_data, merge_capture_weather
from utils.visualization import plot_correlation_heatmap
from utils.models import LinearModel, ModelMetrics

def render():
    st.title("📐 Linear Regression Problem")
    
    st.markdown("""
    <div class="info-box">
        This is a feature-based linear regression approach that predicts pest counts using lagged values and weather features.
        <br><br>
        <strong>Features:</strong>
        <ul>
            <li>Lagged pest count values (t-1, t-2, ...)</li>
            <li>Weather variables (temperature, humidity)</li>
            <li>Engineered features from historical data</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_all_data()
    if not data:
        st.error("Unable to load data")
        return
    
    st.header("📍 Select Location")
    location = st.selectbox("Choose location", ["Cicalino 1", "Cicalino 2", "Imola 1", "Imola 2", "Imola 3"], key="linear_loc")
    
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
    
    # Feature engineering
    st.header("🔧 Feature Engineering")
    
    col1, col2 = st.columns(2)
    
    with col1:
        lags = st.slider("Number of lagged values:", 1, 10, 3)
    with col2:
        st.info(f"Creating {lags} lagged features from pest count")
    
    # Create lagged features
    df = merged_df.copy()
    
    for i in range(1, lags + 1):
        df[f'{pest_col}_lag_{i}'] = df[pest_col].shift(i)
    
    # Get weather features
    weather_cols = weather_df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Prepare features and target
    feature_cols = [f'{pest_col}_lag_{i}' for i in range(1, lags + 1)] + weather_cols
    
    # Remove rows with NaN
    df_clean = df[[pest_col] + feature_cols].dropna()
    
    if len(df_clean) < 10:
        st.error("Not enough data after feature engineering")
        return
    
    X = df_clean[feature_cols]
    y = df_clean[pest_col]
    
    st.info(f"""
    **Created Features:**
    - Lags: {', '.join([f'{pest_col}_lag_{i}' for i in range(1, lags + 1)])}
    - Weather: {', '.join(weather_cols)}
    - Total features: {len(feature_cols)}
    - Samples: {len(X)}
    """)
    
    # Correlation analysis
    st.header("🔗 Feature Correlation Analysis")
    
    corr_df = df_clean[[pest_col] + feature_cols].copy()
    fig = plot_correlation_heatmap(corr_df, "Feature Correlation Matrix")
    st.pyplot(fig)
    
    # Model configuration
    st.header("⚙️ Model Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider("Test set size (%)", 10, 40, 20, key="linear_test") / 100
        random_state = st.number_input("Random state:", 0, 100, 42, key="linear_random")
    
    with col2:
        st.info(f"Training on {int((1-test_size)*len(X))} samples\nTesting on {int(test_size*len(X))} samples")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    st.header("🚀 Model Training")
    
    if st.button("Train Linear Model", key="train_linear"):
        with st.spinner("Training model..."):
            model = LinearModel.train(X_train_scaled, y_train)
            
            if model:
                st.success("✅ Model trained successfully!")
                
                # Predictions
                y_pred_train = LinearModel.predict(model, X_train_scaled)
                y_pred_test = LinearModel.predict(model, X_test_scaled)
                
                # Metrics
                st.markdown("---")
                st.header("📊 Performance Metrics")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    mae = ModelMetrics.mae(y_test, y_pred_test)
                    st.metric("MAE", f"{mae:.4f}")
                
                with col2:
                    rmse = ModelMetrics.rmse(y_test, y_pred_test)
                    st.metric("RMSE", f"{rmse:.4f}")
                
                with col3:
                    mape = ModelMetrics.mape(y_test, y_pred_test)
                    st.metric("MAPE", f"{mape:.2f}%")
                
                # R-squared
                r2_train = r2_score(y_train, y_pred_train)
                r2_test = r2_score(y_test, y_pred_test)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("R² (Train)", f"{r2_train:.4f}")
                with col2:
                    st.metric("R² (Test)", f"{r2_test:.4f}")
                
                # Feature coefficients
                st.markdown("---")
                st.subheader("📊 Feature Coefficients")
                
                coeff_df = pd.DataFrame({
                    'Feature': feature_cols,
                    'Coefficient': model.coef_
                }).sort_values('Coefficient', key=abs, ascending=False)
                
                coeff_df['Abs_Coefficient'] = coeff_df['Coefficient'].abs()
                
                st.bar_chart(coeff_df.set_index('Feature')['Coefficient'])
                
                st.dataframe(coeff_df[['Feature', 'Coefficient']], use_container_width=True)
                
                # Predictions visualization
                st.markdown("---")
                st.subheader("🔮 Predictions vs Actual")
                
                import matplotlib.pyplot as plt
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                
                # Training set
                ax1.scatter(y_train, y_pred_train, alpha=0.6, color='#667eea')
                ax1.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
                ax1.set_xlabel('Actual', fontsize=11, fontweight='bold')
                ax1.set_ylabel('Predicted', fontsize=11, fontweight='bold')
                ax1.set_title('Training Set', fontsize=12, fontweight='bold')
                ax1.grid(True, alpha=0.3)
                
                # Testing set
                ax2.scatter(y_test, y_pred_test, alpha=0.6, color='#f5576c')
                ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
                ax2.set_xlabel('Actual', fontsize=11, fontweight='bold')
                ax2.set_ylabel('Predicted', fontsize=11, fontweight='bold')
                ax2.set_title('Testing Set', fontsize=12, fontweight='bold')
                ax2.grid(True, alpha=0.3)
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Model info
                st.info(f"""
                **Model Information:**
                - Type: Linear Regression
                - Features: {len(feature_cols)}
                - Training samples: {len(X_train)}
                - Testing samples: {len(X_test)}
                - Intercept: {model.intercept_:.4f}
                """)
    
    st.markdown("---")
    st.info("""
    **Tips for Linear Regression:**
    - Start with fewer lags and increase if needed
    - Consider feature scaling and normalization
    - Check for multicollinearity among features
    - R² closer to 1 indicates better fit
    - Compare with time series models (ARIMA, SARIMA)
    """)
